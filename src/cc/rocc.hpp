#ifndef AUTOQC_CC_ROCC_HPP
#define AUTOQC_CC_ROCC_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>

#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/symmetry.hpp"

namespace autoqc {

// PSA[1], not fully spin-adapted: Wang 2403.10128 Eqs.30-31. D/O/V are
// closed/open/external spatial domains; O is alpha occupied, beta virtual.
enum class PSACCSDTensor : std::uint8_t {
  kDV,
  kDO,
  kOV,
  kDDVV,
  kDDVO,
  kDDOO,
  kODVV,
  kODVO,
  kOOVV
};

constexpr std::size_t PSACCSDStorageRank(PSACCSDTensor tensor) {
  ArrayRequire(tensor <= PSACCSDTensor::kOOVV, ArrayErrorCode::kBounds);
  if (tensor == PSACCSDTensor::kDDVV) {
    return 1;
  }
  return tensor < PSACCSDTensor::kDDVV || tensor == PSACCSDTensor::kDDOO ||
                 tensor == PSACCSDTensor::kOOVV
             ? 2
             : 4;
}

// Raw spatial amplitudes: DDVV is triangular in composite (i,a); DDOO and
// OOVV have two independent strict pairs. No weights are stored in payloads.
constexpr std::array<std::array<std::size_t, 4>, 9> PSACCSDStorageShapes(
    std::size_t d, std::size_t o, std::size_t v) {
  const auto dd = PairCount(d, PairKind::kAntisymmetric),
             oo = PairCount(o, PairKind::kAntisymmetric),
             vv = PairCount(v, PairKind::kAntisymmetric);
  const std::array<std::array<std::size_t, 4>, 9> shapes{
      {{d, v},
       {d, o},
       {o, v},
       {PairCount(ArrayMultiply(d, v), PairKind::kSymmetric)},
       {d, d, v, o},
       {dd, oo},
       {o, d, v, v},
       {o, d, v, o},
       {oo, vv}}};
  for (std::size_t b = 0; b < shapes.size(); ++b) {
    (void)ArrayProduct(
        std::span(shapes[b]).first(PSACCSDStorageRank(as<PSACCSDTensor>(b))));
  }
  return shapes;
}

template <class T>
std::array<std::size_t, 3> CheckPSACCSDStorage(
    const std::array<NDArray<T>, 9>& blocks) {
  ArrayRequire(blocks[0].Rank() == 2 && blocks[1].Rank() == 2,
               ArrayErrorCode::kShape);
  const auto d = blocks[0].shape()[0], o = blocks[1].shape()[1],
             v = blocks[0].shape()[1];
  const auto shapes = PSACCSDStorageShapes(d, o, v);
  for (std::size_t b = 0; b < blocks.size(); ++b) {
    const auto rank = PSACCSDStorageRank(as<PSACCSDTensor>(b));
    ArrayRequire(blocks[b].Rank() == rank &&
                     std::ranges::equal(blocks[b].shape(),
                                        std::span(shapes[b]).first(rank)),
                 ArrayErrorCode::kShape);
  }
  return {d, o, v};
}

// Native numerical ABI: t1a,t1b,t2aa,t2ab,t2bb. These are ordinary raw
// fermionic amplitudes, not a change to the PSA wavefunction or reference.
static constexpr std::array<std::array<std::size_t, 4>, 5> PSACCSDNativeShapes(
    std::size_t d, std::size_t o, std::size_t v) {
  const auto oa = ArraySizeAdd(d, o), vb = ArraySizeAdd(o, v);
  return {{{oa, v}, {d, vb}, {oa, oa, v, v}, {oa, d, v, vb}, {d, d, vb, vb}}};
}

// One row of the constant transform. The projection uses the physical R[1]
// dual; transposing either matrix gives its own Euclidean storage adjoint.
template <bool expand, class Emit>
void VisitPSACCSDTerms(const std::array<std::size_t, 3>& domains,
                       std::size_t block, std::array<std::size_t, 4> at,
                       Emit&& emit) {
  using Index = std::array<std::size_t, 4>;
  const auto [d, o, v] = domains;
  const auto [i, j, a, b] = at;
  const auto term = [&](std::size_t slot, Index from, double weight = 1.) {
    emit(slot, from, weight);
  };
  constexpr auto symmetric = PairKind::kSymmetric;
  constexpr auto strict = PairKind::kAntisymmetric;
  if constexpr (expand) {
    const auto closed = [&](std::size_t h, std::size_t k, std::size_t x,
                            std::size_t y, double weight) {
      const auto p = h * v + x, q = k * v + y;
      term(3, {PairIndex(std::max(p, q), std::min(p, q), symmetric)}, weight);
    };
    const auto same = [&](std::size_t slot, std::size_t h, std::size_t k,
                          std::size_t x, std::size_t y) {
      const auto p = PairIndex(std::max(h, k), std::min(h, k), strict);
      const auto q = PairIndex(std::max(x, y), std::min(x, y), strict);
      term(slot, {p, q}, (h > k) == (x > y) ? 2. : -2.);
    };
    switch (block) {
      case 0:
        term(i < d ? 0 : 2, {i < d ? i : i - d, j});
        return;
      case 1:
        term(j < o ? 1 : 0, {i, j < o ? j : j - o});
        return;
      case 2:
        if (i == j || a == b) {
          return;
        }
        if (i < d && j < d) {
          closed(i, j, a, b, 1.);
          closed(i, j, b, a, -1.);
        } else if (i >= d && j >= d) {
          same(8, i - d, j - d, a, b);
        } else {
          const auto w = (i < d ? j : i) - d, h = std::min(i, j);
          const auto sign = i < d ? -.5 : .5;
          term(6, {w, h, a, b}, sign);
          term(6, {w, h, b, a}, -sign);
        }
        return;
      case 3:
        if (i < d && b >= o) {
          closed(i, j, a, b - o, 1.);
        } else if (i < d) {
          term(4, at, .5);
        } else {
          term(b < o ? 7 : 6, {i - d, j, a, b < o ? b : b - o}, .5);
        }
        return;
      case 4:
        if (i == j || a == b) {
          return;
        }
        if (a >= o && b >= o) {
          closed(i, j, a - o, b - o, 1.);
          closed(i, j, b - o, a - o, -1.);
        } else if (a < o && b < o) {
          same(5, i, j, a, b);
        } else {
          const auto x = std::max(a, b) - o, w = std::min(a, b);
          const auto sign = a < o ? -.5 : .5;
          term(4, {i, j, x, w}, sign);
          term(4, {j, i, x, w}, -sign);
        }
        return;
      default:
        break;
    }
  } else {
    switch (block) {
      case 0:
        term(0, {i, j}, .5);
        term(1, {i, o + j}, .5);
        return;
      case 1:
        term(1, {i, j});
        return;
      case 2:
        term(0, {d + i, j});
        return;
      case 3: {
        const auto [p, q] = PairCoordinates(i, ArrayMultiply(d, v), symmetric);
        const auto x = p % v, y = q % v;
        const auto both = [&](std::size_t h, std::size_t k, double c) {
          term(2, {h, k, x, y}, c);
          term(4, {h, k, o + x, o + y}, c);
          term(3, {h, k, x, o + y}, c);
          term(3, {k, h, y, o + x}, c);
        };
        both(p / v, q / v, 1. / 3.);
        both(q / v, p / v, 1. / 6.);
        return;
      }
      case 4:
        term(3, at, 4. / 3.);
        term(4, {i, j, o + a, b}, 4. / 3.);
        term(3, {j, i, a, b}, 2. / 3.);
        term(4, {j, i, o + a, b}, 2. / 3.);
        return;
      case 5: {
        const auto [h, k] = PairCoordinates(i, d, strict);
        const auto [w, z] = PairCoordinates(j, o, strict);
        term(4, {h, k, w, z}, .5);
        return;
      }
      case 6:
        term(2, {d + i, j, a, b}, 4. / 3.);
        term(3, {d + i, j, a, o + b}, 4. / 3.);
        term(2, {d + i, j, b, a}, 2. / 3.);
        term(3, {d + i, j, b, o + a}, 2. / 3.);
        return;
      case 7:
        term(3, {d + i, j, a, b}, 2.);
        return;
      case 8: {
        const auto [w, z] = PairCoordinates(i, o, strict);
        const auto [x, y] = PairCoordinates(j, v, strict);
        term(2, {d + w, d + z, x, y}, .5);
        return;
      }
      default:
        break;
    }
  }
  ArrayRequire(false, ArrayErrorCode::kBounds);
}

template <class Visit>
void ForEachPSACCSDIndex(std::span<const std::size_t> shape,
                         std::array<std::size_t, 4> origin, Visit&& visit) {
  const auto count = ArrayProduct(shape);
  auto at = origin;
  for (std::size_t i = 0; i < count; ++i) {
    visit(i, at);
    for (std::size_t axis = shape.size(); axis-- > 0;) {
      ++at[axis];
      if (at[axis] - origin[axis] < shape[axis]) {
        break;
      }
      at[axis] = origin[axis];
    }
  }
}

template <class Eps>
static double PSACCSDCoordinateGap(std::array<std::size_t, 3> domains,
                                   std::size_t block,
                                   std::array<std::size_t, 4> at, Eps&& eps) {
  const auto [d, o, v] = domains;
  const auto [i, j, a, b] = at;
  if (block < 3) {
    return eps((block == 1 ? d : d + o) + j) - eps((block == 2 ? d : 0) + i);
  }
  if (block == 3) {
    const auto [p, q] =
        PairCoordinates(i, ArrayMultiply(d, v), PairKind::kSymmetric);
    return eps(d + o + p % v) + eps(d + o + q % v) - eps(p / v) - eps(q / v);
  }
  if (block == 5 || block == 8) {
    const bool closed = block == 5;
    const auto [p, q] =
        PairCoordinates(i, closed ? d : o, PairKind::kAntisymmetric);
    const auto [x, y] =
        PairCoordinates(j, closed ? o : v, PairKind::kAntisymmetric);
    const auto h = closed ? 0UZ : d, u = closed ? d : d + o;
    return eps(u + x) + eps(u + y) - eps(h + p) - eps(h + q);
  }
  return eps(d + o + a) + eps((block == 6 ? d + o : d) + b) -
         eps((block >= 6 ? d : 0) + i) - eps(j);
}

template <class T>
void CheckPSACCSDSpinBlocks(const std::array<NDArray<T>, 5>& blocks,
                            std::size_t d, std::size_t o, std::size_t v) {
  const auto shapes = PSACCSDNativeShapes(d, o, v);
  for (std::size_t b = 0; b < blocks.size(); ++b) {
    const auto rank = b < 2 ? 2UZ : 4UZ;
    ArrayRequire(blocks[b].Rank() == rank &&
                     std::ranges::equal(blocks[b].shape(),
                                        std::span(shapes[b]).first(rank)),
                 ArrayErrorCode::kShape);
  }
}

template <class T, std::size_t outputs, std::size_t inputs>
void CheckPSACCSDOutputs(const std::array<NDArray<T>, outputs>& out,
                         const std::array<NDArray<const T>, inputs>& in) {
  for (std::size_t b = 0; b < outputs; ++b) {
    ArrayRequire(!out[b].IsConjugated(), ArrayErrorCode::kLayout);
    ArrayCheckOutput(out[b]);
    for (const auto& source : in) {
      ArrayCheckOutput(out[b], source);
    }
    for (std::size_t c = 0; c < b; ++c) {
      ArrayCheckOutput(out[b], out[c]);
    }
  }
}

// Overwrite, no allocation/alias. All five spin blocks must be explicitly
// budgeted by the caller. This SD bridge does not expand a full spin tensor.
template <LapackScalar T>
void ExpandPSACCSDInto(const std::array<NDArray<const T>, 9>& in,
                       const std::array<NDArray<T>, 5>& out) {
  const auto [d, o, v] = CheckPSACCSDStorage(in);
  CheckPSACCSDSpinBlocks(out, d, o, v);
  CheckPSACCSDOutputs(out, in);
  const auto closed = [&](std::size_t i, std::size_t j, std::size_t a,
                          std::size_t b) {
    auto p = i * v + a, q = j * v + b;
    if (p < q) {
      std::swap(p, q);
    }
    return in[3].At({PairIndex(p, q, PairKind::kSymmetric)});
  };
  const auto strict = [&](std::size_t block, std::size_t i, std::size_t j,
                          std::size_t a, std::size_t b) -> T {
    if (i == j || a == b) {
      return T{};
    }
    int sign = 1;
    if (i < j) {
      std::swap(i, j);
      sign = -sign;
    }
    if (a < b) {
      std::swap(a, b);
      sign = -sign;
    }
    return T(sign) * in[block].At({PairIndex(i, j, PairKind::kAntisymmetric),
                                   PairIndex(a, b, PairKind::kAntisymmetric)});
  };
  for (std::size_t i = 0; i < d + o; ++i) {
    for (std::size_t a = 0; a < v; ++a) {
      out[0].At({i, a}) = i < d ? in[0].At({i, a}) : in[2].At({i - d, a});
    }
  }
  for (std::size_t i = 0; i < d; ++i) {
    for (std::size_t a = 0; a < o + v; ++a) {
      out[1].At({i, a}) = a < o ? in[1].At({i, a}) : in[0].At({i, a - o});
    }
  }
  for (std::size_t i = 0; i < d + o; ++i) {
    for (std::size_t j = 0; j < d + o; ++j) {
      for (std::size_t a = 0; a < v; ++a) {
        for (std::size_t b = 0; b < v; ++b) {
          T value{};
          if (i != j && a != b) {
            if (i < d && j < d) {
              value = closed(i, j, a, b) - closed(i, j, b, a);
            } else if (i >= d && j >= d) {
              value = T{2} * strict(8, i - d, j - d, a, b);
            } else {
              const auto open = (i < d ? j : i) - d, core = i < d ? i : j;
              value = (in[6].At({open, core, a, b}) -
                       in[6].At({open, core, b, a})) *
                      T(i < d ? -.5 : .5);
            }
          }
          out[2].At({i, j, a, b}) = value;
        }
      }
    }
  }
  for (std::size_t i = 0; i < d + o; ++i) {
    for (std::size_t j = 0; j < d; ++j) {
      for (std::size_t a = 0; a < v; ++a) {
        for (std::size_t b = 0; b < o + v; ++b) {
          T value{};
          if (i < d) {
            value =
                b < o ? T{.5} * in[4].At({i, j, a, b}) : closed(i, j, a, b - o);
          } else {
            value = T{.5} * (b < o ? in[7].At({i - d, j, a, b})
                                   : in[6].At({i - d, j, a, b - o}));
          }
          out[3].At({i, j, a, b}) = value;
        }
      }
    }
  }
  for (std::size_t i = 0; i < d; ++i) {
    for (std::size_t j = 0; j < d; ++j) {
      for (std::size_t a = 0; a < o + v; ++a) {
        for (std::size_t b = 0; b < o + v; ++b) {
          T value{};
          if (i != j && a != b) {
            if (a >= o && b >= o) {
              value = closed(i, j, a - o, b - o) - closed(i, j, b - o, a - o);
            } else if (a < o && b < o) {
              value = T{2} * strict(5, i, j, a, b);
            } else {
              const auto external = (a < o ? b : a) - o, open = a < o ? a : b;
              value = (in[4].At({i, j, external, open}) -
                       in[4].At({j, i, external, open})) *
                      T(a < o ? -.5 : .5);
            }
          }
          out[4].At({i, j, a, b}) = value;
        }
      }
    }
  }
}

// R[1] duals: Wang 2412.11029 Eqs.4-12. This is a residual projection,
// NOT Expand's adjoint. Native aa/bb inputs must be fermionic residuals.
template <LapackScalar T>
void ProjectPSACCSDInto(const std::array<NDArray<const T>, 5>& in,
                        const std::array<NDArray<T>, 9>& out) {
  const auto [d, o, v] = CheckPSACCSDStorage(out);
  CheckPSACCSDSpinBlocks(in, d, o, v);
  CheckPSACCSDOutputs(out, in);
  for (std::size_t i = 0; i < d; ++i) {
    for (std::size_t a = 0; a < v; ++a) {
      out[0].At({i, a}) = T{.5} * (in[0].At({i, a}) + in[1].At({i, o + a}));
    }
    for (std::size_t w = 0; w < o; ++w) {
      out[1].At({i, w}) = in[1].At({i, w});
    }
  }
  for (std::size_t w = 0; w < o; ++w) {
    for (std::size_t a = 0; a < v; ++a) {
      out[2].At({w, a}) = in[0].At({d + w, a});
    }
  }
  const auto pairs = ArrayMultiply(d, v);
  for (std::size_t p = 0; p < pairs; ++p) {
    for (std::size_t q = 0; q <= p; ++q) {
      const auto i = p / v, a = p % v, j = q / v, b = q % v;
      const T direct = in[2].At({i, j, a, b}) + in[4].At({i, j, o + a, o + b}) +
                       in[3].At({i, j, a, o + b}) + in[3].At({j, i, b, o + a});
      const T exchange =
          in[2].At({j, i, a, b}) + in[4].At({j, i, o + a, o + b}) +
          in[3].At({j, i, a, o + b}) + in[3].At({i, j, b, o + a});
      out[3].At({PairIndex(p, q, PairKind::kSymmetric)}) =
          (T{2} * direct + exchange) / T{6};
    }
  }
  for (std::size_t i = 0; i < d; ++i) {
    for (std::size_t j = 0; j < d; ++j) {
      for (std::size_t a = 0; a < v; ++a) {
        for (std::size_t w = 0; w < o; ++w) {
          const T direct = in[3].At({i, j, a, w}) + in[4].At({i, j, o + a, w}),
                  exchange =
                      in[3].At({j, i, a, w}) + in[4].At({j, i, o + a, w});
          out[4].At({i, j, a, w}) = (T{4} * direct + T{2} * exchange) / T{3};
        }
      }
    }
  }
  for (std::size_t w = 0; w < o; ++w) {
    for (std::size_t i = 0; i < d; ++i) {
      for (std::size_t a = 0; a < v; ++a) {
        for (std::size_t b = 0; b < v; ++b) {
          const T direct = in[2].At({d + w, i, a, b}) +
                           in[3].At({d + w, i, a, o + b}),
                  exchange = in[2].At({d + w, i, b, a}) +
                             in[3].At({d + w, i, b, o + a});
          out[6].At({w, i, a, b}) = (T{4} * direct + T{2} * exchange) / T{3};
        }
      }
    }
  }
  for (std::size_t w = 0; w < o; ++w) {
    for (std::size_t i = 0; i < d; ++i) {
      for (std::size_t a = 0; a < v; ++a) {
        for (std::size_t z = 0; z < o; ++z) {
          out[7].At({w, i, a, z}) = T{2} * in[3].At({d + w, i, a, z});
        }
      }
    }
  }
  for (std::size_t i = 1; i < d; ++i) {
    for (std::size_t j = 0; j < i; ++j) {
      for (std::size_t w = 1; w < o; ++w) {
        for (std::size_t z = 0; z < w; ++z) {
          out[5].At({PairIndex(i, j, PairKind::kAntisymmetric),
                     PairIndex(w, z, PairKind::kAntisymmetric)}) =
              T{.5} * in[4].At({i, j, w, z});
        }
      }
    }
  }
  for (std::size_t w = 1; w < o; ++w) {
    for (std::size_t z = 0; z < w; ++z) {
      for (std::size_t a = 1; a < v; ++a) {
        for (std::size_t b = 0; b < a; ++b) {
          out[8].At({PairIndex(w, z, PairKind::kAntisymmetric),
                     PairIndex(a, b, PairKind::kAntisymmetric)}) =
              T{.5} * in[2].At({d + w, d + z, a, b});
        }
      }
    }
  }
}

// Order active shared spatial columns D,O,V; relabel a beta-majority reference
// internally. Validate the full occupation contract before writing the mapping.
inline std::pair<std::array<std::size_t, 3>, std::size_t> SelectPSACCSDColumns(
    std::span<const double> alpha, std::span<const double> beta,
    std::size_t frozen, std::span<std::size_t> columns) {
  const auto rank = alpha.size();
  ArrayRequire(beta.size() == rank && columns.size() >= rank,
               ArrayErrorCode::kShape);
  for (auto occupations : {alpha, beta}) {
    ArrayRequire(
        !ArrayRangesOverlap(
            columns.data(), ArrayMultiply(columns.size(), sizeof(std::size_t)),
            occupations.data(), ArrayMultiply(rank, sizeof(double))),
        ArrayErrorCode::kAliasing);
  }
  std::array<std::size_t, 3> sizes{};
  bool alpha_open = false, beta_open = false;
  for (std::size_t p = 0; p < rank; ++p) {
    ArrayRequire(
        (alpha[p] == 0 || alpha[p] == 1) && (beta[p] == 0 || beta[p] == 1),
        ArrayErrorCode::kLayout);
    sizes[alpha[p] == beta[p] ? (alpha[p] == 1 ? 0 : 2) : 1]++;
    alpha_open |= alpha[p] > beta[p];
    beta_open |= beta[p] > alpha[p];
  }
  ArrayRequire(!(alpha_open && beta_open), ArrayErrorCode::kLayout);
  ArrayRequire(frozen <= sizes[0], ArrayErrorCode::kBounds);
  std::size_t cursor = 0;
  for (std::size_t domain = 0; domain < 3; ++domain) {
    std::size_t closed_seen = 0;
    for (std::size_t p = 0; p < rank; ++p) {
      const auto part = alpha[p] == beta[p] ? (alpha[p] == 1 ? 0UZ : 2UZ) : 1UZ;
      if (part == domain && (part != 0 || closed_seen++ >= frozen)) {
        columns[cursor++] = p;
      }
    }
  }
  sizes[0] -= frozen;
  return {sizes, beta_open ? 1UZ : 0UZ};
}

}  // namespace autoqc
#endif  // AUTOQC_CC_ROCC_HPP
