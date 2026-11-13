#include "mdgint.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "core.hpp"
#include "gto.hpp"
#include "runtime.hpp"

namespace mdgint {

bool NativeHotBatchAvailable(const ShellBatchView& shells) {
  const int bra = shells[0][0].angular + shells[1][0].angular;
  const int ket = shells[2][0].angular + shells[3][0].angular;
  return (bra == 0 && ket == 0) || (bra == 2 && ket == 2) ||
         (bra == 4 && ket == 4) || (bra == 5 && ket == 1);
}

std::vector<double> NativeHotBatch(const ShellBatchView& shells,
                                   Representation representation) {
  const int bra = shells[0][0].angular + shells[1][0].angular;
  const int ket = shells[2][0].angular + shells[3][0].angular;
  switch (13 * bra + ket) {
    case 0:
#if MDGINT_SIMD_WIDTH == 8
      if (representation == Representation::Spherical &&
          shells[0].size() <= 2) {
        return NativeQuartets<0, 0, 0, 0, double, true>(shells);
      }
#endif
      return NativeDispatchHotQuartets<0>(shells, representation);
    case 28:
#if MDGINT_SIMD_WIDTH == 8
      // Avoid padding one occupied lane for these measured low-order shapes.
      if (representation == Representation::Spherical &&
          shells[0].size() == 1) {
        if (shells[0][0].angular == 1 && shells[2][0].angular == 1) {
          return NativeQuartets<1, 1, 1, 1, double, true>(shells);
        }
        if (shells[0][0].angular == 2 && shells[2][0].angular == 2) {
          return NativeQuartets<2, 0, 2, 0, double, true>(shells);
        }
      }
#endif
      return NativeDispatchHotQuartets<2>(shells, representation);
    case 56:
      return NativeDispatchHotQuartets<4>(shells, representation);
    case 66:
      return NativeDispatchHotQuartets<5>(shells, representation);
    default:
      throw std::logic_error("Unmigrated native quartet angular group");
  }
}

template <typename Vector>
static std::vector<double> NativeDefaultBatch(const ShellBatchView& shells,
                                              Representation representation) {
  const bool pure = representation == Representation::Spherical;
  const bool fold =
      pure
          ? NativeCanFoldCoulomb<std::is_same_v<Vector, double>, true>(shells)
          : NativeCanFoldCoulomb<std::is_same_v<Vector, double>, false>(shells);
  return NativeFoldCoulomb(fold, [&](bool fold_pairs) {
    const auto prepare_bra = [&]<bool kPure>() {
#if MDGINT_SIMD_WIDTH == 8
      if constexpr (std::is_same_v<Vector, NativeMD4HalfVector>) {
        const auto a = shells[0], b = shells[1];
        switch (a[0].angular * 7 + b[0].angular) {
          case 0:
            return NativePreparePairs<0, 0, Vector, kPure>(a, b, 1, fold_pairs);
          case 1:
            return NativePreparePairs<0, 1, Vector, kPure>(a, b, 1, fold_pairs);
          case 2:
            return NativePreparePairs<0, 2, Vector, kPure>(a, b, 1, fold_pairs);
          case 7:
            return NativePreparePairs<1, 0, Vector, kPure>(a, b, 1, fold_pairs);
          case 8:
            return NativePreparePairs<1, 1, Vector, kPure>(a, b, 1, fold_pairs);
          case 14:
            return NativePreparePairs<2, 0, Vector, kPure>(a, b, 1, fold_pairs);
          default:
            throw std::logic_error("Unmatched narrow pair angular group");
        }
      } else
#endif
      {
        return NativePreparePairDispatch<Vector, kPure>(shells[0], shells[1], 1,
                                                        fold_pairs);
      }
    };
    const auto bra = pure ? prepare_bra.template operator()<true>()
                          : prepare_bra.template operator()<false>();
    const auto ket = pure ? NativePreparePairDispatch<double, true>(
                                shells[2], shells[3], -1, fold_pairs)
                          : NativePreparePairDispatch<double, false>(
                                shells[2], shells[3], -1, fold_pairs);
    std::array<int, 4> n, angular;
    for (int axis = 0; axis < 4; ++axis) {
      angular[axis] = shells[axis][0].angular;
      n[axis] = Components(angular[axis], representation);
    }
    using Dispatch = std::vector<double> (*)(
        const NativePairBatch<Vector>&, const NativePairBatch<double>&,
        const std::array<int, 4>&, const std::array<int, 4>&, bool);
    constexpr int kOrders = std::is_same_v<Vector, NativeMD4Vector> ? 13 : 3;
    static constexpr auto kTable =
        []<std::size_t... kI>(std::index_sequence<kI...>) {
          return std::array<Dispatch, sizeof...(kI)>{
              &NativeDispatchQuartets<kI, Vector>...};
        }(std::make_index_sequence<kOrders>{});
    return kTable[bra.order](bra, ket, n, angular, pure);
  });
}

std::vector<double> NativeSingleContractionBatch(
    const ShellBatchView& shells, Representation representation) {
  if (NativeHotBatchAvailable(shells)) {
    return NativeHotBatch(shells, representation);
  }
#if MDGINT_SIMD_WIDTH == 8
  // Bound the Hermite working set when most SIMD lanes are empty.
  if (representation == Representation::Spherical && shells[0].size() < 4 &&
      shells[0][0].angular + shells[1][0].angular == 12 &&
      shells[2][0].angular + shells[3][0].angular == 12) {
    return NativeFactoredQuartets<6, 6, 6, 6, double, true>(shells);
  }
  // Keep the largest Hermite matrices in scalar ket storage for short batches.
  if (representation == Representation::Spherical && shells[0].size() < 4 &&
      shells[0][0].angular + shells[1][0].angular >= 11 &&
      shells[2][0].angular == 0 && shells[3][0].angular == 0) {
    const ShellBatchView reversed{shells[2], shells[3], shells[0], shells[1]};
    const auto values = NativeSingleContractionBatch(reversed, representation);
    const auto bra_count = shells[0].size(), ket_count = shells[2].size();
    const int nab =
        (2 * shells[0][0].angular + 1) * (2 * shells[1][0].angular + 1);
    std::vector<double> output(values.size());
    for (std::size_t kl = 0; kl < ket_count; ++kl) {
      for (std::size_t ij = 0; ij < bra_count; ++ij) {
        std::copy_n(values.data() + (ij * ket_count + kl) * nab, nab,
                    output.data() + (kl * bra_count + ij) * nab);
      }
    }
    return output;
  }
#endif
#if MDGINT_SIMD_WIDTH == 8 && defined(MDGINT_PROJECTION_AVX512VL)
  if (representation == Representation::Spherical && shells[0].size() <= 4 &&
      shells[0][0].angular == shells[1][0].angular) {
    const int a = shells[0][0].angular;
    const int c = shells[2][0].angular, d = shells[3][0].angular;
    if (a == 1 && ((c == 2 && d == 3) || (c == 3 && (d == 2 || d == 3)) ||
                   (c == 4 && d == 4)))
      return NativeLowHalfQuartets<2>(shells);
    if (a == 2 && c == 3 && d == 3)
      return NativeLowHalfQuartets<4>(shells);
    if (a == 3 && ((c == 1 && d == 5) || (c == 5 && d == 1)))
      return NativeLowHalfQuartets<6>(shells);
  }
  // Short high-order batches halve Hermite storage without splitting occupied
  // lanes.
  if (representation == Representation::Spherical && shells[0].size() <= 4 &&
      shells[0][0].angular + shells[1][0].angular >= 8 &&
      shells[2][0].angular + shells[3][0].angular >= 8) {
    const auto bra = NativePreparePairDispatch<NativeMD4HalfVector, true>(
        shells[0], shells[1], 1);
    const auto ket =
        NativePreparePairDispatch<double, true>(shells[2], shells[3], -1);
    std::array<int, 4> n, angular;
    for (int axis = 0; axis < 4; ++axis) {
      angular[axis] = shells[axis][0].angular;
      n[axis] = 2 * angular[axis] + 1;
    }
    using Dispatch = std::vector<double> (*)(
        const NativePairBatch<NativeMD4HalfVector>&,
        const NativePairBatch<double>&, const std::array<int, 4>&,
        const std::array<int, 4>&);
    static constexpr auto table =
        []<std::size_t... kI>(std::index_sequence<kI...>) {
          return std::array<Dispatch, sizeof...(kI)>{
              &NativeDispatchHighQuartets<kI + 8>...};
        }(std::make_index_sequence<5>{});
    return table[bra.order - 8](bra, ket, n, angular);
  }
#endif
#if MDGINT_SIMD_WIDTH == 8
  if (representation == Representation::Spherical && shells[0].size() == 1 &&
      shells[0][0].angular + shells[1][0].angular <= 2 &&
      shells[2][0].angular + shells[3][0].angular <= 3) {
    return NativeDefaultBatch<double>(shells, representation);
  }
  if (shells[0].size() <= 4 &&
      shells[0][0].angular + shells[1][0].angular <= 2) {
    return NativeDefaultBatch<NativeMD4HalfVector>(shells, representation);
  }
#endif
  return NativeDefaultBatch<NativeMD4Vector>(shells, representation);
}

// Reuse primitive geometry across contraction columns.
template <class T>
struct NativeGeneralPair {
  std::size_t count;
  Vec3 origin;
  std::pmr::vector<NativeHermite<T>> hermites;
  std::vector<T, NativeOverwriteAllocator<T>> matrix;
  std::pmr::vector<double> weights;
};

template <int kA, int kB, class T>
static NativeGeneralPair<T> NativePrepareGeneralPair(const Shell& left,
                                                     const Shell& right,
                                                     int phase) {
  constexpr int width = kNativeLaneCount<T>;
  constexpr int entries = HermiteCount(kA + kB) * NativeAOCount<true>(kA, kB);
  NativeGeneralPair<T> result{
      0, left.center,
      std::pmr::vector<NativeHermite<T>>{NativePairMemoryResource()},
      std::vector<T, NativeOverwriteAllocator<T>>{
          NativeOverwriteAllocator<T>{NativePairMemoryResource()}},
      std::pmr::vector<double>{NativePairMemoryResource()}};
  std::array<std::array<std::size_t, 2>, 128> indices;
  std::array<double, 16> left_scale{}, right_scale{};
  for (std::size_t i = 0; i < left.exponents.size(); ++i) {
    for (int c = 0; c < left.contractions; ++c) {
      left_scale[i] =
          std::max(left_scale[i],
                   std::abs(left.coefficients[c * left.exponents.size() + i]));
    }
  }
  for (std::size_t i = 0; i < right.exponents.size(); ++i) {
    for (int c = 0; c < right.contractions; ++c) {
      right_scale[i] = std::max(
          right_scale[i],
          std::abs(right.coefficients[c * right.exponents.size() + i]));
    }
  }
  result.weights.reserve(left.exponents.size() * right.exponents.size() *
                         left.contractions * right.contractions);
  const bool fold = &left == &right;
  for (std::size_t r = 0; r < right.exponents.size(); ++r) {
    for (std::size_t l = fold ? r : 0; l < left.exponents.size(); ++l) {
      const auto ls = left_scale[l], rs = right_scale[r];
      if (ls == 0 || rs == 0) {
        continue;
      }
      indices[result.count++] = {l, r};
      for (int ca = 0; ca < left.contractions; ++ca) {
        for (int cb = 0; cb < right.contractions; ++cb) {
          double w = (left.coefficients[ca * left.exponents.size() + l] / ls) *
                     (right.coefficients[cb * right.exponents.size() + r] / rs);
          if (fold && l != r) {
            w += (left.coefficients[ca * left.exponents.size() + r] / rs) *
                 (right.coefficients[cb * right.exponents.size() + l] / ls);
          }
          result.weights.push_back(w);
        }
      }
    }
  }
  const auto norm = [](int l) {
    return std::sqrt((2 * l + 1) / (4 * std::numbers::pi));
  };
  auto& basis = result;
  const auto groups = (basis.count + width - 1) / width;
  basis.hermites.resize(groups);
  basis.matrix.resize(groups * entries);
  std::array<T, 3> lc, rc;
  for (int axis = 0; axis < 3; ++axis) {
    lc[axis] = T(left.center[axis]);
    rc[axis] = T(right.center[axis]);
  }
  for (std::size_t group = 0; group < groups; ++group) {
    std::array<double, width> alpha{}, beta{}, ca{}, cb{};
    for (int lane = 0; lane < width; ++lane) {
      const auto [l, r] =
          indices[std::min(group * width + lane, basis.count - 1)];
      alpha[lane] = left.exponents[l];
      beta[lane] = right.exponents[r];
      ca[lane] = norm(kA) * left_scale[l];
      cb[lane] = norm(kB) * right_scale[r];
    }
    NativeMakePairBasis<kA, kB, true>(
        NativeLoadLanes<T>(alpha.data()), NativeLoadLanes<T>(ca.data()), lc,
        NativeLoadLanes<T>(beta.data()), NativeLoadLanes<T>(cb.data()), rc,
        phase, &basis.hermites[group], basis.matrix.data() + group * entries);
  }
  return result;
}

template <class T>
static NativeGeneralPair<T> NativePrepareGeneralPair(const Shell& a,
                                                     const Shell& b,
                                                     int phase) {
  switch (3 * a.angular + b.angular) {
    // Keep the real template arguments explicit for this temporary probe.
    case 0:
      return NativePrepareGeneralPair<0, 0, T>(a, b, phase);
    case 1:
      return NativePrepareGeneralPair<0, 1, T>(a, b, phase);
    case 2:
      return NativePrepareGeneralPair<0, 2, T>(a, b, phase);
    case 3:
      return NativePrepareGeneralPair<1, 0, T>(a, b, phase);
    case 4:
      return NativePrepareGeneralPair<1, 1, T>(a, b, phase);
    case 5:
      return NativePrepareGeneralPair<1, 2, T>(a, b, phase);
    case 6:
      return NativePrepareGeneralPair<2, 0, T>(a, b, phase);
    case 7:
      return NativePrepareGeneralPair<2, 1, T>(a, b, phase);
    case 8:
      return NativePrepareGeneralPair<2, 2, T>(a, b, phase);
    default:
      throw std::logic_error("Higher general batch angular range");
  }
}

template <int kBra, int kC, int kD>
static std::pmr::vector<double> NativeGeneralProject(
    const NativeGeneralPair<NativeMD4Vector>& bra,
    const NativeGeneralPair<double>& ket, std::size_t columns,
    const std::array<int, 4>& n, const std::array<int, 4>& angular) {
  using T = NativeMD4Vector;
  constexpr int width = kNativeLaneCount<T>, np = HermiteCount(kBra);
  constexpr int degree = kC + kD, nr = HermiteCount(kBra + degree);
  constexpr int nq = HermiteCount(degree), ncd = NativeAOCount<true>(kC, kD);
  using Kernel = NativeMD4<kBra, degree, true>;
  const auto* gemm = Kernel::template PrepareTransform1<kC, kD, T>();
  using Row = std::array<T, np>;
  const int nab = n[0] * n[1];
  const auto& b = bra;
  const auto& k = ket;
  const auto functions = NativeSelectQuartetFunctions<kBra, T, true>(angular);
  const auto* table = BoysInterpolationTable<25>().data();
  std::pmr::vector<double> output(columns * b.count * nab * ncd,
                                  NativePairMemoryResource());
  std::pmr::vector<Row> pcd(columns * ncd, NativePairMemoryResource());
  std::pmr::vector<T> rk(columns * nr, NativePairMemoryResource()),
      result(columns * nab * ncd, NativePairMemoryResource());
  for (std::size_t group = 0; group < b.hermites.size(); ++group) {
    std::fill(pcd.begin(), pcd.end(), Row{});
    std::fill(rk.begin(), rk.end(), T(0));
    std::fill(result.begin(), result.end(), T(0));
    const auto& h = b.hermites[group];
    for (std::size_t q = 0; q < k.count; ++q) {
      const auto& g = k.hermites[q];
      std::array<T, 3> delta;
      for (int axis = 0; axis < 3; ++axis) {
        delta[axis] = T(b.origin[axis] - k.origin[axis]) + h.shift[axis] -
                      T(g.shift[axis]);
      }
      std::array<T, nr> r;
      NativeComputeRInline<kBra + degree>(h.exponent, T(g.exponent), delta,
                                          h.coefficient * T(g.coefficient),
                                          r.data(), table);
      std::array<Row, ncd> one{};
      std::array<Row, HermiteCount(degree - 1)> pq;
      Kernel::template Transform1<kC, kD, T>(r.data(),
                                             k.matrix.data() + q * nq * ncd,
                                             pq.data(), one.data(), gemm);
      for (std::size_t c = 0; c < columns; ++c) {
        const double w = ket.weights[q * columns + c];
        if (w == 0) {
          continue;
        }
        for (int i = HermiteCount(degree - 1); i < nr; ++i) {
          rk[c * nr + i] += T(w * g.inverse) * r[i];
        }
        for (int cd = 0; cd < ncd; ++cd) {
          for (int i = 0; i < np; ++i) {
            pcd[c * ncd + cd][i] += T(w) * one[cd][i];
          }
        }
      }
    }
    for (std::size_t c = 0; c < columns; ++c) {
      Kernel::template ProjectKet<T, kC, kD>(rk.data() + c * nr,
                                             pcd.data() + c * ncd);
    }
    functions.transform2(static_cast<int>(columns * ncd), h,
                         b.matrix.data() + group * np * nab, pcd.data(),
                         result.data());
    const auto first = group * width;
    const auto active =
        static_cast<int>(std::min<std::size_t>(width, b.count - first));
    NativeStoreQuartets<true>(n, active, columns, 0, b.count, first,
                              result.data(), output.data());
  }
  return output;
}

template <int kBra>
static std::pmr::vector<double> NativeGeneralProjectDispatch(
    const NativeGeneralPair<NativeMD4Vector>& bra,
    const NativeGeneralPair<double>& ket, std::size_t columns,
    const std::array<int, 4>& n, const std::array<int, 4>& angular) {
  using F = std::pmr::vector<double> (*)(
      const NativeGeneralPair<NativeMD4Vector>&,
      const NativeGeneralPair<double>&, std::size_t, const std::array<int, 4>&,
      const std::array<int, 4>&);
  static constexpr std::array<F, 9> kTable{
      NativeGeneralProject<kBra, 0, 0>, NativeGeneralProject<kBra, 0, 1>,
      NativeGeneralProject<kBra, 0, 2>, NativeGeneralProject<kBra, 1, 0>,
      NativeGeneralProject<kBra, 1, 1>, NativeGeneralProject<kBra, 1, 2>,
      NativeGeneralProject<kBra, 2, 0>, NativeGeneralProject<kBra, 2, 1>,
      NativeGeneralProject<kBra, 2, 2>};
  return kTable[3 * angular[2] + angular[3]](bra, ket, columns, n, angular);
}
// Eligibility and live scratch capacity are checked before entry.
static std::vector<double> NativeHigherGeneralBatch(
    const ShellBatchView& batch) {
  using T = NativeMD4Vector;
  std::array<int, 4> angular{}, n{};
  std::array<std::size_t, 4> ctr{};
  for (std::size_t axis = 0; axis < 4; ++axis) {
    angular[axis] = batch[axis][0].angular;
    n[axis] = 2 * angular[axis] + 1;
    ctr[axis] = batch[axis][0].contractions;
  }
  const std::size_t ab = ctr[0] * ctr[1], cd = ctr[2] * ctr[3];
  const std::size_t block = n[0] * n[1] * n[2] * n[3];
  std::pmr::vector<NativeGeneralPair<T>> bra{NativePairMemoryResource()};
  std::pmr::vector<NativeGeneralPair<double>> ket{NativePairMemoryResource()};
  bra.reserve(batch[0].size());
  ket.reserve(batch[2].size());
  for (std::size_t i = 0; i < batch[0].size(); ++i) {
    bra.push_back(NativePrepareGeneralPair<T>(batch[0][i], batch[1][i], 1));
  }
  for (std::size_t j = 0; j < batch[2].size(); ++j) {
    ket.push_back(
        NativePrepareGeneralPair<double>(batch[2][j], batch[3][j], -1));
  }
  std::vector<double> output(batch[0].size() * batch[2].size() * ab * cd *
                             block);
  using Dispatch = decltype(&NativeGeneralProjectDispatch<0>);
  static constexpr std::array<Dispatch, 5> kDispatch{
      NativeGeneralProjectDispatch<0>, NativeGeneralProjectDispatch<1>,
      NativeGeneralProjectDispatch<2>, NativeGeneralProjectDispatch<3>,
      NativeGeneralProjectDispatch<4>};
  for (std::size_t j = 0; j < ket.size(); ++j) {
    for (std::size_t i = 0; i < bra.size(); ++i) {
      const auto np = bra[i].count, nq = ket[j].count;
      if (np == 0 || nq == 0) {
        continue;
      }
      auto values =
          kDispatch[angular[0] + angular[1]](bra[i], ket[j], cd, n, angular);
      std::pmr::vector<double> projected(block * cd * ab,
                                         NativePairMemoryResource());
      for (std::size_t column = 0; column < cd; ++column) {
        mdgint::BlasNativeGemm<double, mdgint::BlasOperation::kTranspose,
                               mdgint::BlasOperation::kNone>(
            block, ab, np, 1., values.data() + column * np * block, block,
            bra[i].weights.data(), ab, 0.,
            projected.data() + column * block * ab, ab);
      }
      const auto begin = (j * bra.size() + i) * block * ab * cd;
      for (std::size_t c0 = 0; c0 < ab; ++c0) {
        for (std::size_t c1 = 0; c1 < cd; ++c1) {
          for (std::size_t a = 0; a < static_cast<std::size_t>(n[0]); ++a) {
            for (std::size_t b = 0; b < static_cast<std::size_t>(n[1]); ++b) {
              for (std::size_t c = 0; c < static_cast<std::size_t>(n[2]); ++c) {
                for (std::size_t d = 0; d < static_cast<std::size_t>(n[3]);
                     ++d) {
                  const auto angular_index =
                      ((a * n[1] + b) * n[2] + c) * n[3] + d;
                  const auto target =
                      (((c0 / ctr[1] * n[0] + a) * (ctr[1] * n[1]) +
                        c0 % ctr[1] * n[1] + b) *
                           (ctr[2] * n[2]) +
                       c1 / ctr[3] * n[2] + c) *
                          (ctr[3] * n[3]) +
                      c1 % ctr[3] * n[3] + d;
                  output[begin + target] =
                      projected[(c1 * block + angular_index) * ab + c0];
                }
              }
            }
          }
        }
      }
    }
  }
  return output;
}

static bool GeneralCoulombWorkspaceFits(const ShellBatchView& shells) {
  constexpr auto entries = kPairCacheLimit / sizeof(double);
  constexpr auto pair_entries = kPairCacheLimit / sizeof(NativeHermite<double>);
  std::array<std::size_t, 2> maximum{}, columns{}, storage{};
  const bool higher = shells[0][0].angular + shells[1][0].angular +
                          shells[2][0].angular + shells[3][0].angular >
                      2;
  for (std::size_t side = 0; side < 2; ++side) {
    const auto a = 2 * side, b = a + 1;
    columns[side] = static_cast<std::size_t>(shells[a][0].contractions) *
                    static_cast<std::size_t>(shells[b][0].contractions);
    std::size_t total = 0;
    for (std::size_t i = 0; i < shells[a].size(); ++i) {
      const auto na = shells[a][i].exponents.size();
      const auto nb = shells[b][i].exponents.size();
      if (na > pair_entries / nb) {
        return false;
      }
      const auto count = na * nb;
      if (count > pair_entries - total) {
        return false;
      }
      total += count;
      maximum[side] = std::max(maximum[side], count);
      if (higher) {
        constexpr auto width = kNativeLaneCount<NativeMD4Vector>;
        const auto rounded =
            side == 0 ? (count + width - 1) / width * width : count;
        const auto matrix =
            HermiteCount(shells[a][0].angular + shells[b][0].angular) *
            (2 * shells[a][0].angular + 1) * (2 * shells[b][0].angular + 1);
        storage[side] += rounded * (6 + matrix) + count * columns[side];
      }
    }
    if (total > entries / columns[side]) {
      return false;
    }
  }
  if (higher) {
    // Eligibility bounds pairs<=64, primitive pairs<=128 and columns<=16.
    std::size_t block = 1;
    for (const auto axis : shells) {
      block *= 2 * axis[0].angular + 1;
    }
    // Returned payload and retained pool capacity are outside this live-scratch
    // cap.
    const auto units = 2 * (storage[0] + storage[1]) +
                       2 * maximum[0] * block * columns[1] +
                       block * columns[0] * columns[1] + (std::size_t{1} << 19);
    return units <= entries;
  }
  // Bound R/projection scratch; oversized batches retain the original kernel.
  return maximum[0] <= entries / maximum[1] &&
         columns[0] <= entries / maximum[1] - maximum[0];
}
// Reuse primitive geometry across contraction columns, then project both pairs.
template <class T, int kOrder, bool kSplit = false, bool kSingleD = false>
static std::vector<double> NativeGeneralBatch(const ShellBatchView& shells) {
  static_assert(!kSplit || kOrder == 2);
  static_assert(!kSingleD || (kOrder == 2 && !kSplit));
  static_assert(!(kSplit || kOrder == 1) || [] {
    for (int p = 0; p < 3; ++p) {
      for (int axis = 0; axis < 3; ++axis) {
        if ((kNativePureCoefficients<1>[axis * 3 +
                                        NativeOrbitalIndex<true>(p, 3)] != 0) !=
            (axis == p)) {
          return false;
        }
      }
    }
    return true;
  }());
  constexpr auto width = kNativeLaneCount<T>;
  constexpr std::size_t kKetBlock = 32, kComponents = kOrder == 2
                                                          ? (kSingleD ? 5 : 9)
                                                          : 2 * kOrder + 1;
  constexpr std::size_t kProjectionComponents =
      kSplit || kSingleD ? kComponents : 1;
  std::size_t angular_axis = 0, component_stride = 1, second_stride = 1;
  if constexpr (kOrder != 0) {
    while (shells[angular_axis][0].angular == 0) {
      ++angular_axis;
    }
    for (std::size_t axis = angular_axis + 1; axis < 4; ++axis) {
      component_stride *=
          static_cast<std::size_t>(shells[axis][0].contractions);
    }
  }
  if constexpr (kOrder == 2 && !kSingleD) {
    auto second_axis = angular_axis + 1;
    while (shells[second_axis][0].angular == 0) {
      ++second_axis;
    }
    for (auto axis = second_axis + 1; axis < 4; ++axis) {
      second_stride *= static_cast<std::size_t>(shells[axis][0].contractions);
    }
  }
  const double norm = std::sqrt(1 / (4 * std::numbers::pi));
  std::array<std::vector<NativeHermite<double>>, 2> pairs;
  std::array<std::vector<double>, 2> weights;
  std::array<std::vector<std::array<
                 double, kOrder == 2 && !kSplit ? (kSingleD ? 50 : 90) : 12>>,
             kOrder != 0 ? 2 : 0>
      transforms;
  std::array<std::vector<std::size_t>, 2> offsets;
  std::array<std::size_t, 2> columns{};
  std::size_t max_bra = 0, max_ket = 0;
  for (std::size_t side = 0; side < 2; ++side) {
    const auto a = 2 * side, b = a + 1;
    columns[side] = static_cast<std::size_t>(shells[a][0].contractions) *
                    static_cast<std::size_t>(shells[b][0].contractions);
    offsets[side].reserve(shells[a].size() + 1);
    std::size_t primitives = 0;
    for (std::size_t i = 0; i < shells[a].size(); ++i) {
      primitives +=
          shells[a][i].exponents.size() * shells[b][i].exponents.size();
    }
    pairs[side].reserve(primitives);
    if constexpr (kOrder != 0) {
      if (kSplit || side == angular_axis / 2) {
        transforms[side].reserve(primitives);
      }
    }
    weights[side].reserve(primitives * columns[side]);
    offsets[side].push_back(0);
    for (std::size_t i = 0; i < shells[a].size(); ++i) {
      const auto& left = shells[a][i];
      const auto& right = shells[b][i];
      const bool fold = &left == &right;
      for (std::size_t r = 0; r < right.exponents.size(); ++r) {
        for (std::size_t l = fold ? r : 0; l < left.exponents.size(); ++l) {
          double left_scale = 0, right_scale = 0;
          for (int c = 0; c < left.contractions; ++c) {
            left_scale = std::max(
                left_scale,
                std::abs(left.coefficients[static_cast<std::size_t>(c) *
                                               left.exponents.size() +
                                           l]));
          }
          for (int c = 0; c < right.contractions; ++c) {
            right_scale = std::max(
                right_scale,
                std::abs(right.coefficients[static_cast<std::size_t>(c) *
                                                right.exponents.size() +
                                            r]));
          }
          if (left_scale == 0 || right_scale == 0) {
            continue;
          }
          std::array<double, kOrder == 0             ? 1
                             : kOrder == 1 || kSplit ? 12
                                                     : (kSingleD ? 50 : 90)>
              e;
          NativeHermite<double> pair;
          const auto prepare = [&]<int kA, int kB>() {
            NativeMakePairBasis<kA, kB, true>(
                left.exponents[l], norm * left_scale * std::sqrt(2 * kA + 1.),
                left.center, right.exponents[r],
                norm * right_scale * std::sqrt(2 * kB + 1.), right.center,
                side == 0 ? 1 : -1, &pair, e.data());
          };
          if constexpr (kOrder != 0) {
            if constexpr (kOrder == 2 && !kSplit) {
              if constexpr (kSingleD) {
                if (left.angular == 2) {
                  prepare.template operator()<2, 0>();
                } else if (right.angular == 2) {
                  prepare.template operator()<0, 2>();
                } else {
                  prepare.template operator()<0, 0>();
                }
              } else if (left.angular == 1) {
                prepare.template operator()<1, 1>();
              } else {
                prepare.template operator()<0, 0>();
              }
            } else if (left.angular == 1) {
              prepare.template operator()<1, 0>();
            } else if (right.angular == 1) {
              prepare.template operator()<0, 1>();
            } else {
              prepare.template operator()<0, 0>();
            }
            if (kSplit || side == angular_axis / 2) {
              transforms[side].push_back(e);
            }
          } else {
            prepare.template operator()<0, 0>();
          }
          pairs[side].push_back(pair);
          for (int ca = 0; ca < left.contractions; ++ca) {
            for (int cb = 0; cb < right.contractions; ++cb) {
              double weight = (left.coefficients[static_cast<std::size_t>(ca) *
                                                     left.exponents.size() +
                                                 l] /
                               left_scale) *
                              (right.coefficients[static_cast<std::size_t>(cb) *
                                                      right.exponents.size() +
                                                  r] /
                               right_scale);
              // Same-shell geometry is invariant; contraction columns need both
              // weights.
              if (fold && l != r) {
                weight += (left.coefficients[static_cast<std::size_t>(ca) *
                                                 left.exponents.size() +
                                             r] /
                           right_scale) *
                          (right.coefficients[static_cast<std::size_t>(cb) *
                                                  right.exponents.size() +
                                              l] /
                           left_scale);
              }
              weights[side].push_back(weight);
            }
          }
        }
      }
      const auto count = pairs[side].size() - offsets[side].back();
      (side == 0 ? max_bra : max_ket) =
          std::max(side == 0 ? max_bra : max_ket, count);
      offsets[side].push_back(pairs[side].size());
    }
  }
  // Contract rows while hot instead of retaining the full primitive matrix.
  const auto rows = std::min(max_ket, kKetBlock);
  std::vector<double> rmatrix(kComponents * max_bra * rows),
      intermediate(kProjectionComponents * rows * columns[0]),
      projected(kOrder != 0 ? kProjectionComponents * columns[0] * columns[1]
                            : 0);
  std::vector<double> output(kComponents * shells[0].size() * shells[2].size() *
                             columns[0] * columns[1]);
  const auto* table = BoysInterpolationTable<25>().data();
  for (std::size_t q = 0; q < shells[2].size(); ++q) {
    for (std::size_t p = 0; p < shells[0].size(); ++p) {
      const auto np = offsets[0][p + 1] - offsets[0][p];
      const auto nq = offsets[1][q + 1] - offsets[1][q];
      if (np == 0 || nq == 0) {
        continue;
      }
      for (std::size_t begin = 0; begin < nq; begin += kKetBlock) {
        const auto count = std::min(kKetBlock, nq - begin);
        // Reuse bra lanes across this ket panel without changing GEMM order.
        for (std::size_t ip = 0; ip < np; ip += width) {
          std::array<double, width> exponent{}, coefficient{};
          std::array<std::array<double, width>, 3> shift{};
          for (int lane = 0; lane < width; ++lane) {
            const auto& bra =
                pairs[0][offsets[0][p] + std::min(ip + lane, np - 1)];
            exponent[lane] = bra.exponent;
            coefficient[lane] = bra.coefficient;
            for (std::size_t axis = 0; axis < 3; ++axis) {
              shift[axis][lane] =
                  (shells[0][p].center[axis] - shells[2][q].center[axis]) +
                  bra.shift[axis];
            }
          }
          constexpr auto kTransformEntries =
              kOrder == 0 ? 0
                          : (kOrder == 1 || kSplit ? 12 : (kSingleD ? 50 : 90));
          std::array<T, kTransformEntries> bra_transform;
          if constexpr (kOrder != 0) {
            if (kSplit || angular_axis < 2) {
              for (std::size_t entry = 0; entry < kTransformEntries; ++entry) {
                std::array<double, width> lanes{};
                for (int lane = 0; lane < width; ++lane) {
                  lanes[lane] =
                      transforms[0][offsets[0][p] + std::min(ip + lane, np - 1)]
                                [entry];
                }
                bra_transform[entry] = NativeLoadLanes<T>(lanes.data());
              }
            }
          }
          const T bra_exponent = NativeLoadLanes<T>(exponent.data());
          const T bra_coefficient = NativeLoadLanes<T>(coefficient.data());
          const std::array<T, 3> bra_shift{NativeLoadLanes<T>(shift[0].data()),
                                           NativeLoadLanes<T>(shift[1].data()),
                                           NativeLoadLanes<T>(shift[2].data())};
          for (std::size_t iq = 0; iq < count; ++iq) {
            const auto& ket = pairs[1][offsets[1][q] + begin + iq];
            const std::array<T, 3> delta{bra_shift[0] - T(ket.shift[0]),
                                         bra_shift[1] - T(ket.shift[1]),
                                         bra_shift[2] - T(ket.shift[2])};
            std::array<T, HermiteCount(kOrder)> r;
            NativeComputeRInline<kOrder>(bra_exponent, T(ket.exponent), delta,
                                         bra_coefficient * T(ket.coefficient),
                                         r.data(), table);
            for (std::size_t angular = 0; angular < kComponents; ++angular) {
              T value = r[0];
              if constexpr (kOrder != 0) {
                value = T(0);
                if constexpr (kSplit) {
                  // Each p has only constant and axial Hermite terms; ket E
                  // already carries its derivative sign.
                  const auto ca = angular / 3, cb = angular % 3;
                  const auto na =
                      NativeOrbitalIndex<true>(static_cast<int>(ca), 3);
                  const auto nb =
                      NativeOrbitalIndex<true>(static_cast<int>(cb), 3);
                  const auto& e = transforms[1][offsets[1][q] + begin + iq];
                  Powers sum{};
                  ++sum[ca];
                  ++sum[cb];
                  const T x0 = bra_transform[na],
                          x1 = bra_transform[(ca + 1) * 3 + na];
                  value = (r[0] * x0 + r[ca + 1] * x1) * T(e[nb]) +
                          (r[cb + 1] * x0 + r[HermiteIndex(sum)] * x1) *
                              T(e[(cb + 1) * 3 + nb]);
                } else if constexpr (kOrder == 1) {
                  // A pure p component has only constant and axial terms.
                  const auto native =
                      NativeOrbitalIndex<true>(static_cast<int>(angular), 3);
                  const T e0 = angular_axis < 2
                                   ? bra_transform[native]
                                   : T(transforms[1][offsets[1][q] + begin + iq]
                                                 [native]);
                  const T e1 = angular_axis < 2
                                   ? bra_transform[(angular + 1) * 3 + native]
                                   : T(transforms[1][offsets[1][q] + begin + iq]
                                                 [(angular + 1) * 3 + native]);
                  value = r[0] * e0 + r[angular + 1] * e1;
                } else {
                  const auto native =
                      kOrder == 1 || kSingleD
                          ? NativeOrbitalIndex<true>(static_cast<int>(angular),
                                                     kComponents)
                          : NativeOrbitalIndex<true>(
                                static_cast<int>(angular / 3), 3) +
                                3 * NativeOrbitalIndex<true>(
                                        static_cast<int>(angular % 3), 3);
                  for (std::size_t t = 0; t < HermiteCount(kOrder); ++t) {
                    const T e =
                        angular_axis < 2
                            ? bra_transform[t * kComponents + native]
                            : T(transforms[1][offsets[1][q] + begin + iq]
                                          [t * kComponents + native]);
                    value += r[t] * e;
                  }
                }
              }
              std::array<double, width> values{};
              if constexpr (std::is_scalar_v<T>) {
                values[0] = value;
              } else {
                value.store_unaligned(values.data());
              }
              std::copy_n(
                  values.begin(), std::min<std::size_t>(width, np - ip),
                  rmatrix.data() +
                      (kProjectionComponents > 1 ? iq * kComponents + angular
                                                 : angular * count + iq) *
                          np +
                      ip);
            }
          }
        }
        auto* target = output.data() + (q * shells[0].size() + p) *
                                           kComponents * columns[0] *
                                           columns[1];
        for (std::size_t angular = 0; angular < kComponents;
             angular += kProjectionComponents) {
          mdgint::BlasNativeGemm<double, mdgint::BlasOperation::kNone,
                                 mdgint::BlasOperation::kNone>(
              count * kProjectionComponents, columns[0], np, 1.,
              rmatrix.data() + angular * count * np, np,
              weights[0].data() + offsets[0][p] * columns[0], columns[0], 0.,
              intermediate.data(), columns[0]);
          mdgint::BlasNativeGemm<double, mdgint::BlasOperation::kTranspose,
                                 mdgint::BlasOperation::kNone>(
              kProjectionComponents * columns[0], columns[1], count, 1.,
              intermediate.data(), kProjectionComponents * columns[0],
              weights[1].data() + (offsets[1][q] + begin) * columns[1],
              columns[1], kOrder == 0 && begin != 0 ? 1. : 0.,
              kOrder == 0 ? target : projected.data(), columns[1]);
          if constexpr (kOrder != 0) {
            // Insert angular components into contraction-major AO order, right
            // first.
            for (std::size_t part = 0; part < kProjectionComponents; ++part) {
              for (std::size_t c = 0; c < columns[0] * columns[1]; ++c) {
                auto index = c, stride = component_stride,
                     component = angular + part;
                if constexpr (kOrder == 2 && !kSingleD) {
                  const auto tail = second_stride;
                  index =
                      (index / tail * 3 + component % 3) * tail + index % tail;
                  stride *= 3;
                  component /= 3;
                }
                target[(index / stride * (kSingleD ? 5 : 3) + component) *
                           stride +
                       index % stride] +=
                    projected[part * columns[0] * columns[1] + c];
              }
            }
          }
        }
      }
    }
  }
  return output;
}

std::vector<double> NativeBatch(const ShellBatchView& shells,
                                Representation representation) {
  if (representation == Representation::Spherical &&
      GeneralCoulombBatch(shells) && GeneralCoulombWorkspaceFits(shells)) {
#if MDGINT_SIMD_WIDTH == 8
    using T = NativeMD4HalfVector;
#else
    using T = NativeMD4Vector;
#endif
    const int order = shells[0][0].angular + shells[1][0].angular +
                      shells[2][0].angular + shells[3][0].angular;
    if (order > 2) {
      auto values = NativeHigherGeneralBatch(shells);
      if (std::all_of(values.begin(), values.end(),
                      [](double v) { return std::isfinite(v); })) {
        return values;
      }
      // Release a failed payload before retrying the original contraction path.
      std::vector<double>{}.swap(values);
    } else {
      if (std::any_of(shells.begin(), shells.end(),
                      [](const auto& axis) { return axis[0].angular == 2; })) {
        return NativeGeneralBatch<T, 2, false, true>(shells);
      }
      if (order == 2 && shells[0][0].angular + shells[1][0].angular == 1) {
        return NativeGeneralBatch<NativeMD4Vector, 2, true>(shells);
      }
      return order == 0   ? NativeGeneralBatch<T, 0>(shells)
             : order == 1 ? NativeGeneralBatch<T, 1>(shells)
                          : NativeGeneralBatch<T, 2>(shells);
    }
  }
  std::array<std::size_t, 4> contractions, n;
  bool single = true;
  for (int axis = 0; axis < 4; ++axis) {
    contractions[axis] = static_cast<std::size_t>(shells[axis][0].contractions);
    n[axis] = static_cast<std::size_t>(
        Components(shells[axis][0].angular, representation));
    single &= contractions[axis] == 1;
  }
  if (single) {
    return NativeSingleContractionBatch(shells, representation);
  }
  // Each contraction is a native shell; batch them together to fill SIMD lanes.
  std::array<std::vector<Shell>, 4> expanded;
  for (int side = 0; side < 2; ++side) {
    const int a = 2 * side, b = a + 1;
    for (int axis : {a, b}) {
      expanded[axis].reserve(shells[a].size() * contractions[a] *
                             contractions[b]);
    }
    for (std::size_t pair = 0; pair < shells[a].size(); ++pair) {
      for (std::size_t ca = 0; ca < contractions[a]; ++ca) {
        for (std::size_t cb = 0; cb < contractions[b]; ++cb) {
          for (int axis : {a, b}) {
            const auto& source = shells[axis][pair];
            const auto coefficients =
                std::span(source.coefficients)
                    .subspan((axis == a ? ca : cb) * source.exponents.size(),
                             source.exponents.size());
            // Other contraction columns are not used by this native shell.
            auto& shell = expanded[axis].emplace_back();
            shell.center = source.center;
            shell.angular = source.angular;
            shell.exponents = source.exponents;
            shell.coefficients.assign(coefficients.begin(), coefficients.end());
            // Remove exact zeros before primitive pairing and SIMD padding.
            std::size_t active = 0;
            for (std::size_t p = 0; p < source.exponents.size(); ++p) {
              if (coefficients[p] == 0) {
                continue;
              }
              shell.exponents[active] = source.exponents[p];
              shell.coefficients[active++] = coefficients[p];
            }
            if (!active) {
              shell.coefficients[0] = 0;
            }
            shell.exponents.resize(std::max(active, std::size_t{1}));
            shell.coefficients.resize(shell.exponents.size());
            shell.contractions = 1;
          }
        }
      }
    }
  }
  std::vector<std::size_t> order, position;
  if constexpr (MDGINT_SIMD_WIDTH > 1) {
    const auto primitives = [&](std::size_t i) {
      return expanded[0][i].exponents.size() * expanded[1][i].exponents.size();
    };
    bool uniform = true;
    for (std::size_t i = 1; i < expanded[0].size(); ++i) {
      uniform &= primitives(i) == primitives(0);
    }
    if (!uniform) {
      order.resize(expanded[0].size());
      position.resize(order.size());
      for (std::size_t i = 0; i < order.size(); ++i) {
        order[i] = i;
      }
      // Pack long pairs first so a partial SIMD tail contains short work.
      // Inverse positions restore contraction order; the scalar ket is
      // unsorted.
      std::sort(order.begin(), order.end(), [&](auto i, auto j) {
        const auto pi = primitives(i), pj = primitives(j);
        return pi == pj ? i < j : pi > pj;
      });
      for (std::size_t i = 0; i < order.size(); ++i) {
        position[order[i]] = i;
      }
    }
  }
  const auto values = NativeSingleContractionBatch(
      {ShellRange{expanded[0], order}, ShellRange{expanded[1], order},
       ShellRange{expanded[2], {}}, ShellRange{expanded[3], {}}},
      representation);
  std::vector<double> output(values.size());
  const auto nb = shells[0].size(), nk = shells[2].size();
  const auto block = n[0] * n[1] * n[2] * n[3];
  const auto ab = contractions[0] * contractions[1],
             cd = contractions[2] * contractions[3];
  const auto db = n[1] * contractions[1];
  const auto dc = n[2] * contractions[2];
  const auto dd = n[3] * contractions[3];
  const auto index = [&](std::size_t i) {
    return position.empty() ? i : position[i];
  };
  for (std::size_t kl = 0; kl < nk; ++kl) {
    for (std::size_t ij = 0; ij < nb; ++ij) {
      for (std::size_t ca = 0; ca < contractions[0]; ++ca) {
        for (std::size_t cb = 0; cb < contractions[1]; ++cb) {
          for (std::size_t cc = 0; cc < contractions[2]; ++cc) {
            for (std::size_t ce = 0; ce < contractions[3]; ++ce) {
              const auto source =
                  ((kl * cd + cc * contractions[3] + ce) * nb * ab +
                   index(ij * ab + ca * contractions[1] + cb)) *
                  block;
              const auto target = (kl * nb + ij) * block * ab * cd;
              for (std::size_t a = 0; a < n[0]; ++a) {
                for (std::size_t b = 0; b < n[1]; ++b) {
                  for (std::size_t c = 0; c < n[2]; ++c) {
                    std::copy_n(
                        values.data() + source +
                            ((a * n[1] + b) * n[2] + c) * n[3],
                        n[3],
                        output.data() + target +
                            (((ca * n[0] + a) * db + cb * n[1] + b) * dc +
                             cc * n[2] + c) *
                                dd +
                            ce * n[3]);
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  return output;
}

template <Representation rep>
static std::vector<double> ComputeTwo(Operator op, const Shell& a,
                                      const Shell& b, const Shell& c,
                                      const Shell& d, Accuracy accuracy) {
  Validate(op, 4, false);
  Validate(a);
  Validate(b);
  Validate(c);
  Validate(d);
  Validate(accuracy);
  if (accuracy.arithmetic == Arithmetic::Extended) {
    if (a.contractions != 1 || b.contractions != 1 || c.contractions != 1 ||
        d.contractions != 1) {
      const ShellBatchView shells{
          ShellRange{std::span(&a, 1), {}}, ShellRange{std::span(&b, 1), {}},
          ShellRange{std::span(&c, 1), {}}, ShellRange{std::span(&d, 1), {}}};
      (void)BatchSize(shells, rep, accuracy);
    }
    const auto result = TwoImpl<long double>(a, b, c, d, rep, accuracy);
    return {result.begin(), result.end()};
  }
  return TwoImpl<double>(a, b, c, d, rep, accuracy);
}
template <Representation rep>
static std::vector<double> ComputeBatch(Operator op,
                                        const ShellBatchView& shells,
                                        Accuracy accuracy) {
  Validate(op, 4, false);
  const auto total = BatchSize(shells, rep, accuracy);
  if (!total) {
    return {};
  }
  if (accuracy.arithmetic == Arithmetic::Extended) {
    return DirectBatch<long double>(shells, rep, accuracy, total);
  }
  return NativeBatch(shells, rep);
}
std::vector<double> ComputeCart(Operator op, const Shell& a, const Shell& b,
                                const Shell& c, const Shell& d,
                                Accuracy accuracy) {
  return ComputeTwo<Representation::Cartesian>(op, a, b, c, d, accuracy);
}
std::vector<double> ComputeSph(Operator op, const Shell& a, const Shell& b,
                               const Shell& c, const Shell& d,
                               Accuracy accuracy) {
  return ComputeTwo<Representation::Spherical>(op, a, b, c, d, accuracy);
}
std::vector<double> ComputeCartBatch(Operator op, const ShellBatchView& shells,
                                     Accuracy accuracy) {
  return ComputeBatch<Representation::Cartesian>(op, shells, accuracy);
}
std::vector<double> ComputeSphBatch(Operator op, const ShellBatchView& shells,
                                    Accuracy accuracy) {
  return ComputeBatch<Representation::Spherical>(op, shells, accuracy);
}

#ifdef MDGINT_SIMD_ENTRY
extern "C" const IntegralKernelTable* MDGINT_SIMD_ENTRY() {
  static constexpr IntegralKernelTable kKernels{
      {ComputeCart, ComputeCart, ComputeCartBatch},
      {ComputeSph, ComputeSph, ComputeSphBatch},
      {ComputeSpinor, ComputeSpinor, ComputeSpinorBatch},
      PauliWorkspaceBytes,
      PreparePauli,
      PauliBatchWorkspaceBytes,
      QueryPauliBatch,
      ComputePauliBatchInto};
  return &kKernels;
}
#endif

}  // namespace mdgint
