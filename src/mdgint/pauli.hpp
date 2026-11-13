#ifndef MDGINT_PAULI_HPP
#define MDGINT_PAULI_HPP

#include "runtime.hpp"
#include "spinor.hpp"

namespace mdgint {
#if MDGINT_SIMD_WIDTH > 1
template <int kWidth>
struct PauliVectorBatch {
  static_assert(kWidth == 4 || kWidth == 8);
  using Arch = std::conditional_t<kWidth == 8, xsimd::avx512f, xsimd::avx2>;
  using Vector = SimdBatch<double, Arch>;
  static_assert(Vector::size == kWidth && std::is_trivially_copyable_v<Vector>);
  static_assert(sizeof(Vector) == kWidth * sizeof(double));
  std::span<const PreparedPauli> tasks;
  enum class Slot : std::uint8_t {
    kLeft,
    kRight,
    kPackLeft,
    kPackRight,
    kRadial,
    kTensor,
    kKernel,
    kMiddle,
    kPrimitive,
    kSum,
    kSeeds,
    kBoys,
    kGeometry,
    kIndices,
    kScatter,
    kCount
  };
  struct Layout {
    std::size_t bytes = 0, scalar = 0, map_offset = 0, map_count = 0,
                output = 0;
    std::array<std::array<std::size_t, 2>,
               static_cast<std::size_t>(Slot::kCount)>
        slots{};
    int ab = 0, cd = 0, lo = 0, ro = 0, order = 0, components = 0,
        left_rows = 0, right_rows = 0;
    bool magnetic = false, breit = false, active = false;
    PairMode left_mode{}, right_mode{};
    void Reserve(Slot slot, std::size_t count) {
      bytes = PauliSum(bytes, 63) & ~std::size_t{63};
      slots[static_cast<std::size_t>(slot)] = {bytes, count};
      bytes = PauliSum(bytes, PauliProduct(count, sizeof(Vector)));
    }
    std::span<Vector> Get(Slot slot, std::span<std::byte> work) const {
      const auto [offset, count] = slots[static_cast<std::size_t>(slot)];
      return {reinterpret_cast<Vector*>(work.data() + offset), count};
    }
  };
  bool Eligible() const noexcept {
    if (tasks.empty())
      return false;
    const auto& first = tasks[0];
    for (const auto& p : tasks)
      if (!p.execute_ || p.op_ != first.op_ || p.angular_ != first.angular_ ||
          p.accuracy_.arithmetic != Arithmetic::FP64 || p.ctrs_ != 1 ||
          !std::all_of(p.primitives_.begin(), p.primitives_.end(),
                       [](auto n) { return n == 1; }))
        return false;
    // Extreme scaling retains the existing scalar arithmetic, including zeros
    // produced by coefficient underflow. No inactive lane relies on 0*NaN.
    for (const auto& p : tasks)
      for (const auto* shell : p.shells_) {
        if (!shell || shell->exponents.size() != 1 ||
            shell->coefficients.size() != 1)
          return false;
        const double exponent = shell->exponents[0];
        const double coefficient = std::abs(shell->coefficients[0]);
        if (exponent < 0x1p-32 || exponent > 0x1p32 ||
            (coefficient != 0 &&
             (coefficient < 0x1p-200 || coefficient > 0x1p200)) ||
            std::any_of(shell->center.begin(), shell->center.end(),
                        [](double x) { return std::abs(x) > 0x1p32; }))
          return false;
      }
    return true;
  }
  Layout Query() const {
    Layout l;
    if (tasks.empty())
      return l;
    const auto& first = tasks[0];
    l.magnetic = first.op_ != Operator::CoulombSSLL &&
                 first.op_ != Operator::CoulombSSSS;
    if (l.magnetic) {
      const int mode = MagneticPermutation(first.op_);
      l.breit = MagneticBreit(first.op_);
      l.left_mode = mode >= 2 ? PairMode::kCurrentBra : PairMode::kCurrentKet;
      l.right_mode = mode % 2 ? PairMode::kCurrentBra : PairMode::kCurrentKet;
    } else {
      l.left_mode = PairMode::kDoubleDerivative;
      l.right_mode = first.op_ == Operator::CoulombSSSS
                         ? PairMode::kDoubleDerivative
                         : PairMode::kScalar;
    }
    for (const auto& p : tasks) {
      if (p.op_ != first.op_ || p.angular_ != first.angular_ ||
          p.accuracy_.arithmetic != Arithmetic::FP64 || p.ctrs_ != 1 ||
          !std::all_of(p.primitives_.begin(), p.primitives_.end(),
                       [](auto n) { return n == 1; }))
        throw std::invalid_argument("fused batch unsupported plan");
      l.output = PauliSum(l.output, p.OutputSize());
      l.scalar = std::max(l.scalar, p.WorkspaceBytes());
      l.active |= !p.empty_;
    }
    (void)PauliProduct(l.output, sizeof(double));
    if (!l.active)
      return l;
    l.components = static_cast<int>(first.Components());
    l.ab = first.pure_[0] * first.pure_[1];
    l.cd = first.pure_[2] * first.pure_[3];
    l.left_rows = first.left_rows_;
    l.right_rows = first.right_rows_;
    l.lo = first.angular_[0] + first.angular_[1] + (l.magnetic ? 1 : 2);
    l.ro = first.angular_[2] + first.angular_[3] +
           (l.magnetic               ? 1
            : first.channels_b_ == 4 ? 2
                                     : 0);
    l.order = l.lo + l.ro;
    l.bytes = l.scalar;
    l.map_offset = l.bytes;
    l.map_count = PauliProduct(first.hab_, first.hcd_);
    l.bytes =
        PauliSum(l.bytes, PauliProduct(l.map_count, sizeof(std::uint16_t)));
    l.Reserve(Slot::kLeft, PauliProduct(l.left_rows, first.hab_));
    l.Reserve(Slot::kRight, PauliProduct(l.right_rows, first.hcd_));
    l.Reserve(Slot::kPackLeft, PauliProduct(l.left_rows, first.hab_));
    l.Reserve(Slot::kPackRight, PauliProduct(l.right_rows, first.hcd_));
    l.Reserve(Slot::kRadial, (l.breit ? 3 : 1) * HermiteCount(first.maximum_));
    l.Reserve(Slot::kTensor, l.breit ? 6 * HermiteCount(l.order) : 0);
    l.Reserve(Slot::kKernel, l.map_count);
    l.Reserve(Slot::kMiddle, PauliProduct(l.left_rows, first.hcd_));
    l.Reserve(Slot::kPrimitive, PauliProduct(l.left_rows, l.right_rows));
    l.Reserve(Slot::kSum, PauliProduct(l.components, PauliProduct(l.ab, l.cd)));
    l.Reserve(Slot::kSeeds, 29);
    l.Reserve(Slot::kBoys, 29);
    l.Reserve(Slot::kGeometry, 6);
    l.Reserve(
        Slot::kIndices,
        (kWidth * sizeof(std::size_t) + sizeof(Vector) - 1) / sizeof(Vector));
    l.Reserve(Slot::kScatter, 1);
    l.bytes = PauliSum(l.bytes, 63) & ~std::size_t{63};
    return l;
  }
  std::size_t WorkspaceBytes() const {
    return Query().bytes;
  }
  std::size_t OutputSize() const {
    return Query().output;
  }
  void ComputeInto(std::span<double> out, std::span<std::byte> work,
                   WriteMode mode = WriteMode::Assign) const {
    const auto l = Query();
    if (!l.active) {
      if (mode == WriteMode::Assign)
        std::fill(out.begin(), out.end(), 0.);
      return;
    }
    auto left = l.Get(Slot::kLeft, work), right = l.Get(Slot::kRight, work);
    auto r_values = l.Get(Slot::kRadial, work),
         tensors = l.Get(Slot::kTensor, work);
    auto kernel = l.Get(Slot::kKernel, work),
         middle = l.Get(Slot::kMiddle, work);
    auto primitive = l.Get(Slot::kPrimitive, work),
         sum = l.Get(Slot::kSum, work);
    auto mapping =
        std::span(reinterpret_cast<std::uint16_t*>(work.data() + l.map_offset),
                  l.map_count);
    const auto& first = tasks[0];
    const auto lh = PowersFor(l.lo, false), rh = PowersFor(l.ro, false);
    for (int i = 0; i < first.hab_; ++i)
      for (int j = 0; j < first.hcd_; ++j)
        mapping[static_cast<std::size_t>(i) * first.hcd_ + j] =
            RMapEntry(l.order, lh[i], rh[j]);
    const auto staging = [&](Slot slot) {
      const auto [offset, count] = l.slots[static_cast<std::size_t>(slot)];
      return std::span(reinterpret_cast<double*>(work.data() + offset),
                       count * kWidth);
    };
    const auto pack_left = staging(Slot::kPackLeft);
    const auto pack_right = staging(Slot::kPackRight);
    const auto transpose = [](std::span<Vector> target,
                              std::span<const double> source) {
      for (std::size_t i = 0; i < target.size(); ++i)
        target[i] = SimdGenerate<Vector>(
            [&](auto lane) { return source[lane * target.size() + i]; });
    };
    const auto pair = [&](const PreparedPauli& p, PairMode pair_mode, int side,
                          std::span<Vector> target, std::size_t lane) {
      using B = PreparedPauli::Buffer;
      const auto& a = *p.shells_[side];
      const auto& b = *p.shells_[side + 1];
      const int extra_a = pair_mode == PairMode::kDoubleDerivative ||
                          pair_mode == PairMode::kCurrentBra;
      const int extra_b = pair_mode == PairMode::kDoubleDerivative ||
                          pair_mode == PairMode::kCurrentKet;
      const Pair<double> q(
          a, 0, b, 0, extra_a, extra_b,
          p.Get<double>(side == 0 ? B::kLeftAxes : B::kRightAxes, work));
      auto output = p.Get<double>(side == 0 ? B::kLeft : B::kRight, work);
      const auto invoke = [&]<PairMode m>() {
        PauliPairInto<m>(q, a, 0, b, 0, side == 0 ? p.hab_ : p.hcd_, output,
                         p.Get<double>(B::kDerivativeAxes, work),
                         p.Get<double>(B::kCartesian, work),
                         p.Get<double>(B::kProjection, work));
      };
      switch (pair_mode) {
        case PairMode::kScalar:
          invoke.template operator()<PairMode::kScalar>();
          break;
        case PairMode::kDoubleDerivative:
          invoke.template operator()<PairMode::kDoubleDerivative>();
          break;
        case PairMode::kCurrentBra:
          invoke.template operator()<PairMode::kCurrentBra>();
          break;
        case PairMode::kCurrentKet:
          invoke.template operator()<PairMode::kCurrentKet>();
          break;
      }
      const auto packed = side == 0 ? pack_left : pack_right;
      std::copy(output.begin(), output.end(),
                packed.begin() + lane * target.size());
      const auto shift = PairShift(q, a, b, 0);
      return std::array{q.exponent, q.amplitude, shift[0], shift[1], shift[2]};
    };
    const auto spatial = static_cast<std::size_t>(l.ab) * l.cd;
    const auto block_size = static_cast<std::size_t>(l.components) * spatial;
    const int maximum = first.maximum_, count = HermiteCount(maximum),
              tensor_size = HermiteCount(l.order);
    std::size_t cursor = 0;
    while (cursor < tasks.size()) {
      auto indices = std::span(
          reinterpret_cast<std::size_t*>(l.Get(Slot::kIndices, work).data()),
          kWidth);
      std::size_t active = 0;
      while (cursor < tasks.size() && active < kWidth) {
        const auto index = cursor++;
        if (tasks[index].empty_) {
          if (mode == WriteMode::Assign)
            std::fill_n(out.data() + index * block_size, block_size, 0.);
        } else {
          indices[active++] = index;
        }
      }
      if (!active)
        break;
      std::fill(sum.begin(), sum.end(), Vector(0.));
      const auto geometry = std::span(
          reinterpret_cast<double*>(l.Get(Slot::kGeometry, work).data()),
          6 * kWidth);
      const auto rho_lane = geometry.first(kWidth);
      const auto pref_lane = geometry.subspan(kWidth, kWidth);
      const auto weight_lane = geometry.subspan(2 * kWidth, kWidth);
      std::array<std::span<double>, 3> delta_lane;
      for (int u = 0; u < 3; ++u)
        delta_lane[u] = geometry.subspan((u + 3) * kWidth, kWidth);
      for (int lane = 0; lane < kWidth; ++lane) {
        const bool useful = static_cast<std::size_t>(lane) < active;
        const auto& p = tasks[indices[useful ? lane : active - 1]];
        const auto bra = pair(p, l.left_mode, 0, left, lane),
                   ket = pair(p, l.right_mode, 2, right, lane);
        rho_lane[lane] = bra[0] * ket[0] / (bra[0] + ket[0]);
        pref_lane[lane] = 2 * std::pow(std::numbers::pi, 2.5) * bra[1] *
                          ket[1] /
                          (bra[0] * ket[0] * std::sqrt(bra[0] + ket[0]));
        for (int u = 0; u < 3; ++u)
          delta_lane[u][lane] =
              (p.shells_[0]->center[u] - p.shells_[2]->center[u]) +
              (bra[u + 2] - ket[u + 2]);
        weight_lane[lane] = useful ? (p.shells_[0]->coefficients[0] *
                                      p.shells_[1]->coefficients[0]) *
                                         (p.shells_[2]->coefficients[0] *
                                          p.shells_[3]->coefficients[0])
                                   : 0.;
      }
      transpose(left, pack_left);
      transpose(right, pack_right);
      const auto rho =
          SimdGenerate<Vector>([&](auto i) { return rho_lane[i]; });
      const auto prefactor =
          SimdGenerate<Vector>([&](auto i) { return pref_lane[i]; });
      const auto weight =
          SimdGenerate<Vector>([&](auto i) { return weight_lane[i]; });
      std::array<Vector, 3> delta;
      for (int u = 0; u < 3; ++u)
        delta[u] =
            SimdGenerate<Vector>([&](auto i) { return delta_lane[u][i]; });
      RTable<Vector, std::span<Vector>> table(maximum, l.breit ? 2 : 0,
                                              r_values);
      const Vector argument = rho * (delta[0] * delta[0] + delta[1] * delta[1] +
                                     delta[2] * delta[2]);
      const auto boys =
          std::span(reinterpret_cast<double*>(l.Get(Slot::kBoys, work).data()),
                    29 * kWidth);
      for (int lane = 0; lane < kWidth; ++lane) {
        const auto f = boys.subspan(lane * 29, maximum + 1);
        if (maximum <= 25)
          ChebyshevBoys<25>(argument.get(lane), f);
        else
          ChebyshevBoys<28>(argument.get(lane), f);
      }
      const auto radial = l.Get(Slot::kSeeds, work);
      Vector power(1.);
      for (int n = 0; n <= maximum; ++n) {
        radial[n] = SimdGenerate<Vector>(
                        [&](auto lane) { return boys[lane * 29 + n]; }) *
                    power;
        power *= Vector(-2.) * rho;
      }
      std::array<std::span<Vector>, 3> layers{r_values.first(count), {}, {}};
      if (l.breit) {
        layers[1] = r_values.subspan(count, count);
        layers[2] = r_values.subspan(2 * count, count);
      }
      FillRTable<Vector>(maximum, l.breit ? 2 : 0, delta, radial.data(),
                         layers);
      if (l.breit)
        for (int x = 0; x <= l.order; ++x)
          for (int y = 0; y <= l.order - x; ++y)
            for (int z = 0; z <= l.order - x - y; ++z) {
              const Powers powers{x, y, z};
              const auto index = RMapOffset(l.order, powers);
              [&]<std::size_t... t>(std::index_sequence<t...>) {
                ((tensors[t * tensor_size + index] =
                      Vector(-.5) *
                      ((kMagneticTensorAxes[t][0] == kMagneticTensorAxes[t][1]
                            ? table.Get(x, y, z)
                            : Vector(0.)) +
                       TensorR(
                           table, powers,
                           std::integral_constant<int,
                                                  kMagneticTensorAxes[t][0]>{},
                           std::integral_constant<int,
                                                  kMagneticTensorAxes[t][1]>{},
                           delta, rho))),
                 ...);
              }(std::make_index_sequence<6>{});
            }
      for (int t = 0; t < (l.breit ? 6 : 1); ++t) {
        const auto r = l.breit ? tensors.subspan(t * tensor_size, tensor_size)
                               : r_values.first(count);
        for (std::size_t i = 0; i < mapping.size(); ++i)
          kernel[i] = (mapping[i] & 0x8000 ? -prefactor : prefactor) *
                      r[mapping[i] & 0x7fff];
        BlasNativeGemm<Vector, BlasOperation::kNone, BlasOperation::kNone>(
            l.left_rows, first.hcd_, first.hab_, Vector(1.), left.data(),
            first.hab_, kernel.data(), first.hcd_, Vector(0.), middle.data(),
            first.hcd_);
        BlasNativeGemm<Vector, BlasOperation::kNone, BlasOperation::kTranspose>(
            l.left_rows, l.right_rows, first.hcd_, Vector(1.), middle.data(),
            first.hcd_, right.data(), first.hcd_, Vector(0.), primitive.data(),
            l.right_rows);
        if (l.magnetic) {
          const auto& map = kMagneticMaps[MagneticPermutation(first.op_)]
                                         [l.breit ? t + 1 : 0];
          for (std::size_t m = 0; m < map.size; ++m) {
            const auto term = map.terms[m];
            const auto factor = weight * Vector(term.factor);
            for (int i = 0; i < l.ab; ++i)
              for (int j = 0; j < l.cd; ++j)
                sum[term.component * spatial +
                    static_cast<std::size_t>(i) * l.cd + j] +=
                    factor * primitive[(term.a * l.ab + i) * l.right_rows +
                                       term.b * l.cd + j];
          }
        } else {
          for (int u = 0; u < 4; ++u)
            for (int v = 0; v < first.channels_b_; ++v) {
              const auto component =
                  (u + 3) % 4 +
                  (first.channels_b_ == 4 ? 4 * ((v + 3) % 4) : 0);
              for (int i = 0; i < l.ab; ++i)
                for (int j = 0; j < l.cd; ++j)
                  sum[component * spatial + static_cast<std::size_t>(i) * l.cd +
                      j] +=
                      weight *
                      primitive[(u * l.ab + i) * l.right_rows + v * l.cd + j];
            }
        }
      }
      for (std::size_t i = 0; i < sum.size(); ++i) {
        const auto values = std::span(
            reinterpret_cast<double*>(l.Get(Slot::kScatter, work).data()),
            kWidth);
        sum[i].store_unaligned(values.data());
        for (std::size_t lane = 0; lane < active; ++lane) {
          const auto index = indices[lane] * block_size + i;
          if (mode == WriteMode::Assign)
            out[index] = values[lane];
          else
            out[index] += values[lane];
        }
      }
    }
  }
};

#endif
}  // namespace mdgint
#endif
