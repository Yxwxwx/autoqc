#ifndef AUTOQC_SCF_QED_INTEGRALS_HPP
#define AUTOQC_SCF_QED_INTEGRALS_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <new>
#include <numbers>
#include <span>
#include <utility>
#include <vector>

#include "mol/basis.hpp"
#include "mol/gto_backend.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "scf/jk.hpp"
#include "scf/qed.hpp"
#include "utils/allocator.hpp"
#include "utils/ndarray.hpp"

namespace autoqc {

// A fixed nuclear-centered spatial quadrature, not an automatic accuracy
// guarantee. The caller must check radius and radial/angular refinement.
// Owns O(radial_nodes + polar_nodes^2) samples; finite nuclear fields are
// evaluated once during preparation and reused by every shell pair.
class QEDIntegralGrid {
 public:
  using Complex = std::complex<double>;
  QEDIntegralGrid(NuclearCenter nucleus, double light_speed, double radius,
                  std::size_t radial_nodes, std::size_t polar_nodes,
                  Allocator allocator, std::size_t byte_limit = kMaxAllocation)
      : center_(nucleus.position),
        radius_(radius),
        small_scale_(.5 / light_speed) {
    const QEDRadialPotential potential(nucleus.charge, light_speed);
    ArrayRequire(std::isfinite(radius) && radius > 0 && radial_nodes > 0 &&
                     polar_nodes > 0 &&
                     nucleus.model <= NuclearModel::kGaussian,
                 ArrayErrorCode::kNumeric);
    for (auto value : center_) {
      ArrayRequire(
          std::isfinite(value) && std::isfinite(std::abs(value) + radius),
          ArrayErrorCode::kNumeric);
    }
    ArrayRequire(nucleus.model == NuclearModel::kPoint
                     ? nucleus.zeta == 0
                     : std::isfinite(nucleus.zeta) && nucleus.zeta > 0,
                 ArrayErrorCode::kNumeric);
    const auto azimuths = ArrayMultiply(2, polar_nodes);
    const auto directions = ArrayMultiply(polar_nodes, azimuths);
    ArrayRequire(MemoryBytes(radial_nodes, polar_nodes) <= byte_limit,
                 ArrayErrorCode::kWorkspace);
    radial_ = Allocate<Radial>(allocator, radial_nodes);
    angular_ = Allocate<Angular>(allocator, directions);
    const auto end = std::sqrt(radius);
    for (std::size_t i = 0; i < radial_nodes; ++i) {
      const auto rule = Legendre(radial_nodes, i);
      const auto v = end * (rule[0] + 1) / 2;
      const double r = v * v, weight = end * rule[1] * v * r * r;
      ArrayRequire(
          std::isfinite(r) && r > 0 && std::isfinite(weight) && weight > 0,
          ArrayErrorCode::kNumeric);
      radial_.Span()[i] = {r, weight,
                           nucleus.model == NuclearModel::kPoint
                               ? potential.Point(r)
                               : potential.Gaussian(r, nucleus.zeta)};
    }
    for (std::size_t i = 0; i < polar_nodes; ++i) {
      const auto rule = Legendre(polar_nodes, i);
      const auto sine = std::sqrt(1 - rule[0] * rule[0]);
      for (std::size_t j = 0; j < azimuths; ++j) {
        const auto phi = 2 * std::numbers::pi * static_cast<double>(j) /
                         static_cast<double>(azimuths);
        angular_.Span()[i * azimuths + j] = {
            {sine * std::cos(phi), sine * std::sin(phi), rule[0]},
            rule[1] * 2 * std::numbers::pi / static_cast<double>(azimuths)};
      }
    }
  }
  static std::size_t MemoryBytes(std::size_t radial_nodes,
                                 std::size_t polar_nodes) {
    return ArraySizeAdd(
        sizeof(QEDIntegralGrid),
        ArraySizeAdd(ArrayMultiply(radial_nodes, sizeof(Radial)),
                     ArrayMultiply(ArrayMultiply(ArrayMultiply(2, polar_nodes),
                                                 polar_nodes),
                                   sizeof(Angular))));
  }
  static std::size_t WorkspaceElements(const GtoSpinorShellValues& bra,
                                       const GtoSpinorShellValues& ket) {
    return ArrayMultiply(8, ArraySizeAdd(bra.Size(), ket.Size()));
  }
  // Overwrites [Uehling/high-SE/low-SE/magnetic, L/S bra, L/S ket], with
  // physical sigma.p/(2c) small components. Centers are absolute bohr.
  // No numerical allocation. Concurrent calls need independent output/scratch.
  // Preflight failures preserve output; numerical failure invalidates it.
  void ShellPairInto(const GtoSpinorShellValues& bra,
                     std::array<double, 3> bra_center,
                     const GtoSpinorShellValues& ket,
                     std::array<double, 3> ket_center,
                     NDArray<Complex, 3> output,
                     std::span<Complex> workspace) const {
    ArrayRequire(radial_.Size() > 0 && angular_.Size() > 0,
                 ArrayErrorCode::kLayout);
    const auto nb = bra.Size(), nk = ket.Size();
    ArrayRequire(
        !output.IsDistributed() && !output.IsConjugated() &&
            std::ranges::equal(output.shape(),
                               std::array{std::size_t{4}, ArrayMultiply(2, nb),
                                          ArrayMultiply(2, nk)}),
        ArrayErrorCode::kShape);
    ArrayCheckOutput(output);
    ArrayRequire(workspace.size() >= WorkspaceElements(bra, ket),
                 ArrayErrorCode::kWorkspace);
    ArrayCheckScratch(workspace, output);
    ArrayCheckScratch(radial_.Span(), output);
    ArrayCheckScratch(angular_.Span(), output);
    ArrayCheckScratch(std::span(this, 1), output);
    for (const auto& position : {bra_center, ket_center}) {
      for (std::size_t axis = 0; axis < 3; ++axis) {
        ArrayRequire(
            std::isfinite(position[axis]) &&
                std::isfinite(std::abs(center_[axis] - position[axis]) +
                              radius_),
            ArrayErrorCode::kNumeric);
      }
    }
    const NDArray<Complex, 3> left(workspace.first(8 * nb), {4, 2, nb}),
        right(workspace.subspan(8 * nb, 8 * nk), {4, 2, nk});
    for (const auto& values : {left, right}) {
      ArrayCheckScratch(radial_.Span(), values);
      ArrayCheckScratch(angular_.Span(), values);
      ArrayCheckScratch(std::span(this, 1), values);
    }
    FillInto(output, Complex{});
    for (const auto& radial : radial_.Span()) {
      const auto& f = radial.field;
      const std::array scalar{f.uehling, f.high_frequency, f.low_frequency};
      for (const auto& angular : angular_.Span()) {
        std::array<double, 3> b{}, k{};
        for (std::size_t axis = 0; axis < 3; ++axis) {
          const auto relative = radial.radius * angular.direction[axis];
          b[axis] = (center_[axis] - bra_center[axis]) + relative;
          k[axis] = (center_[axis] - ket_center[axis]) + relative;
        }
        bra.Into(b, left);
        ket.Into(k, right);
        PrepareSmall(left);
        PrepareSmall(right);
        const auto weight = radial.weight * angular.weight;
        const auto bx = f.magnetic * angular.direction[0],
                   by = f.magnetic * angular.direction[1],
                   bz = f.magnetic * angular.direction[2];
        for (std::size_t p = 0; p < nb; ++p) {
          for (std::size_t q = 0; q < nk; ++q) {
            for (std::size_t block = 0; block < 2; ++block) {
              const auto dot =
                  weight *
                  (std::conj(left.At({block, 0, p})) * right.At({block, 0, q}) +
                   std::conj(left.At({block, 1, p})) * right.At({block, 1, q}));
              for (std::size_t term = 0; term < 3; ++term) {
                output.At({term, block * nb + p, block * nk + q}) +=
                    scalar[term] * dot;
              }
              const auto other = 1 - block;
              const auto pauli =
                  std::conj(left.At({block, 0, p})) *
                      (bz * right.At({other, 0, q}) +
                       Complex(bx, -by) * right.At({other, 1, q})) +
                  std::conj(left.At({block, 1, p})) *
                      (Complex(bx, by) * right.At({other, 0, q}) -
                       bz * right.At({other, 1, q}));
              output.At({3, block * nb + p, other * nk + q}) +=
                  Complex(0, block == 0 ? -weight : weight) * pauli;
            }
          }
        }
      }
    }
    for (std::size_t term = 0; term < 4; ++term) {
      for (std::size_t p = 0; p < 2 * nb; ++p) {
        for (std::size_t q = 0; q < 2 * nk; ++q) {
          const auto value = output.At({term, p, q});
          ArrayRequire(
              std::isfinite(value.real()) && std::isfinite(value.imag()),
              ArrayErrorCode::kNumeric);
        }
      }
    }
  }

 private:
  struct Radial {
    double radius, weight;
    QEDRadialValues field;
  };
  struct Angular {
    std::array<double, 3> direction;
    double weight;
  };
  template <class T>
  static Buffer<T> Allocate(Allocator allocator, std::size_t size) {
    auto result = Buffer<T>::Create(allocator, size);
    if (!result) {
      throw std::bad_alloc();
    }
    return std::move(result).Value();
  }
  static std::array<double, 2> Legendre(std::size_t nodes, std::size_t index) {
    auto x = std::cos(std::numbers::pi_v<long double> * (index + .75L) /
                      (nodes + .5L));
    for (int iteration = 0; iteration < 32; ++iteration) {
      long double p = 1, old = 0;
      for (std::size_t j = 1; j <= nodes; ++j) {
        const auto previous = old;
        old = p;
        p = ((2.L * j - 1) * x * old - (j - 1) * previous) / j;
      }
      const auto derivative = nodes * (x * p - old) / (x * x - 1);
      const auto change = p / derivative;
      if (std::abs(change) < 4 * std::numeric_limits<long double>::epsilon()) {
        return {
            static_cast<double>(x),
            static_cast<double>(2 / ((1 - x * x) * derivative * derivative))};
      }
      x -= change;
    }
    throw ArrayError(ArrayErrorCode::kNumeric);
  }
  void PrepareSmall(NDArray<Complex, 3> values) const {
    for (std::size_t j = 0; j < values.shape()[2]; ++j) {
      const auto a = Complex(0, -small_scale_) *
                     (values.At({3, 0, j}) + values.At({1, 1, j}) -
                      Complex(0, 1) * values.At({2, 1, j}));
      const auto b =
          Complex(0, -small_scale_) *
          (values.At({1, 0, j}) + Complex(0, 1) * values.At({2, 0, j}) -
           values.At({3, 1, j}));
      values.At({1, 0, j}) = a;
      values.At({1, 1, j}) = b;
    }
  }
  std::array<double, 3> center_;
  double radius_, small_scale_;
  Buffer<Radial> radial_;
  Buffer<Angular> angular_;
};
// Numerical controls only; Hamiltonian selection remains a separate contract.
struct QEDQuadrature {
  double radius;
  std::size_t radial_nodes, polar_nodes;
};

// Fixed-grid molecular preparation, not a convergence certificate. Four full
// physical RKB matrices in radial-field order, summed over charged nuclei.
// Ghost basis functions remain; ghost nuclei contribute no potential. Caller
// outputs publish together only after successful preparation. byte_limit
// includes their logical payload, owned metadata and numerical scratch.
inline AOFrame QEDOneBodyInto(
    MoleView molecule, double light_speed, QEDQuadrature quadrature,
    const std::array<NDArray<std::complex<double>, 2>, 4>& outputs,
    Allocator allocator, std::size_t byte_limit = kMaxAllocation) {
  using C = std::complex<double>;
  ArrayRequire(std::isfinite(light_speed) && light_speed > 0 &&
                   std::isfinite(quadrature.radius) && quadrature.radius > 0 &&
                   quadrature.radial_nodes > 0 && quadrature.polar_nodes > 0,
               ArrayErrorCode::kNumeric);
  const auto grid_bytes = QEDIntegralGrid::MemoryBytes(quadrature.radial_nodes,
                                                       quadrature.polar_nodes);
  const auto frame = MakeAOFrame(molecule, AoRepresentation::kSpinor,
                                 AOFrameLayout::kRkb, .5 / light_speed);
  const auto m = frame.dimension, n = m / 2, square = ArrayMultiply(m, m);
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    const auto output = outputs[i];
    ArrayRequire(!output.IsDistributed() && !output.IsConjugated() &&
                     std::ranges::equal(output.shape(), std::array{m, m}),
                 ArrayErrorCode::kShape);
    ArrayCheckOutput(output);
    CheckJKMoleculeOutput(molecule, output);
    for (std::size_t j = 0; j < i; ++j) {
      ArrayCheckOutput(output, outputs[j]);
    }
  }
  const auto limit = std::min(byte_limit, MoleMemoryBytes(molecule.max_memory));
  const auto fixed = ArraySizeAdd(
      ArrayMultiply(ArrayMultiply(4, square), sizeof(C)),
      sizeof(Mole) + sizeof(BudgetAllocator<true>) + sizeof(PmrResource) +
          sizeof(std::pmr::vector<GtoSpinorShellValues>) +
          sizeof(QEDIntegralGrid) + 3 * sizeof(Buffer<C>) +
          2 * sizeof(Buffer<double>));
  ArrayRequire(fixed <= limit, ArrayErrorCode::kWorkspace);
  BudgetAllocator budget(allocator, limit - fixed);
  const auto resource = budget.GetAllocator();
  const auto available = [&] {
    return limit - fixed - budget.Stats().live_bytes;
  };
  const Mole checked(molecule.assignments, molecule.bases, molecule.centers,
                     molecule.charge, LengthUnit::kBohr, resource,
                     molecule.max_memory);
  checked.RequireLayout(molecule.layout);
  const auto view = checked.View();
  ArrayRequire(view.layout_hash == molecule.layout_hash &&
                   view.state_hash == molecule.state_hash &&
                   view.electrons == molecule.electrons,
               ArrayErrorCode::kLayout);
  // Check every source before expensive quadrature, including light nuclei.
  for (const auto& nucleus : view.centers) {
    if (nucleus.charge != 0) {
      (void)QEDRadialPotential(nucleus.charge, light_speed);
    }
  }
  PmrResource metadata(resource);
  std::pmr::vector<GtoSpinorShellValues> shells(&metadata);
  shells.reserve(view.layout.shells.size());
  const auto offsets =
      view.layout.ao_loc[static_cast<std::size_t>(AoRepresentation::kSpinor)];
  std::size_t largest = 0;
  for (const auto& shell : view.layout.shells) {
    shells.emplace_back(
        view.bases[shell.basis_slot], shell.radial_shell, resource,
        ArraySizeAdd(available(), sizeof(GtoSpinorShellValues)));
    largest = std::max(largest, shells.back().Size());
  }
  auto prepared = GtoAllocate<C>(resource, ArrayMultiply(4, square));
  auto pair_data = GtoAllocate<C>(
      resource, ArrayMultiply(16, ArrayMultiply(largest, largest)));
  auto scratch = GtoAllocate<C>(resource, ArrayMultiply(16, largest));
  std::ranges::fill(prepared.Span(), C{});
  for (const auto& nucleus : view.centers) {
    if (nucleus.charge == 0) {
      continue;
    }
    ArrayRequire(
        grid_bytes <= ArraySizeAdd(available(), sizeof(QEDIntegralGrid)),
        ArrayErrorCode::kWorkspace);
    const QEDIntegralGrid grid(
        nucleus, light_speed, quadrature.radius, quadrature.radial_nodes,
        quadrature.polar_nodes, resource,
        ArraySizeAdd(available(), sizeof(QEDIntegralGrid)));
    for (std::size_t a = 0; a < shells.size(); ++a) {
      const auto na = shells[a].Size();
      const auto ca = view.layout.shells[a].center;
      for (std::size_t b = 0; b <= a; ++b) {
        const auto nb = shells[b].Size();
        const auto cb = view.layout.shells[b].center;
        const NDArray<C, 3> pair(pair_data.Span().first(16 * na * nb),
                                 {4, 2 * na, 2 * nb});
        grid.ShellPairInto(shells[a], view.centers[ca].position, shells[b],
                           view.centers[cb].position, pair, scratch.Span());
        for (std::size_t t = 0; t < 4; ++t) {
          for (std::size_t p = 0; p < 2 * na; ++p) {
            for (std::size_t q = 0; q < 2 * nb; ++q) {
              const auto row = offsets[a] + p % na + n * (p / na);
              const auto col = offsets[b] + q % nb + n * (q / nb);
              const auto value = pair.At({t, p, q});
              prepared.Span()[t * square + row * m + col] += value;
              if (a != b) {
                prepared.Span()[t * square + col * m + row] += std::conj(value);
              }
            }
          }
        }
      }
    }
  }
  for (auto value : prepared.Span()) {
    ArrayRequire(std::isfinite(value.real()) && std::isfinite(value.imag()),
                 ArrayErrorCode::kNumeric);
  }
  for (std::size_t t = 0; t < 4; ++t) {
    CopyInto(NDArray<const C, 2>(prepared.Span().subspan(t * square, square),
                                 {m, m}),
             outputs[t]);
  }
  return frame;
}
}  // namespace autoqc
#endif
