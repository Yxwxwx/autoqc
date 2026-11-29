#ifndef AUTOQC_MCSCF_WMK_HPP
#define AUTOQC_MCSCF_WMK_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <type_traits>

#include "ci/integrals.hpp"
#include "utils/ndarray.hpp"
#include "utils/newton.hpp"
#include "utils/parallel.hpp"

namespace autoqc {

// Borrowed integrals in the macro orbital frame. The one-body matrix is
// complete. Every two-body rectangle has exactly two arbitrary legs.
template <LapackScalar T>
struct MCSCFWMKIntegrals {
  NDArray<const T, 2> one;
  NDArray<const T, 4> same, cross, opposite;
  std::span<const std::size_t> occupied_index;
  std::size_t occupied = 0;
  std::span<const std::size_t> electronic_index{};
  bool real_coulomb_pair_symmetry = false;

  T OneBody(std::size_t p, std::size_t q) const {
    return one.At({Electronic(p), Electronic(q)});
  }

  bool IsElectronic(std::size_t p) const {
    return electronic_index.empty() || electronic_index[p] < one.shape()[0];
  }

  std::size_t Bytes() const {
    auto bytes = ArraySizeAdd(occupied_index.size_bytes(),
                              electronic_index.size_bytes());
    for (auto size :
         {one.Bytes(), same.Bytes(), cross.Bytes(), opposite.Bytes()}) {
      bytes = ArraySizeAdd(bytes, size);
    }
    return bytes;
  }

  T ERI(const std::array<std::size_t, 4>& indices) const {
    ArrayRequire(
        std::ranges::all_of(indices,
                            [&](auto p) { return p < occupied_index.size(); }),
        ArrayErrorCode::kBounds);
    const auto [p, q, r, s] = indices;
    const auto [i, j, k, l] = std::array{occupied_index[p], occupied_index[q],
                                         occupied_index[r], occupied_index[s]};
    const auto [a, b, c, d] =
        std::array{Electronic(p), Electronic(q), Electronic(r), Electronic(s)};
    if (k < occupied && l < occupied) {
      return same.At({a, b, k, l});
    }
    if (i < occupied && j < occupied) {
      return same.At({c, d, i, j});
    }
    if (j < occupied && l < occupied) {
      return cross.At({a, j, c, l});
    }
    if (i < occupied && k < occupied) {
      return ArrayConjugate(cross.At({b, i, d, k}));
    }
    if (j < occupied && k < occupied) {
      if constexpr (std::is_floating_point_v<T>) {
        return cross.At({a, j, d, k});
      } else {
        return opposite.At({a, j, k, d});
      }
    }
    ArrayRequire(i < occupied && l < occupied, ArrayErrorCode::kLayout);
    if constexpr (std::is_floating_point_v<T>) {
      return cross.At({b, i, c, l});
    } else {
      return ArrayConjugate(opposite.At({b, i, l, c}));
    }
  }

 private:
  std::size_t Electronic(std::size_t p) const {
    if (electronic_index.empty()) {
      return p;
    }
    ArrayRequire(
        p < electronic_index.size() && electronic_index[p] < one.shape()[0],
        ArrayErrorCode::kLayout);
    return electronic_index[p];
  }
};

// Kreplin, Knowles and Werner (2019), Eqs. (21)–(26). Evaluate the
// multilinear integral transformation with no more than two T=U-I legs.
// Only source blocks with up to two indices outside occupied are read.
// The source must remain immutable and disjoint from the target.
// In directional mode substitute dT on one transformed leg at a time.
// Reference contraction used to check the prepared polynomial and its
// independently evaluated directional derivative.
template <bool derivative = false, std::size_t rank, LapackScalar T, class Read>
  requires(rank == 2 || rank == 4)
void MCSCFWMKTransformInto(
    std::span<const std::size_t> occupied, NDArray<const T, 2> delta,
    Read&& source, NDArray<T, rank> target,
    NDArray<const std::type_identity_t<T>, 2> direction = {}) {
  const auto n = delta.shape()[0];
  ArrayRequire(delta.shape()[1] == n &&
                   std::ranges::all_of(
                       target.shape(),
                       [&](auto size) { return size == occupied.size(); }),
               ArrayErrorCode::kShape);
  ValidateCIColumns(occupied, {}, n);
  ArrayCheckOutput(target, delta);
  ArrayCheckScratch(occupied, target);
  if constexpr (derivative) {
    ArrayRequire(std::ranges::equal(direction.shape(), delta.shape()),
                 ArrayErrorCode::kShape);
    ArrayCheckOutput(target, direction);
  }
  const auto factor = [](auto grid, std::size_t axis, std::size_t row,
                         std::size_t column) {
    const auto value = grid.At({row, column});
    return axis % 2 == 0 ? ArrayConjugate(value) : value;
  };
  for (auto row = 0UZ; row < target.Size(); ++row) {
    auto address = row;
    std::array<std::size_t, rank> local{}, global{};
    for (auto axis = rank; axis-- > 0;) {
      local[axis] = address % occupied.size();
      global[axis] = occupied[local[axis]];
      address /= occupied.size();
    }
    T value{};
    if constexpr (!derivative) {
      value = source(global);
    }
    auto substituted = global;
    for (auto i = 0UZ; i < rank; ++i) {
      for (auto p = 0UZ; p < n; ++p) {
        const auto left = factor(delta, i, p, global[i]);
        const auto dleft = [&] {
          if constexpr (derivative) {
            return factor(direction, i, p, global[i]);
          }
          return left;
        }();
        if (left == T{} && dleft == T{}) {
          continue;
        }
        substituted[i] = p;
        if (dleft != T{}) {
          value += dleft * source(substituted);
        }
        for (auto j = i + 1; j < rank; ++j) {
          for (auto q = 0UZ; q < n; ++q) {
            const auto right = factor(delta, j, q, global[j]);
            auto weight = dleft * right;
            if constexpr (derivative) {
              weight += left * factor(direction, j, q, global[j]);
            }
            if (weight != T{}) {
              substituted[j] = q;
              value += weight * source(substituted);
            }
          }
          substituted[j] = global[j];
        }
      }
      substituted[i] = global[i];
    }
    target.data()[target.LinearOffset(row)] = value;
  }
}

// A relative rotation changes only a few rows of each occupied column for
// many Hessian trial vectors. Prepare those addresses once per polynomial.
template <LapackScalar T>
struct MCSCFWMKShift {
  NDArray<const T, 2> delta;
  std::span<const std::size_t> occupied, offsets, rows;

  std::span<const std::size_t> Rows(std::size_t column) const {
    return rows.subspan(offsets[column], offsets[column + 1] - offsets[column]);
  }
};

enum class MCSCFWMKTransform { kActive, kGradient, kHessian };
inline constexpr auto kMCSCFWMKParallelERIEntries = 32'768UZ;

// The mixed derivative leaves one free ket leg and at most one shifted
// spectator. Reuse the same occupied-column shift list for all tensors.
// The source is read-only across workers and each worker owns output rows.
template <MCSCFWMKTransform mode, std::size_t rank, LapackScalar T, class Read>
  requires(rank == 2 || rank == 4)
void MCSCFWMKPolynomialInto(MCSCFWMKIntegrals<T> panels, MCSCFWMKShift<T> shift,
                            Read&& source, NDArray<T, rank> target,
                            ExecutionContext* context = nullptr) {
  constexpr bool kMixed = mode != MCSCFWMKTransform::kActive;
  const auto n = panels.occupied_index.size();
  std::array<std::size_t, rank> shape;
  shape.fill(shift.occupied.size());
  if constexpr (kMixed) {
    shape[1] = n;
  }
  ArrayRequire(std::ranges::equal(shift.delta.shape(), std::array{n, n}) &&
                   std::ranges::equal(target.shape(), shape),
               ArrayErrorCode::kShape);
  ArrayCheckOutput(target, shift.delta, panels.one, panels.same, panels.cross,
                   panels.opposite);
  ArrayCheckScratch(shift.occupied, target);
  ArrayCheckScratch(shift.offsets, target);
  ArrayCheckScratch(shift.rows, target);
  const auto coefficient = [&](auto axis, auto p, auto q) {
    const auto value = shift.delta.At({p, q});
    return axis % 2 ? value : ArrayConjugate(value);
  };
  const auto evaluate = [&](std::size_t row) {
    auto address = row;
    std::array<std::size_t, rank> indices{}, local{};
    for (auto axis = rank; axis-- > 0;) {
      local[axis] = address % shape[axis];
      indices[axis] =
          kMixed && axis == 1 ? local[axis] : shift.occupied[local[axis]];
      address /= shape[axis];
    }
    T value{};
    if (!kMixed || panels.IsElectronic(indices[1])) {
      if constexpr (mode != MCSCFWMKTransform::kHessian) {
        value = source(indices);
      }
      const auto original = indices;
      for (auto axis = 0UZ; axis < rank; ++axis) {
        if (kMixed && axis == 1) {
          continue;
        }
        for (auto p : shift.Rows(local[axis])) {
          const auto left = coefficient(axis, p, original[axis]);
          indices[axis] = p;
          value += left * source(indices);
          if constexpr (!kMixed) {
            for (auto next = axis + 1; next < rank; ++next) {
              for (auto q : shift.Rows(local[next])) {
                indices[next] = q;
                value += left * coefficient(next, q, original[next]) *
                         source(indices);
              }
              indices[next] = original[next];
            }
          }
        }
        indices[axis] = original[axis];
      }
    }
    target.data()[target.LinearOffset(row)] = value;
  };
  const auto size = target.Size();
  const auto range = [&](std::size_t begin, std::size_t end) {
    if constexpr (kMixed) {
      if (!panels.electronic_index.empty() && target.IsContiguous()) {
        // The free ket leg of an occupied-only model stays in that space.
        const auto width = ArrayProduct(target.shape().subspan(2));
        while (begin < end) {
          const auto next =
              begin + std::min(end - begin, width - begin % width);
          if (panels.IsElectronic((begin / width) % n)) {
            for (auto row = begin; row < next; ++row) {
              evaluate(row);
            }
          } else {
            std::fill_n(target.data() + begin, next - begin, T{});
          }
          begin = next;
        }
        return;
      }
    }
    for (auto row = begin; row < end; ++row) {
      evaluate(row);
    }
  };
  constexpr auto kTile = 2048UZ;
  if (context && size >= kMCSCFWMKParallelERIEntries &&
      ThreadingFor(context->Policy()).outer_threads > 1) {
    context->ForEach(size / kTile + (size % kTile != 0),
                     [&](std::size_t tile, WorkerContext) {
                       const auto begin = tile * kTile;
                       range(begin, begin + std::min(kTile, size - begin));
                     });
  } else {
    range(0, size);
  }
}

// Both mixed responses shift each occupied leg once. Resolve the source
// offsets by row and preserve the general polynomial's summation order.
template <MCSCFWMKTransform mode, LapackScalar T>
  requires(mode != MCSCFWMKTransform::kActive)
void MCSCFWMKMixedERIInto(MCSCFWMKIntegrals<T> panels, MCSCFWMKShift<T> shift,
                          NDArray<T, 4> output,
                          ExecutionContext* context = nullptr) {
  const auto n = panels.occupied_index.size(), o = shift.occupied.size();
  const auto oo = ArrayMultiply(o, o);
  ArrayRequire(
      std::ranges::equal(shift.delta.shape(), std::array{n, n}) &&
          std::ranges::equal(output.shape(), std::array{o, n, o, o}) &&
          std::ranges::equal(panels.same.shape(), std::array{n, n, o, o}) &&
          std::ranges::equal(panels.cross.shape(), std::array{n, o, n, o}),
      ArrayErrorCode::kShape);
  ArrayRequire(panels.occupied == o && panels.electronic_index.empty() &&
                   output.IsContiguous() && panels.same.IsContiguous() &&
                   panels.cross.IsContiguous() && !output.IsConjugated() &&
                   !panels.same.IsConjugated() &&
                   !panels.cross.IsConjugated() &&
                   shift.offsets.size() == ArraySizeAdd(o, 1) &&
                   shift.offsets.front() == 0 &&
                   shift.offsets.back() == shift.rows.size() &&
                   std::ranges::is_sorted(shift.offsets),
               ArrayErrorCode::kLayout);
  ArrayCheckOutput(output, shift.delta, panels.same, panels.cross);
  if constexpr (!std::same_as<T, double>) {
    ArrayRequire(
        panels.opposite.IsContiguous() && !panels.opposite.IsConjugated() &&
            std::ranges::equal(panels.opposite.shape(), std::array{n, o, o, n}),
        ArrayErrorCode::kLayout);
    ArrayCheckOutput(output, panels.opposite);
  }
  ArrayCheckScratch(shift.occupied, output);
  ArrayCheckScratch(shift.offsets, output);
  ArrayCheckScratch(shift.rows, output);
  ArrayCheckScratch(panels.occupied_index, output);
  ArrayRequire(
      std::ranges::all_of(shift.rows, [n](auto row) { return row < n; }),
      ArrayErrorCode::kBounds);
  for (auto p = 0UZ; p < o; ++p) {
    const auto a = shift.occupied[p];
    ArrayRequire(a < n && panels.occupied_index[a] == p,
                 ArrayErrorCode::kLayout);
  }
  if (!o) {
    return;
  }
  const bool reflect =
      std::same_as<T, double> && panels.real_coulomb_pair_symmetry;
  const auto* same = panels.same.data();
  const auto* cross = panels.cross.data();
  const auto same_block = [&](std::size_t p, std::size_t q) {
    return same + (p * n + q) * oo;
  };
  const auto evaluate = [&](std::size_t p) {
    const auto a = shift.occupied[p];
    for (auto b = 0UZ; b < n; ++b) {
      auto* dst = output.data() + (p * n + b) * oo;
      if constexpr (mode == MCSCFWMKTransform::kGradient) {
        std::copy_n(same_block(a, b), oo, dst);
      } else {
        std::fill_n(dst, oo, T{});
      }
      for (auto t : shift.Rows(p)) {
        const auto coefficient = ArrayConjugate(shift.delta.At({t, a}));
        const auto* src = same_block(t, b);
        for (auto j = 0UZ; j < oo; ++j) {
          dst[j] += coefficient * src[j];
        }
      }
      const auto j = panels.occupied_index[b];
      const auto* base = same_block(a, b);
      const auto* crossed = cross + (b * o + p) * n * o;
      // Real Coulomb pair symmetry makes the fourth-leg response the
      // transpose of the third-leg response in the last two indices.
      const auto add_third = [&](std::size_t r, std::size_t s, T value) {
        dst[r * o + s] += value;
        if (reflect) {
          dst[s * o + r] += value;
        }
      };
      // Read the same-pair panel whenever an occupied pair is intact.
      for (auto r = 0UZ; r < o; ++r) {
        for (auto t : shift.Rows(r)) {
          const auto coefficient =
              ArrayConjugate(shift.delta.At({t, shift.occupied[r]}));
          const auto k = panels.occupied_index[t];
          if constexpr (!std::same_as<T, double>) {
            if (k >= o && j >= o) {
              // The remaining occupied bra and ket select the opposite panel.
              const auto* src =
                  panels.opposite.data() + (b * o + p) * o * n + t;
              for (auto s = 0UZ; s < o; ++s) {
                dst[r * o + s] += coefficient * ArrayConjugate(src[s * n]);
              }
              continue;
            }
          }
          if (k < o || j >= o) {
            const auto* src = k < o ? base + k * o : crossed + t * o;
            for (auto s = 0UZ; s < o; ++s) {
              add_third(r, s, coefficient * src[s]);
            }
          } else {
            for (auto s = 0UZ; s < o; ++s) {
              add_third(
                  r, s,
                  coefficient * same_block(t, shift.occupied[s])[p * o + j]);
            }
          }
        }
      }
      if (reflect) {
        continue;
      }
      for (auto s = 0UZ; s < o; ++s) {
        for (auto t : shift.Rows(s)) {
          const auto coefficient = shift.delta.At({t, shift.occupied[s]});
          const auto l = panels.occupied_index[t];
          if (l < o) {
            for (auto r = 0UZ; r < o; ++r) {
              dst[r * o + s] += coefficient * base[r * o + l];
            }
          } else if (j >= o) {
            const auto* src = crossed + t * o;
            for (auto r = 0UZ; r < o; ++r) {
              dst[r * o + s] += coefficient * ArrayConjugate(src[r]);
            }
          } else {
            for (auto r = 0UZ; r < o; ++r) {
              dst[r * o + s] +=
                  coefficient * same_block(shift.occupied[r], t)[p * o + j];
            }
          }
        }
      }
    }
  };
  if (context && output.Size() >= kMCSCFWMKParallelERIEntries &&
      ThreadingFor(context->Policy()).outer_threads > 1) {
    context->ForEach(o, [&](std::size_t p, WorkerContext) { evaluate(p); });
  } else {
    for (auto p = 0UZ; p < o; ++p) {
      evaluate(p);
    }
  }
}

// Flatten the axes on either side of the selected leg and rotate it by GEMM.
template <std::size_t rank, LapackScalar T>
void MCSCFWMKOccupiedLegInto(NDArray<const T, 2> rotation,
                             NDArray<T, rank> dest, NDArray<const T, rank> src,
                             std::size_t axis) {
  const auto n = rotation.shape()[0];
  ArrayRequire(axis < rank && rotation.shape()[1] == n && src.IsContiguous() &&
                   dest.IsContiguous() && src.shape()[axis] == n &&
                   std::ranges::equal(src.shape(), dest.shape()),
               ArrayErrorCode::kShape);
  ArrayCheckOutput(dest, src, rotation);
  const auto left =
      axis % 2 ? rotation.TransposeView({1, 0}) : rotation.Adjoint();
  const auto rows = ArrayProduct(src.shape().first(axis));
  const auto columns = ArrayProduct(src.shape().subspan(axis + 1));
  const auto size = ArrayMultiply(n, columns);
  for (auto p = 0UZ; p < rows; ++p) {
    MatmulInto(
        left,
        NDArray<const T, 2>(
            src.Storage().subspan(src.Origin() + p * size, size), {n, columns}),
        NDArray<T, 2>(dest.Storage().subspan(dest.Origin() + p * size, size),
                      {n, columns}));
  }
}

struct MCSCFWMKPoint {
  double energy, residual;
};

struct MCSCFWMKReport {
  std::size_t microsteps = 0, solves = 0, updates = 0, actions = 0;
  double reduction = 0.;
};

inline constexpr auto kMCSCFWMKSubspace = 12UZ;
inline constexpr auto kMCSCFWMKCompleteLimit = 128UZ;
inline constexpr auto kMCSCFWMKExtendedLimit = 256UZ;

// Coordinates remain in the macro chart. Resetting the secants also resets
// the AH basis, because the cached Hessian images then describe another model.
// The fixed-density action uses replicated data and never enters a collective.
template <bool real_coordinates, LapackScalar T, class Space, class Evaluate,
          class BaseHessian, class Finish, class Refresh = std::nullptr_t,
          class Diagonal = std::nullptr_t>
MCSCFWMKReport MCSCFWMKMicroInto(
    const Space& space, Evaluate&& evaluate, BaseHessian&& base_hessian,
    Finish&& finish, NDArray<T, 1> x, double radius, double tolerance,
    std::size_t steps, Allocator allocator, std::size_t memory_limit,
    ExecutionContext& context, bool fixed_ci = false, bool complete = false,
    double refit_shift = std::numeric_limits<double>::infinity(),
    Refresh refresh = nullptr, std::span<double> refit_diagonal = {},
    bool reuse_diagonal = false, double energy_noise = 0.,
    Diagonal exact_diagonal = nullptr,
    EighDriver preferred_eigh = EighDriver::kQr, bool refresh_last = false) {
  const auto m = x.Size(), d = space.Dimension();
  const auto capacity = complete ? d : std::min(d, kMCSCFWMKSubspace);
  // A small chart can cheaply seed the AH basis with curvature directions.
  const bool gradient_seed = fixed_ci && d > 4 * capacity;
  // Reuse the diagonal already computed to seed larger real subspaces.
  const bool precondition = std::same_as<T, double> && !fixed_ci && !complete &&
                            d > kMCSCFWMKCompleteLimit;
  const auto history = steps ? std::min(steps - 1, 6UZ) : 0;
  std::optional<SolverWorkspacePlan<Space>> plan;
  Buffer<std::byte> backing;
  Buffer<T> vectors, base_images;
  Buffer<double> diagonal_storage;
  auto diagonal = refit_diagonal;
  Buffer<std::size_t> order;
  auto driver = complete && capacity >= 31 ? preferred_eigh : EighDriver::kQr;
  const auto prepare = [&] {
    context.Validate([&] {
      ArrayRequire(steps && capacity && m && std::isfinite(radius) &&
                       radius > 0 && std::isfinite(tolerance) && tolerance > 0,
                   ArrayErrorCode::kNumeric);
      ArrayRequire(diagonal.empty()
                       ? !reuse_diagonal
                       : (!complete && !gradient_seed && diagonal.size() == d),
                   ArrayErrorCode::kWorkspace);
      ArrayCheckScratch(diagonal, x);
      const auto elements = ArrayMultiply(m, 7 + 2 * history);
      auto auxiliary = ArrayMultiply(elements, sizeof(T));
      const auto image_count = complete ? ArrayMultiply(d, m) : 0;
      auxiliary =
          ArraySizeAdd(auxiliary, ArrayMultiply(image_count, sizeof(T)));
      if (!gradient_seed && !complete) {
        const auto element_bytes =
            sizeof(std::size_t) + (diagonal.empty() ? sizeof(double) : 0);
        auxiliary = ArraySizeAdd(auxiliary, ArrayMultiply(d, element_bytes));
      }
      ArrayRequire(auxiliary <= memory_limit, ArrayErrorCode::kWorkspace);
      plan.emplace(CoiterativeAHWorkspace(
          space, capacity, memory_limit - auxiliary, true, driver));
      backing = AllocateSolverBuffer<std::byte>(allocator, plan->Bytes());
      vectors = AllocateSolverBuffer<T>(allocator, elements);
      if (complete) {
        base_images = AllocateSolverBuffer<T>(allocator, image_count);
      } else if (!gradient_seed) {
        if (diagonal.empty()) {
          diagonal_storage = AllocateSolverBuffer<double>(allocator, d);
          diagonal = diagonal_storage.Span();
        }
        order = AllocateSolverBuffer<std::size_t>(allocator, d);
      }
    });
  };
  try {
    prepare();
  } catch (const ArrayError& error) {
    if (driver == EighDriver::kQr ||
        (error.Code() != ArrayErrorCode::kWorkspace &&
         error.Code() != ArrayErrorCode::kBackend)) {
      throw;
    }
    // A rank with more workspace may already have prepared the larger plan.
    backing = {};
    vectors = {};
    base_images = {};
    driver = EighDriver::kQr;
    prepare();
  }
  SolverWorkspace<Space> workspace(*plan, space, backing.Span());
  CoiterativeAHSubspace<Space> ah(space, workspace, capacity, driver);
  const auto vector = [&](std::size_t i) {
    return NDArray<T, 1>(vectors.Span().subspan(i * m, m), {m});
  };
  const auto gradient = vector(0), candidate = vector(1), step = vector(2),
             image = vector(3), residual = vector(4), trial = vector(5),
             new_gradient = vector(6);
  std::array<BFGSHessianScales, 6> scales{};
  std::size_t used = 0;
  MCSCFWMKReport report;
  bool have_images = false;
  const auto base_column = [&](auto j) {
    return NDArray<T, 1>(base_images.Span().subspan(j * m, m), {m});
  };
  const auto component = [&](auto v, std::size_t j) {
    if constexpr (!real_coordinates && !std::same_as<T, double>) {
      const auto value = v.At({j % m});
      return j < m ? value.real() : value.imag();
    } else {
      return std::real(v.At({j}));
    }
  };
  const auto hessian = [&](auto q, auto bq) {
    if (have_images) {
      space.Fill(bq);
      for (auto j = 0UZ; j < d; ++j) {
        if (const auto value = component(q, j); value != 0.) {
          space.Axpy(value, base_column(j).AsConst(), bq);
        }
      }
    } else {
      ++report.actions;
      base_hessian(q, bq);
    }
    for (auto k = 0UZ; k < used; ++k) {
      AddBFGSHessianUpdateInto(space, q, vector(7 + 2 * k).AsConst(),
                               vector(8 + 2 * k).AsConst(), scales[k], bq);
    }
  };
  const auto unit = [&](std::size_t j) {
    space.Fill(candidate);
    if constexpr (!real_coordinates && !std::same_as<T, double>) {
      candidate.At({j % m}) = j < m ? T{1} : T{0., 1.};
    } else {
      candidate.At({j}) = T{1};
    }
  };
  const auto evaluate_columns = [&](auto payload, auto&& evaluate_column) {
    const auto fill = [&](std::size_t first, std::size_t stride) {
      for (auto j = first; j < d; j += stride) {
        unit(j);
        evaluate_column(j);
      }
    };
    if (context.Size() > 1 && d > kMCSCFWMKCompleteLimit) {
      context.Sum(payload, [&] {
        std::ranges::fill(payload, typename decltype(payload)::value_type{});
        fill(static_cast<std::size_t>(context.Rank()),
             static_cast<std::size_t>(context.Size()));
      });
    } else {
      fill(0, 1);
    }
    report.actions += d;
  };
  space.Fill(x);
  auto current = evaluate(x.AsConst(), gradient);
  ++report.solves;
  finish(current.has_value());
  ArrayRequire(current.has_value(), ArrayErrorCode::kNumeric);
  const auto origin = current->energy;
  for (auto micro = 0UZ; micro < steps; ++micro) {
    const auto norm = space.Norm(gradient);
    if (norm <= tolerance) {
      break;
    }
    const auto displacement = space.Norm(x);
    if (displacement >= .95 * radius ||
        (micro == 8 && std::isfinite(refit_shift) &&
         context.MaxCount(displacement >= refit_shift))) {
      break;
    }
    if constexpr (!std::same_as<Refresh, std::nullptr_t>) {
      if (history && micro == history && refresh(x.AsConst(), displacement)) {
        // Secants and complete Hessian images belong to the previous base.
        used = 0;
        have_images = false;
      }
    }
    ah.Reset();
    if (gradient_seed) {
      // The macro solve rechecks these local polishing steps. Seed from
      // the gradient and expand only along the projected AH residuals.
      (void)ah.Expand(gradient.AsConst(), hessian);
    } else if (complete) {
      if (!have_images) {
        evaluate_columns(base_images.Span(), [&](std::size_t j) {
          base_hessian(candidate.AsConst(), base_column(j));
        });
        have_images = true;
      }
      if constexpr (CoiterativeAHSubspace<Space>::kCoordinateImages &&
                    !real_coordinates) {
        const auto image = [&](auto j, auto output) {
          unit(j);
          hessian(candidate.AsConst(), output);
        };
        ArrayRequire(ah.SetCoordinateImages(image), ArrayErrorCode::kNumeric);
      } else {
        for (auto j = 0UZ; j < d; ++j) {
          unit(j);
          (void)ah.Expand(candidate.AsConst(), hessian);
        }
      }
    } else {
      if (!micro && !reuse_diagonal) {
        evaluate_columns(diagonal, [&](std::size_t j) {
          if constexpr (!std::same_as<Diagonal, std::nullptr_t>) {
            if (const auto value = exact_diagonal(j)) {
              diagonal[j] = *value;
              return;
            }
          }
          base_hessian(candidate.AsConst(), image);
          diagonal[j] = space.Dotc(candidate, image);
        });
      }
      // The explicit P block uses negative curvature first. The residuals
      // expand its orthogonal complement without forming a dense Q Hessian.
      const auto count =
          std::min(capacity, std::max(1UZ, std::min(4UZ, capacity / 2)));
      const auto priority = [&](std::size_t j) {
        const auto b = diagonal[j];
        return std::pair{b < 0., b < 0. ? -b
                                        : std::abs(component(gradient, j)) /
                                              std::max(1e-8, std::abs(b))};
      };
      std::iota(order.Span().begin(), order.Span().end(), 0UZ);
      std::partial_sort(order.Span().begin(), order.Span().begin() + count,
                        order.Span().end(), [&](auto i, auto j) {
                          return priority(i) == priority(j)
                                     ? i < j
                                     : priority(i) > priority(j);
                        });
      for (auto j : order.Span().first(count)) {
        unit(j);
        (void)ah.Expand(candidate.AsConst(), hessian);
      }
    }
    const auto remaining = std::max(.05 * radius, radius - space.Norm(x));
    CoiterativeAHReport projected;
    while (ah.Columns() > 0) {
      projected =
          ah.Step(gradient.AsConst(), step, image, residual, 1e-10, remaining);
      if (ah.Columns() == capacity ||
          (projected.output_valid &&
           projected.equation_residual <= .05 * norm)) {
        break;
      }
      if (precondition && projected.output_valid) {
        for (auto j = 0UZ; j < d; ++j) {
          const auto scale =
              std::max(1e-3, std::abs(diagonal[j] - projected.eigenvalue));
          candidate.At({j}) = residual.At({j}) / scale;
        }
        if (ah.Expand(candidate.AsConst(), hessian).rank) {
          continue;
        }
      }
      space.Copy(projected.output_valid ? residual : gradient, candidate);
      if (ah.Expand(candidate.AsConst(), hessian).rank == 0) {
        break;
      }
    }
    if (!projected.output_valid || space.Dotc(gradient, step) >= 0.) {
      space.Fill(step);
      space.Axpy(-radius / norm, gradient, step);
    }
    const auto length = space.Norm(step);
    if (length > remaining) {
      space.Scale(remaining / length, step);
    }
    bool accepted = false;
    for (auto line = 0UZ; line < 6; ++line) {
      space.Copy(x, trial);
      space.Axpy(1., step, trial);
      auto point = evaluate(trial.AsConst(), new_gradient);
      ++report.solves;
      const auto roundoff =
          std::numeric_limits<double>::epsilon() * std::abs(current->energy);
      const auto slack =
          std::max(8 * roundoff, std::min(energy_noise, 128 * roundoff));
      if (point && (point->energy < current->energy - slack ||
                    (point->energy <= current->energy + slack &&
                     space.Norm(new_gradient) < .8 * norm))) {
        const bool replace = refresh_last && history && used == history &&
                             space.Norm(trial) >= .25 * radius;
        if ((used < history || replace) && point->residual < .1 * norm &&
            current->residual < .1 * norm) {
          const auto slot = replace ? used - 1 : used;
          const auto y = replace ? candidate : vector(7 + 2 * slot);
          const auto bs = replace ? image : vector(8 + 2 * slot);
          space.Copy(new_gradient, y);
          space.Axpy(-1., gradient, y);
          // The last correction is defined relative to the retained prefix.
          used = slot;
          hessian(step.AsConst(), bs);
          used = slot + static_cast<std::size_t>(replace);
          if (const auto update =
                  PrepareBFGSHessianUpdate(space, step, y, bs)) {
            if (replace) {
              space.Copy(y, vector(7 + 2 * slot));
              space.Copy(bs, vector(8 + 2 * slot));
            }
            scales[slot] = *update;
            used = slot + 1;
            ++report.updates;
          }
        }
        space.Copy(trial, x);
        space.Copy(new_gradient, gradient);
        current = point;
        finish(true);
        ++report.microsteps;
        accepted = true;
        break;
      }
      finish(false);
      space.Scale(.5, step);
    }
    if (!accepted) {
      break;
    }
  }
  report.reduction = origin - current->energy;
  return report;
}

}  // namespace autoqc
#endif  // AUTOQC_MCSCF_WMK_HPP
