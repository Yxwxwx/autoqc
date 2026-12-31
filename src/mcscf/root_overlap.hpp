#ifndef AUTOQC_MCSCF_ROOT_OVERLAP_HPP
#define AUTOQC_MCSCF_ROOT_OVERLAP_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

#include "ci/space.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/group_action.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/solver.hpp"

namespace autoqc {

// The orbital overlap is C_old^* S C_new in closed-then-active order.
// A closed orbital is present in every determinant of this spin channel.
// Work and occupations are caller-owned and reused across all minors.
template <LapackScalar T>
void MCSCFDeterminantOverlapsInto(const CIDeterminantSpace& active,
                                  std::size_t closed,
                                  NDArray<const T, 2> orbitals,
                                  NDArray<T, 2> result, NDArray<T, 2> minor,
                                  std::span<std::size_t> rows,
                                  std::span<std::size_t> columns,
                                  std::span<CIDeterminantSpace::Word> bits) {
  const auto size = ArraySizeAdd(closed, active.Electrons());
  const auto occupied = ArraySizeAdd(closed, active.Modes());
  const auto dimension = active.Dimension();
  ArrayRequire(
      rows.size() == size && columns.size() == size &&
          bits.size() == CIDeterminantSpace::Words(active.Modes()) &&
          orbitals.shape()[0] == occupied && orbitals.shape()[1] == occupied &&
          result.shape()[0] == dimension && result.shape()[1] == dimension &&
          minor.shape()[0] == size && minor.shape()[1] == size,
      ArrayErrorCode::kShape);
  ArrayCheckOutput(result, orbitals, minor);
  ArrayCheckOutput(minor, orbitals);
  const auto unpack = [&](std::size_t index, std::span<std::size_t> out) {
    active.UnrankInto(index, bits);
    for (auto i = 0UZ; i < closed; ++i) {
      out[i] = i;
    }
    auto i = closed;
    for (auto p = active.Next(bits, 0, true); p < active.Modes();
         p = active.Next(bits, p + 1, true)) {
      out[i++] = closed + p;
    }
  };
  for (auto i = 0UZ; i < dimension; ++i) {
    unpack(i, rows);
    for (auto j = 0UZ; j < dimension; ++j) {
      unpack(j, columns);
      for (auto p = 0UZ; p < size; ++p) {
        for (auto q = 0UZ; q < size; ++q) {
          minor.At({p, q}) = orbitals.At({rows[p], columns[q]});
        }
      }
      T determinant{1};
      for (auto p = 0UZ; p < size; ++p) {
        auto pivot = p;
        for (auto q = p + 1; q < size; ++q) {
          if (std::abs(minor.At({q, p})) > std::abs(minor.At({pivot, p}))) {
            pivot = q;
          }
        }
        const auto leading = minor.At({pivot, p});
        if (leading == T{}) {
          determinant = T{};
          break;
        }
        determinant *= pivot == p ? leading : -leading;
        for (auto q = p + 1; q < size; ++q) {
          std::swap(minor.At({p, q}), minor.At({pivot, q}));
        }
        if (pivot != p) {
          minor.At({pivot, p}) = minor.At({p, p});
        }
        for (auto q = p + 1; q < size; ++q) {
          const auto scale = minor.At({q, p}) / leading;
          for (auto r = p + 1; r < size; ++r) {
            minor.At({q, r}) -= scale * minor.At({p, r});
          }
        }
      }
      result.At({i, j}) = determinant;
    }
  }
}

struct MCSCFHomedRoot {
  std::size_t index = 0;
  double fidelity = 1.;
};

// For an m-dimensional projection, all squared singular values are at
// most one. Their sum minus m-1 bounds the smallest one from below.
// The frame operator error reduces each singular value by at most its norm.
inline double MCSCFSubspaceFidelity(std::size_t members, double squared_overlap,
                                    double frame_error = 0.) {
  ArrayRequire(members > 0 && squared_overlap >= 0. && frame_error >= 0.,
               ArrayErrorCode::kNumeric);
  const auto lowest =
      std::sqrt(std::clamp(squared_overlap - as<double>(members - 1), 0., 1.));
  const auto lower = std::max(0., lowest - frame_error);
  return lower * lower;
}

template <std::size_t n, class Joined>
auto MCSCFDegenerateGroups(Joined&& joined) {
  std::array<std::size_t, n> group{};
  for (auto i = 0UZ; i < n; ++i) {
    group[i] = i;
  }
  const auto parent = [&](auto i) {
    while (group[i] != i) {
      i = group[i];
    }
    return i;
  };
  for (auto i = 0UZ; i < n; ++i) {
    for (auto j = 0UZ; j < i; ++j) {
      if (joined(i, j)) {
        const auto a = parent(i), b = parent(j);
        group[std::max(a, b)] = std::min(a, b);
      }
    }
  }
  for (auto i = 0UZ; i < n; ++i) {
    group[i] = parent(i);
  }
  return group;
}

// Pivot within the selected orbital block, then apply the row operation
// to all remaining rows, including the active Schur complement.
template <LapackScalar T>
auto MCSCFOverlapPivotInto(NDArray<T, 2> factors, std::size_t col,
                           std::size_t end)
    -> std::optional<std::pair<std::size_t, T>> {
  auto pivot = col;
  const auto n = factors.shape()[0];
  for (auto row = col; row < end; ++row) {
    const auto x = factors.At({row, col});
    ArrayRequire(SolverFinite(x), ArrayErrorCode::kNumeric);
    if (std::abs(x) > std::abs(factors.At({pivot, col}))) {
      pivot = row;
    }
  }
  const auto leading = factors.At({pivot, col});
  constexpr auto kSmallPivot = 32 * std::numeric_limits<double>::epsilon();
  if (std::abs(leading) <= kSmallPivot) {
    return std::nullopt;
  }
  for (auto j = col; j < n; ++j) {
    std::swap(factors.At({col, j}), factors.At({pivot, j}));
  }
  for (auto row = col + 1; row < n; ++row) {
    auto& multiplier = factors.At({row, col});
    multiplier /= leading;
    for (auto j = col + 1; j < n; ++j) {
      factors.At({row, j}) -= multiplier * factors.At({col, j});
    }
  }
  return std::pair{pivot, leading};
}

template <LapackScalar T>
std::optional<T> MCSCFFactorClosedOverlapInto(NDArray<T, 2> factors,
                                              std::size_t closed) {
  ArrayRequire(
      factors.shape()[0] == factors.shape()[1] && closed <= factors.shape()[0],
      ArrayErrorCode::kShape);
  T determinant{1};
  for (auto col = 0UZ; col < closed; ++col) {
    const auto pivot = MCSCFOverlapPivotInto(factors, col, closed);
    // Restrict the Schur shortcut to closed pivots bounded away from zero.
    if (!pivot || std::abs(pivot->second) < .5) {
      return std::nullopt;
    }
    determinant *= pivot->first == col ? pivot->second : -pivot->second;
  }
  return determinant;
}

// The common ordered closed determinant leaves an overlap operator on
// the active coefficients: det(C) times the exterior power of the Schur
// complement. Drop the harmless global phase of det(C) and bound the
// difference from the site-basis identity by expanding (I + E)^N.
template <bool spatial, LapackScalar T>
double MCSCFActiveOverlapError(NDArray<const T, 2> orbitals,
                               NDArray<T, 2> factors, std::size_t closed,
                               std::size_t electrons) {
  const auto n = orbitals.shape()[0];
  ArrayRequire(closed <= n && orbitals.shape()[1] == n &&
                   std::ranges::equal(factors.shape(), orbitals.shape()),
               ArrayErrorCode::kShape);
  ArrayCheckOutput(factors, orbitals);
  CopyInto(orbitals, factors);
  double core = 1.;
  for (auto col = 0UZ; col < closed; ++col) {
    const auto pivot = MCSCFOverlapPivotInto(factors, col, closed);
    if (!pivot) {
      return std::numeric_limits<double>::infinity();
    }
    core *= std::abs(pivot->second);
  }
  if constexpr (spatial) {
    core *= core;
  }
  double sum = 0.;
  for (auto p = closed; p < n; ++p) {
    for (auto q = closed; q < n; ++q) {
      const auto defect = std::abs(factors.At({p, q}) - T(p == q));
      sum += defect * defect;
    }
  }
  return std::abs(1. - core) +
         core * std::expm1(as<double>(electrons) * std::log1p(std::sqrt(sum)));
}

// Apply the adjoint many-electron overlap to one or more CI columns.
// Eliminating the common closed columns gives their determinant times the
// active Schur complement. Row operations lift to single excitations on the
// exterior power, so scratch contains orbital matrices and CI vectors only. A
// rank-deficient pivot is reported before changing the output. A trial step can
// reduce its radius and retry in that case.
template <LapackScalar T, std::size_t rank = 1>
  requires(rank == 1 || rank == 2)
bool MCSCFExteriorOverlapInto(const CIDeterminantSpace& active,
                              std::size_t closed, NDArray<const T, 2> orbitals,
                              NDArray<const T, rank> old,
                              NDArray<T, rank> projected, NDArray<T, 2> factors,
                              std::span<std::size_t> pivots,
                              std::span<CIDeterminantSpace::Word> bits) {
  const auto m = active.Modes(), n = ArraySizeAdd(closed, m);
  const auto d = active.Dimension();
  ArrayRequire(std::ranges::equal(orbitals.shape(), std::array{n, n}) &&
                   std::ranges::equal(factors.shape(), orbitals.shape()) &&
                   old.shape()[0] == d &&
                   std::ranges::equal(old.shape(), projected.shape()) &&
                   pivots.size() == m &&
                   bits.size() == CIDeterminantSpace::Words(m),
               ArrayErrorCode::kShape);
  ArrayCheckOutput(projected, orbitals, factors, old);
  ArrayCheckOutput(factors, orbitals, old);
  ArrayCheckScratch(pivots, factors, orbitals, old, projected);
  ArrayCheckScratch(bits, factors, orbitals, old, projected);
  ArrayRequire(!ArrayRangesOverlap(pivots.data(), pivots.size_bytes(),
                                   bits.data(), bits.size_bytes()),
               ArrayErrorCode::kAliasing);
  CopyInto(orbitals.Adjoint(), factors);
  T core{1};
  for (auto col = 0UZ; col < n; ++col) {
    const auto entry =
        MCSCFOverlapPivotInto(factors, col, col < closed ? closed : n);
    // Spatial overlap matrices can fall back to direct minors on weak pivots.
    if (!entry || (rank == 2 && std::abs(entry->second) < .5)) {
      return false;
    }
    const auto [pivot, leading] = *entry;
    if (col < closed) {
      core *= pivot == col ? leading : -leading;
    } else {
      pivots[col - closed] = pivot - closed;
    }
  }

  const auto columns = rank == 1 ? 1UZ : old.shape()[1];
  const auto coefficient = [](const auto& x, std::size_t row,
                              std::size_t col) -> decltype(auto) {
    if constexpr (rank == 1) {
      return x.At({row});
    } else {
      return x.At({row, col});
    }
  };
  const auto factor = [&](std::size_t i, std::size_t j) {
    return factors.At({closed + i, closed + j});
  };
  const auto occupied = [&](std::size_t i) {
    return active.Next(bits, i, true) == i;
  };
  const auto move = [&](std::size_t from, std::size_t to) {
    auto sign = active.Phase(bits, from);
    active.Toggle(bits, from);
    sign *= active.Phase(bits, to);
    active.Toggle(bits, to);
    return std::pair{active.RankOccupation(bits), T(sign)};
  };
  // Shears out of the same orbital commute. A destination no longer
  // occupies that orbital, so all its moves can share one unranking.
  const auto shear = [&](std::size_t from, std::size_t begin, std::size_t end) {
    bool any = false;
    for (auto to = begin; to < end; ++to) {
      if (to < from) {
        factors.At({closed + to, closed + from}) /= factor(from, from);
      }
      any |= factor(to, from) != T{};
    }
    if (!any) {
      return;
    }
    for (auto i = 0UZ; i < d; ++i) {
      active.UnrankInto(i, bits);
      if (!occupied(from)) {
        continue;
      }
      for (auto to = active.Next(bits, begin, false); to < end;
           to = active.Next(bits, to + 1, false)) {
        const auto scale = factor(to, from);
        if (scale == T{}) {
          continue;
        }
        const auto [j, sign] = move(from, to);
        for (auto k = 0UZ; k < columns; ++k) {
          coefficient(projected, j, k) +=
              sign * scale * coefficient(projected, i, k);
        }
        active.Toggle(bits, from);
        active.Toggle(bits, to);
      }
    }
  };
  for (auto row = 0UZ; row < d; ++row) {
    active.UnrankInto(row, bits);
    T value = core;
    if constexpr (rank == 1) {
      value *= old.At({row});
    }
    for (auto i = active.Next(bits, 0, true); i < m;
         i = active.Next(bits, i + 1, true)) {
      value *= factor(i, i);
    }
    if constexpr (rank == 1) {
      projected.At({row}) = value;
    } else {
      for (auto k = 0UZ; k < columns; ++k) {
        projected.At({row, k}) = value * old.At({row, k});
      }
    }
  }
  // Invert the row operations that reduce U to its diagonal, then the
  // pivoted elimination that reduces the Schur complement to U.
  for (auto i = 0UZ; i < m; ++i) {
    shear(i, 0, i);
  }
  for (auto i = m; i-- > 0;) {
    shear(i, i + 1, m);
    const auto pivot = pivots[i];
    if (pivot != i) {
      for (auto row = 0UZ; row < d; ++row) {
        active.UnrankInto(row, bits);
        if (occupied(i)) {
          if (occupied(pivot)) {
            for (auto k = 0UZ; k < columns; ++k) {
              auto& value = coefficient(projected, row, k);
              value = -value;
            }
          } else {
            const auto [other, sign] = move(i, pivot);
            for (auto k = 0UZ; k < columns; ++k) {
              auto& a = coefficient(projected, row, k);
              auto& b = coefficient(projected, other, k);
              std::swap(a, b);
              a *= sign;
              b *= sign;
            }
          }
        }
      }
    }
  }
  return true;
}

template <LapackScalar T, class Project, class Use>
void WithMCSCFRootBank(std::span<const T> states, std::size_t dimension,
                       bool track, Allocator allocator,
                       ExecutionContext& context, Project&& project, Use&& use,
                       std::size_t rows_per_root = 1) {
  const auto extent = ArrayMultiply(dimension, rows_per_root);
  ArrayRequire(extent && states.size() % extent == 0, ArrayErrorCode::kShape);
  const auto roots = states.size() / extent;
  const auto column = [&](std::size_t root) {
    ArrayRequire(root < roots, ArrayErrorCode::kBounds);
    return states.subspan(root * extent, dimension);
  };
  const auto measure = [&](std::span<const T> prior, auto&& consume) {
    const auto image = project(prior);
    if (image.empty()) {
      return false;
    }
    for (auto root = 0UZ; root < roots; ++root) {
      double score = 0.;
      for (std::size_t row = 0; row < rows_per_root; ++row) {
        const auto candidate =
            states.subspan(root * extent + row * dimension, dimension);
        T overlap{};
        for (auto p = 0UZ; p < dimension; ++p) {
          overlap += ArrayConjugate(image[p]) * candidate[p];
        }
        score += std::norm(overlap);
      }
      consume(root, score);
    }
    return true;
  };
  const auto find = [&](std::size_t requested, std::span<const T> old,
                        std::span<T> next) {
    MCSCFHomedRoot choice{requested, track ? 0. : 1.};
    if (track && !measure(old, [&](auto root, double score) {
          if (score > choice.fidelity) {
            choice = {root, score};
          }
        })) {
      return choice;
    }
    ArrayRequire(next.size() == dimension, ArrayErrorCode::kShape);
    std::ranges::copy(column(choice.index), next.begin());
    return choice;
  };
  const auto subspace = [&](std::span<const std::size_t> members, auto&& prior,
                            auto&& target, std::span<std::size_t> chosen) {
    ArrayRequire(
        track && members.size() == chosen.size() && members.size() <= roots,
        ArrayErrorCode::kShape);
    Buffer<double> weights;
    context.Validate(
        [&] { weights = AllocateSolverBuffer<double>(allocator, roots); });
    auto scores = weights.Span();
    std::ranges::fill(scores, 0.);
    for (auto member : members) {
      if (!measure(prior(member),
                   [&](auto root, double score) { scores[root] += score; })) {
        return 0.;
      }
    }
    double norm = 0.;
    for (auto& root : chosen) {
      const auto best = std::ranges::max_element(scores);
      root = as<std::size_t>(best - scores.begin());
      norm += *best;
      *best = -1.;
    }
    const auto fidelity = MCSCFSubspaceFidelity(members.size(), norm);
    if (fidelity > .5) {
      std::ranges::sort(chosen);
      for (auto k = 0UZ; k < members.size(); ++k) {
        std::ranges::copy(column(chosen[k]), target(members[k]).begin());
      }
    }
    return fidelity;
  };
  std::forward<Use>(use)(find, subspace);
}

inline std::size_t MCSCFClusterEnd(std::span<const double> energy,
                                   std::size_t first, double tolerance) {
  auto end = first + 1;
  while (end < energy.size() && energy[end] - energy[first] <= tolerance) {
    ++end;
  }
  return end;
}

// Pick pair representatives from the residual determinant-space projector.
// A rotation of the input eigenvectors leaves this projector unchanged.
inline bool MCSCFKramersBasisInto(NDArray<const std::complex<double>, 2> states,
                                  NDArray<std::complex<double>, 2> paired,
                                  const CIDeterminantSpace& full,
                                  const MonomialAntiunitaryAction& reversal,
                                  std::span<CIDeterminantSpace::Word> first,
                                  std::span<CIDeterminantSpace::Word> second) {
  using T = std::complex<double>;
  const auto count = states.shape()[0], dimension = states.shape()[1];
  const auto overlap = [&](auto a, std::size_t i, auto b, std::size_t j) {
    T value{};
    for (auto p = 0UZ; p < dimension; ++p) {
      value += std::conj(a.At({i, p})) * b.At({j, p});
    }
    return value;
  };
  for (auto i = 0UZ; i < count; i += 2) {
    auto pivot = 0UZ;
    double best = 0.;
    for (auto p = 0UZ; p < dimension; ++p) {
      double diagonal = 0.;
      for (auto j = 0UZ; j < count; ++j) {
        diagonal += std::norm(states.At({j, p}));
      }
      for (auto j = 0UZ; j < i; ++j) {
        diagonal -= std::norm(paired.At({j, p}));
      }
      if (diagonal > best + 1e-12) {
        pivot = p;
        best = diagonal;
      }
    }
    if (!(best > 0.)) {
      return false;
    }
    double norm = 0.;
    for (auto p = 0UZ; p < dimension; ++p) {
      T component{};
      for (auto j = 0UZ; j < count; ++j) {
        component += states.At({j, p}) * std::conj(states.At({j, pivot}));
      }
      for (auto j = 0UZ; j < i; ++j) {
        component -= paired.At({j, p}) * std::conj(paired.At({j, pivot}));
      }
      paired.At({i, p}) = component;
      norm += std::norm(component);
    }
    if (!(norm > 0.) || std::abs(norm - best) > 1e-8) {
      return false;
    }
    const auto inverse = 1. / std::sqrt(norm);
    for (auto p = 0UZ; p < dimension; ++p) {
      auto& value = paired.At({i, p});
      value *= inverse;
      full.UnrankInto(p, first);
      const auto phase = CIDeterminantSpace::TransformOccupationInto(
          first, second, reversal.Destinations(), reversal.Phases());
      paired.At({i + 1, full.RankOccupation(second)}) =
          MonomialQuarterTurn(phase, std::conj(value));
    }
    double captured = 0.;
    for (auto j = 0UZ; j < count; ++j) {
      captured += std::norm(overlap(states, j, paired, i + 1));
    }
    if (std::abs(captured - 1.) > 1e-8) {
      return false;
    }
    for (auto j = 0UZ; j <= i; ++j) {
      if (std::abs(overlap(paired, j, paired, i + 1)) > 1e-8) {
        return false;
      }
    }
  }
  return true;
}

// Extract one native root at a time. Coefficients and the exterior action
// stay on rank zero; every rank uses the same small root overlap matrix.
// The consumer borrows the first trial root on rank zero during the call.
template <class Solver, class Consume = std::nullptr_t>
bool MCSCFTryMPSOverlapsInto(Solver& solver, std::size_t modes,
                             std::size_t electrons, std::size_t closed,
                             NDArray<const typename Solver::Scalar, 2> cross,
                             NDArray<double, 2> scores,
                             BudgetAllocator<>& budget,
                             ExecutionContext& context,
                             Consume consume = nullptr) {
  using T = typename Solver::Scalar;
  const auto roots = scores.shape()[0];
  const auto d = CIDeterminantSpace::Dimension(modes, electrons);
  const auto o = ArraySizeAdd(modes, closed);
  const auto resource = budget.GetAllocator();
  BudgetAllocator<>::Reservation native;
  std::optional<CIDeterminantSpace> space;
  Buffer<T> states, image, factors;
  Buffer<std::size_t> pivots;
  Buffer<CIDeterminantSpace::Word> bits;
  try {
    if (!context.AgreePrepared([&] {
          auto reservation =
              budget.ReserveBytes(solver.DeterminantExpansionBytes());
          if (!reservation) {
            return false;
          }
          native = std::move(reservation).Value();
          if (context.Rank() != 0) {
            return true;
          }
          space.emplace(modes, electrons, resource, budget.AvailableBytes());
          states = AllocateSolverBuffer<T>(
              resource, ArrayMultiply(ArrayMultiply(2, roots), d));
          image = AllocateSolverBuffer<T>(resource, d);
          factors = AllocateSolverBuffer<T>(resource, ArrayMultiply(o, o));
          pivots = AllocateSolverBuffer<std::size_t>(resource, modes);
          bits = AllocateSolverBuffer<CIDeterminantSpace::Word>(
              resource, CIDeterminantSpace::Words(modes));
          return true;
        })) {
      return false;
    }
    const auto state = [&](std::size_t row) {
      return space ? states.Span().subspan(row * d, d) : std::span<T>{};
    };
    for (auto j = 0UZ; j < roots; ++j) {
      solver.RootDeterminantsInto(false, j, space ? &*space : nullptr,
                                  state(j));
      solver.RootDeterminantsInto(true, j, space ? &*space : nullptr,
                                  state(roots + j));
    }
    if (!context.AgreePrepared([&] {
          if (!space) {
            return true;
          }
          for (auto i = 0UZ; i < roots; ++i) {
            if (!MCSCFExteriorOverlapInto(*space, closed, cross,
                                          NDArray<const T, 1>(state(i), {d}),
                                          NDArray<T, 1>(image.Span(), {d}),
                                          NDArray<T, 2>(factors.Span(), {o, o}),
                                          pivots.Span(), bits.Span())) {
              return false;
            }
            for (auto j = 0UZ; j < roots; ++j) {
              const auto next = state(roots + j);
              T overlap{};
              for (auto k = 0UZ; k < d; ++k) {
                overlap += ArrayConjugate(image.Span()[k]) * next[k];
              }
              const auto score = std::norm(overlap);
              if (!std::isfinite(score) || score > 1. + 1e-8) {
                return false;
              }
              scores.At({i, j}) = score;
            }
          }
          if constexpr (!std::same_as<Consume, std::nullptr_t>) {
            if (roots) {
              consume(std::span<const T>(state(roots)));
            }
          }
          return true;
        })) {
      return false;
    }
    context.Broadcast(scores.Storage(), 0);
    return true;
  } catch (const ArrayError& error) {
    if (error.Code() != ArrayErrorCode::kWorkspace) {
      throw;
    }
    return false;
  }
}

// The root bank may use a sector-specific, coupled, or real Kramers basis.
// Expand its owner rows with CI's certified basis phases before comparing
// physical spinor determinants across different frames.
template <class Operator, class Vectors, class Use>
bool WithMCSCFSpinorHoming(Operator& op, Vectors vectors, std::size_t roots,
                           std::size_t modes, std::size_t closed,
                           std::size_t electrons,
                           NDArray<const std::complex<double>, 2> cross,
                           Allocator allocator, std::size_t bytes,
                           ExecutionContext& context, Use&& use,
                           const MonomialAntiunitaryAction* reversal = nullptr,
                           std::span<const double> energies = {},
                           double degeneracy_tolerance = 0.) {
  using T = std::complex<double>;
  using Word = CIDeterminantSpace::Word;
  BudgetAllocator budget(allocator, bytes);
  const auto work = budget.GetAllocator();
  const auto words = CIDeterminantSpace::Words(modes);
  const auto o = ArraySizeAdd(modes, closed);
  const auto d = CIDeterminantSpace::Dimension(modes, electrons);
  std::optional<CIDeterminantSpace> full;
  Buffer<T> states, image, factors;
  Buffer<Word> bits;
  Buffer<std::size_t> pivots;
  context.Validate([&] {
    full.emplace(modes, electrons, work, budget.AvailableBytes());
    states = AllocateSolverBuffer<T>(work, ArrayMultiply(roots, d));
    bits = AllocateSolverBuffer<Word>(work, ArrayMultiply(2, words));
    if (cross.Size()) {
      image = AllocateSolverBuffer<T>(work, d);
      factors = AllocateSolverBuffer<T>(work, ArrayMultiply(o, o));
      pivots = AllocateSolverBuffer<std::size_t>(work, modes);
    }
  });
  const auto& space = op.DistributedSpace();
  const auto first = bits.Span().first(words), second = bits.Span().last(words);
  context.Sum(states.Span(), [&] {
    std::ranges::fill(states.Span(), T{});
    space.WithLocal(vectors, [&](auto local) {
      for (auto row = 0UZ; row < local.shape()[0]; ++row) {
        const auto global = space.LocalBegin() + row;
        const auto collect = [&](auto occupation, T phase) {
          if (phase == T{}) {
            return;
          }
          const auto address = full->RankOccupation(occupation);
          for (auto root = 0UZ; root < roots; ++root) {
            states.Span()[root * d + address] += phase * local.At({row, root});
          }
        };
        if constexpr (requires {
                        op.BasisComponentsInto(global, first, second);
                      }) {
          const auto phases = op.BasisComponentsInto(global, first, second);
          collect(first, phases[0]);
          collect(second, phases[1]);
        } else {
          op.UnrankInto(global, first);
          collect(first, T{1});
        }
      }
    });
  });
  std::size_t largest = 2;
  if (reversal) {
    int certified = 1;
    Buffer<T> paired;
    context.Validate([&] {
      ArrayRequire(roots == energies.size() && roots % 2 == 0 &&
                       electrons % 2 == 1 && reversal->Dimension() == modes &&
                       reversal->SquareSign() == -1,
                   ArrayErrorCode::kLayout);
      for (auto start = 0UZ; start < roots;) {
        const auto end = MCSCFClusterEnd(energies, start, degeneracy_tolerance);
        const auto count = end - start;
        if (count % 2) {
          certified = 0;
          return;
        }
        largest = std::max(largest, count);
        start = end;
      }
      if (context.Rank() != 0) {
        return;
      }
      if (largest > 2) {
        paired = AllocateSolverBuffer<T>(work, ArrayMultiply(largest, d));
      }
      const auto destinations = reversal->Destinations();
      const auto phases = reversal->Phases();
      for (std::size_t root = 0; root < roots;) {
        const auto end = MCSCFClusterEnd(energies, root, degeneracy_tolerance);
        const auto count = end - root;
        if (count > 2) {
          const auto block = states.Span().subspan(root * d, count * d);
          const NDArray<T, 2> output(paired.Span().first(block.size()),
                                     {count, d});
          if (!MCSCFKramersBasisInto(NDArray<const T, 2>(block, {count, d}),
                                     output, *full, *reversal, first, second)) {
            certified = 0;
            return;
          }
          std::ranges::copy(output.Storage(), block.begin());
          root = end;
          continue;
        }
        const auto state = states.Span().subspan(root * d, d);
        const auto mate = states.Span().subspan((root + 1) * d, d);
        T overlap{};
        for (std::size_t p = 0; p < d; ++p) {
          full->UnrankInto(p, first);
          const auto phase = CIDeterminantSpace::TransformOccupationInto(
              first, second, destinations, phases);
          overlap += std::conj(mate[full->RankOccupation(second)]) *
                     MonomialQuarterTurn(phase, std::conj(state[p]));
        }
        certified &= std::norm(overlap) >= 1. - 1e-8;
        root = end;
      }
    });
    if (context.Size() > 1) {
      context.Broadcast(std::span(&certified, 1), 0);
    }
    if (!certified) {
      return false;
    }
    if (largest > 2 && context.Size() > 1) {
      for (auto root = 0UZ; root < roots;) {
        const auto end = MCSCFClusterEnd(energies, root, degeneracy_tolerance);
        if (end - root > 2) {
          context.Broadcast(states.Span().subspan(root * d, (end - root) * d),
                            0);
        }
        root = end;
      }
    }
  }
  using Space = std::remove_cvref_t<decltype(space)>;
  std::optional<typename Space::Bank> rotated;
  if (largest > 2) {
    rotated.emplace(space.MakeBank(1, work, budget.AvailableBytes()));
  }
  const auto read_state = [&](std::size_t root) {
    const auto row = (reversal ? 2 : 1) * root;
    if constexpr (requires { op.UnrankInto(0, first); }) {
      if (rotated) {
        auto begin = 0UZ, end = 0UZ;
        do {
          begin = end;
          end = MCSCFClusterEnd(energies, begin, degeneracy_tolerance);
        } while (end <= row);
        if (end - begin == 2) {
          return space.Column(vectors, row);
        }
        const auto bank = space.Bind(*rotated);
        space.WithLocal(bank, [&](auto local) {
          for (auto p = 0UZ; p < space.LocalRows(); ++p) {
            op.UnrankInto(space.LocalBegin() + p, first);
            const auto address = full->RankOccupation(first);
            local.At({p, 0}) = states.Span()[row * d + address];
          }
        });
        return space.Column(space.ReadOnly(bank), 0);
      }
    }
    return space.Column(vectors, row);
  };
  const auto project = [&](std::span<const T> old) -> std::span<const T> {
    const NDArray<T, 1> projected(image.Span(), {d});
    if (!MCSCFExteriorOverlapInto(
            *full, closed, cross, NDArray<const T, 1>(old, {d}), projected,
            NDArray<T, 2>(factors.Span(), {o, o}), pivots.Span(), first)) {
      return {};
    }
    return image.Span();
  };
  WithMCSCFRootBank<T>(
      states.Span(), d, cross.Size() != 0, work, context, project,
      [&](auto find, auto select) { use(find, select, read_state); },
      reversal ? 2 : 1);
  return true;
}

// Scoped to one C1 spin sector. The first expansion counts links, the next
// records them. Only recoupling coefficients survive a change of orbitals.
struct MCSCFCSFExpansion {
  struct Term {
    std::size_t row, determinant;
    double weight;
  };
  std::array<std::size_t, 5> layout{};
  std::size_t count = 0;
  Buffer<Term> terms;
  bool ready = false;

  void Prepare(Allocator allocator, std::size_t available,
               ExecutionContext& context) {
    ready = false;
    if (!context.AgreePrepared([&] {
          if (!count || count > available / 64 / sizeof(Term)) {
            return false;
          }
          auto buffer = Buffer<Term>::CreateForOverwrite(allocator, count);
          if (!buffer) {
            return false;
          }
          terms = std::move(buffer.Value());
          return true;
        })) {
      terms = {};
    }
  }
};

// Expand the owner-local CSF rows into an alpha/beta product basis. Contract
// the two exterior overlaps separately, so the two-spin determinant overlap
// never has to be materialized. The initial frame uses the requested ordinal.
template <class Operator, class Vectors, class Use>
void WithMCSCFSpatialHoming(Operator& op, Vectors vectors, std::size_t roots,
                            std::size_t active, std::size_t closed,
                            std::size_t alpha, std::size_t beta,
                            NDArray<const double, 2> cross, Allocator allocator,
                            std::size_t bytes, ExecutionContext& context,
                            Use&& use, MCSCFCSFExpansion* expansion = nullptr) {
  BudgetAllocator budget(allocator, bytes);
  const auto work = budget.GetAllocator();
  using Word = CIDeterminantSpace::Word;
  const auto words = CIDeterminantSpace::Words(active);
  const auto full_words = CIDeterminantSpace::Words(ArrayMultiply(2, active));
  const bool shared_exterior = alpha == beta;
  std::optional<CIDeterminantSpace> up, down;
  Buffer<Word> bits;
  Buffer<double> states, left, right, temporary, projected;
  std::size_t na = 0, nb = 0, d = 0;
  context.Validate([&] {
    up.emplace(active, alpha, work, budget.AvailableBytes());
    down.emplace(active, beta, work, budget.AvailableBytes());
    na = up->Dimension();
    nb = down->Dimension();
    d = ArrayMultiply(na, nb);
    bits = AllocateSolverBuffer<Word>(
        work, ArraySizeAdd(full_words, ArrayMultiply(2, words)));
    states = AllocateSolverBuffer<double>(work, ArrayMultiply(roots, d));
    if (cross.Size()) {
      left = AllocateSolverBuffer<double>(work, ArrayMultiply(na, na));
      if (!shared_exterior) {
        right = AllocateSolverBuffer<double>(work, ArrayMultiply(nb, nb));
      }
      temporary = AllocateSolverBuffer<double>(work, d);
      projected = AllocateSolverBuffer<double>(work, d);
      const auto capacity = ArraySizeAdd(closed, std::max(alpha, beta));
      auto indices =
          AllocateSolverBuffer<std::size_t>(work, ArrayMultiply(2, capacity));
      // Equal spin spaces share one exterior matrix. Lift the orbital map
      // on the identity using the two buffers reserved for projection.
      if (shared_exterior && na >= 32 && d >= cross.Size() &&
          indices.Size() >= active) {
        const NDArray<double, 2> identity(temporary.Span(), {na, na});
        FillInto(identity, 0.);
        for (auto i = 0UZ; i < na; ++i) {
          identity.At({i, i}) = 1.;
        }
        const auto n = ArraySizeAdd(closed, active);
        if (MCSCFExteriorOverlapInto(
                *up, closed, cross.Adjoint(), identity.AsConst(),
                NDArray<double, 2>(left.Span(), {na, na}),
                NDArray<double, 2>(projected.Span(), {n, n}),
                indices.Span().first(active), bits.Span().last(words))) {
          return;
        }
      }
      auto values =
          AllocateSolverBuffer<double>(work, ArrayMultiply(capacity, capacity));
      auto reduced = cross;
      auto common = closed;
      double core = 1.;
      // Every rank in a collective solve must make the same homing decision.
      const bool factor_closed =
          context.Size() == 1 && closed && std::max(na, nb) >= 32;
      auto factors =
          Buffer<double>::Create(work, factor_closed ? cross.Size() : 0);
      if (factors && factors.Value().Size()) {
        const auto occupied = ArraySizeAdd(closed, active);
        const NDArray<double, 2> matrix(factors.Value().Span(),
                                        {occupied, occupied});
        CopyInto(cross, matrix);
        if (const auto determinant =
                MCSCFFactorClosedOverlapInto(matrix, closed)) {
          const auto selected = NDArraySlice::Range(closed, occupied);
          reduced =
              matrix.SliceAxis(0, selected).SliceAxis(1, selected).AsConst();
          common = 0;
          core = *determinant;
        }
      }
      const auto minors = [&](const auto& det, auto overlap) {
        const auto size = ArraySizeAdd(common, det.Electrons());
        MCSCFDeterminantOverlapsInto(
            det, common, reduced, overlap,
            NDArray<double, 2>(values.Span().first(ArrayMultiply(size, size)),
                               {size, size}),
            indices.Span().first(size), indices.Span().subspan(capacity, size),
            bits.Span().last(words));
        if (common != closed) {
          for (auto& value : overlap.Storage()) {
            value *= core;
          }
        }
      };
      minors(*up, NDArray<double, 2>(left.Span(), {na, na}));
      if (!shared_exterior) {
        minors(*down, NDArray<double, 2>(right.Span(), {nb, nb}));
      }
    }
  });
  const auto& space = op.DistributedSpace();
  const auto occupation = bits.Span().first(full_words);
  const auto abits = bits.Span().subspan(full_words, words);
  const auto bbits = bits.Span().last(words);
  context.Sum(states.Span(), [&] {
    std::ranges::fill(states.Span(), 0.);
    space.WithLocal(vectors, [&](auto local) {
      const auto layout =
          std::array{active, alpha, beta, space.LocalBegin(), local.shape()[0]};
      if (expansion && expansion->count && expansion->layout != layout) {
        expansion = nullptr;
      }
      const auto add = [&](const MCSCFCSFExpansion::Term& term) {
        for (auto root = 0UZ; root < roots; ++root) {
          states.Data()[root * d + term.determinant] +=
              term.weight * local.At({term.row, root});
        }
      };
      if (expansion && expansion->ready) {
        for (const auto& term : expansion->terms.Span()) {
          ArrayRequire(term.determinant < d, ArrayErrorCode::kBounds);
          add(term);
        }
        return;
      }
      auto count = 0UZ;
      for (auto row = 0UZ; row < local.shape()[0]; ++row) {
        op.ForBasisDeterminants(
            space.LocalBegin() + row, occupation,
            [&](auto occupied, double phase) {
              CIDeterminantSpace::Extract(occupied, 0, active, abits);
              CIDeterminantSpace::Extract(occupied, active, active, bbits);
              const auto address =
                  up->RankOccupation(abits) * nb + down->RankOccupation(bbits);
              const MCSCFCSFExpansion::Term term{row, address, phase};
              if (expansion) {
                if (count < expansion->terms.Size()) {
                  expansion->terms.Data()[count] = term;
                }
                count = ArraySizeAdd(count, 1);
              }
              add(term);
            });
      }
      if (expansion) {
        expansion->layout = layout;
        expansion->count = count;
        expansion->ready = count && count == expansion->terms.Size();
      }
    });
  });
  const auto project = [&](std::span<const double> old) {
    const NDArray<const double, 2> prior(old, {na, nb});
    const NDArray<const double, 2> pa(left.Span(), {na, na});
    const NDArray<const double, 2> pb(
        shared_exterior ? left.Span() : right.Span(), {nb, nb});
    const NDArray<double, 2> temp(temporary.Span(), {na, nb});
    const NDArray<double, 2> image(projected.Span(), {na, nb});
    MatmulInto(pa.Adjoint(), prior, temp);
    MatmulInto(temp.AsConst(), pb, image);
    return projected.Span();
  };
  WithMCSCFRootBank<double>(states.Span(), d, cross.Size() != 0, work, context,
                            project, std::forward<Use>(use));
}

}  // namespace autoqc
#endif  // AUTOQC_MCSCF_ROOT_OVERLAP_HPP
