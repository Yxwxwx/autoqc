#ifndef AUTOQC_CC_DISTRIBUTED_CCSD_HPP
#define AUTOQC_CC_DISTRIBUTED_CCSD_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

#include "cc/iteration.hpp"
#include "cc/kernels.hpp"
#include "method.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/ga.hpp"
#include "utils/ga_solver.hpp"
#include "utils/lapack.hpp"
#include "utils/linear_solver.hpp"
#include "utils/memory_plan.hpp"
#include "utils/mixing.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/solver.hpp"
#include "utils/threading.hpp"
#include "wick/distributed.hpp"
#if defined(AUTOQC_USE_MPI)
#include "wick/distributed_program.hpp"
#endif

namespace autoqc {

class MoleOwner;

#if defined(AUTOQC_USE_HDF5)
class ScratchPath;
class ScratchSession;
#endif

// Only the mandatory real, factored RCCSD program can drop unused ERIs.
// The general evaluator, restarts and orbital response bind every slot.
struct CCSDFieldLayout {
  std::size_t occupied, virtuals, width;
  bool factored_rhf;
  static constexpr auto kS8Inputs = [] {
    std::array<bool, 20> used{};
    for (auto slot : RestrictedCCSDS8ContractionData::bindings) {
      if (slot < used.size()) {
        used[slot] = true;
      }
    }
    return used;
  }();
  static_assert(kS8Inputs[0] && kS8Inputs[1] && kS8Inputs[2] && kS8Inputs[3] &&
                kS8Inputs[9]);
  constexpr bool Needs(std::size_t slot) const {
    return !factored_rhf || kS8Inputs.at(slot);
  }
  template <std::size_t rank>
  constexpr GlobalArraySpec<rank> Spec(std::size_t slot) const {
    GlobalArraySpec<rank> spec;
    spec.tile_shape.fill(width);
    for (std::size_t i = 0; i < rank; ++i) {
      spec.shape[i] = (slot & (1UZ << i)) ? virtuals : occupied;
    }
    return spec;
  }
  template <LapackScalar T>
  constexpr std::size_t LocalBytes(std::size_t ranks,
                                   std::size_t process) const {
    std::size_t total = 0;
    for (auto i = 0UZ; i < kS8Inputs.size(); ++i) {
      if (!Needs(i)) {
        continue;
      }
      const auto layout =
          i < 4 ? GlobalArray<T, 2>::Query(Spec<2>(i), ranks, process)
                : GlobalArray<T, 4>::Query(Spec<4>(i - 4), ranks, process);
      total = ArraySizeAdd(total, layout.TotalBytes());
    }
    return total;
  }
};

template <LapackScalar T, std::size_t rank, class F>
void ForLocalCCSDTiles(GlobalArrayView<T, rank> output, F&& use) {
  const auto& array = output.Descriptor();
  for (std::size_t i = 0; i < array.LocalTileCount(); ++i) {
    const auto tile = array.LocalTileId(i);
    auto local = output.WriteLocalTile(tile);
    use(tile, local.View());
  }
}

template <LapackScalar T>
static void PublishSpatialCCSDMoTiles(
    std::array<std::optional<GlobalArray<T, 4>>, 16>& fields,
    std::array<std::size_t, 2> occupied, std::array<std::size_t, 2> active,
    std::size_t width, std::size_t first, std::size_t r0, std::size_t s0,
    NDArray<const T, 3> block, T scale, std::span<T> tile) {
  const auto [left, right] = active;
  const auto [left_occ, right_occ] = occupied;
  const auto rows = block.shape()[0];
  ArrayRequire(first % left == 0 && rows % left == 0, ArrayErrorCode::kLayout);
  const auto r_end = r0 + block.shape()[1], s_end = s0 + block.shape()[2];
  const auto orbital = [](std::size_t i, std::size_t no) {
    return i < no ? i : i - no;
  };
  const auto boundary = [&](std::size_t i, std::size_t no, std::size_t end) {
    return i +
           std::min(width - orbital(i, no) % width, (i < no ? no : end) - i);
  };
  const auto p0 = first / left;
  const auto p_end = p0 + rows / left;
  const bool batch_p =
      tile.size() > ArrayProduct(std::array{width, width, width});
  // (p*q, r, s) batches contain complete q rows for each p.
  for (std::size_t p = p0; p < p_end;) {
    const auto p_stop =
        batch_p ? std::min(p_end, boundary(p, left_occ, left)) : p + 1;
    for (std::size_t r = r0; r < r_end;) {
      const auto r_stop = std::min(r_end, boundary(r, right_occ, right));
      for (std::size_t s = s0; s < s_end;) {
        const auto s_stop = std::min(s_end, boundary(s, right_occ, right));
        for (std::size_t q = 0; q < left;) {
          const auto q_stop = boundary(q, left_occ, left);
          const auto slot =
              (p >= left_occ ? 1U : 0U) | (q >= left_occ ? 2U : 0U) |
              (r >= right_occ ? 4U : 0U) | (s >= right_occ ? 8U : 0U);
          if (!fields[slot]) {
            q = q_stop;
            continue;
          }
          const auto target = fields[slot]->Handle();
          const auto id = target.Descriptor().TileId(
              {orbital(p, left_occ) / width, orbital(q, left_occ) / width,
               orbital(r, right_occ) / width, orbital(s, right_occ) / width});
          const auto sizes = target.Descriptor().TileShape(id);
          const auto r_size = r_stop - r, s_size = s_stop - s;
          const bool whole_ket = r_size == sizes[2] && s_size == sizes[3];
          const auto q_count =
              whole_ket ? std::min(q_stop - q, tile.size() / (r_size * s_size))
                        : 1UZ;
          // Adjacent p planes are contiguous only with complete q, r and s.
          const auto planes = whole_ket && q_count == sizes[1]
                                  ? tile.size() / (q_count * r_size * s_size)
                                  : 1UZ;
          const auto step = s_size == sizes[3] ? r_size : 1UZ;
          for (auto begin = p; begin < p_stop;) {
            const auto end = begin + std::min(planes, p_stop - begin);
            const auto plane = ((orbital(begin, left_occ) % width) * sizes[1] +
                                orbital(q, left_occ) % width) *
                               sizes[2];
            for (auto k = r; k < r_stop; k += step) {
              std::size_t count = 0;
              for (auto i = begin; i < end; ++i) {
                const auto row = (i - p0) * left;
                for (auto j = q; j < q + q_count; ++j) {
                  for (auto l = k; l < k + step; ++l) {
                    for (auto m = s; m < s_stop; ++m) {
                      tile[count++] =
                          scale * block.At({row + j, l - r0, m - s0});
                    }
                  }
                }
              }
              const auto offset =
                  (plane + orbital(k, right_occ) % width) * sizes[3] +
                  orbital(s, right_occ) % width;
              target.PutTileRangeFrom(id, offset, tile.first(count));
            }
            begin = end;
          }
          q += q_count;
        }
        s = s_stop;
      }
      r = r_stop;
    }
    p = p_stop;
  }
}

// Shared coordinates rotate both spin frames. Only an occupied-to-virtual
// move in a spin channel changes its density and the reference energy.
template <bool shared, LapackScalar T>
static double DistributedCollinearCCSDOrbitalDerivative(
    ExecutionContext& context,
    std::span<const DistributedWickInput<T>, 56> fields,
    const std::array<DistributedWickAdjoint<T>, 56>& gradients,
    std::array<std::size_t, 2> occupied_counts, std::size_t width,
    std::size_t spin, std::size_t occupied, std::size_t virtual_orbital,
    T direction, std::span<T> panels) {
  const auto tile_size = panels.size() / 4;
  using Key = std::array<std::size_t, 2>;
  std::array<std::optional<Key>, 4> keys;
  const auto read = [&]<std::size_t rank>(std::size_t base, std::size_t spins,
                                          std::array<std::size_t, rank> at,
                                          std::size_t lane) {
    std::size_t slot = base;
    std::array<std::size_t, rank> tile{};
    for (std::size_t axis = 0; axis < rank; ++axis) {
      const auto count = occupied_counts[(spins >> axis) & 1UZ];
      if (at[axis] >= count) {
        slot += 1UZ << axis;
        at[axis] -= count;
      }
      tile[axis] = at[axis] / width;
      at[axis] %= width;
    }
    const auto view = std::get<GlobalArrayView<const T, rank>>(fields[slot]);
    const auto& layout = view.Descriptor();
    const auto id = layout.TileId(tile);
    if (layout.IsLocal(id)) {
      const auto lease = view.LocalTile(id);
      const auto values = lease.View();
      return values.Read(values.Offset(at));
    }
    const auto shape = layout.TileShape(id);
    const auto storage = panels.subspan(lane * tile_size, ArrayProduct(shape));
    const Key key{slot, id};
    if (keys[lane] != key) {
      view.ReadTileInto(id, storage);
      keys[lane] = key;
    }
    const NDArray<const T, rank> values(storage, shape);
    return values.Read(values.Offset(at));
  };
  const auto rotated = [&]<std::size_t rank>(std::size_t base,
                                             std::size_t spins,
                                             std::array<std::size_t, rank> at) {
    T tangent{};
    for (std::size_t axis = 0; axis < rank; ++axis) {
      const auto index = at[axis];
      if ((!shared && ((spins >> axis) & 1UZ) != spin) ||
          (index != occupied && index != virtual_orbital)) {
        continue;
      }
      at[axis] = index == occupied ? virtual_orbital : occupied;
      const auto weight =
          index == occupied ? direction : -ArrayConjugate(direction);
      tangent += (axis % 2 == 0 ? ArrayConjugate(weight) : weight) *
                 read(base, spins, at, axis);
      at[axis] = index;
    }
    return tangent;
  };
  const auto opposite = ArrayConjugate(direction);
  const auto response = [&](std::size_t target_spin,
                            std::array<std::size_t, 2> at,
                            std::size_t source_spin) {
    const auto [p, q] = at;
    const auto i = occupied, a = virtual_orbital;
    if (target_spin == source_spin) {
      const auto base = 8 + 32 * source_spin, spins = 15 * source_spin;
      return direction * (read(base, spins, std::array{p, q, i, a}, 0) -
                          read(base, spins, std::array{p, a, i, q}, 2)) +
             opposite * (read(base, spins, std::array{p, q, a, i}, 1) -
                         read(base, spins, std::array{p, i, a, q}, 3));
    }
    // Mixed Coulomb is stored with the alpha pair first; pair exchange
    // does not conjugate complex spatial integrals.
    return direction * read(24, 12,
                            source_spin == 0 ? std::array{i, a, p, q}
                                             : std::array{p, q, i, a},
                            0) +
           opposite * read(24, 12,
                           source_spin == 0 ? std::array{a, i, p, q}
                                            : std::array{p, q, a, i},
                           1);
  };
  double local_value = 0;
  CollectivePhase(context, [&] {
    if (context.Rank() == 0) {
      const auto add = [&](std::size_t s) {
        local_value +=
            2. * std::real(opposite *
                           read(4 * s, 3 * s,
                                std::array{virtual_orbital, occupied}, 0));
      };
      if constexpr (shared) {
        for (std::size_t s = 0; s < occupied_counts.size(); ++s) {
          if (occupied < occupied_counts[s] &&
              virtual_orbital >= occupied_counts[s]) {
            add(s);
          }
        }
      } else {
        add(spin);
      }
    }
    for (std::size_t slot = 0; slot < gradients.size(); ++slot) {
      const auto [arity, mask, spins] = kUnrestrictedCCSDSlots[slot];
      (void)arity;
      std::visit(
          [&]<std::size_t rank>(GlobalArrayView<T, rank> view) {
            const auto& layout = view.Descriptor();
            for (std::size_t l = 0; l < layout.LocalTileCount(); ++l) {
              const auto id = layout.LocalTileId(l);
              const auto origin = layout.TileOrigin(id);
              const auto lease = view.LocalTile(id);
              const auto tile = lease.View();
              for (std::size_t p = 0; p < tile.Size(); ++p) {
                auto at = origin;
                auto offset = p;
                for (std::size_t axis = rank; axis-- > 0;) {
                  const auto s = (spins >> axis) & 1UZ;
                  at[axis] += offset % tile.shape()[axis] +
                              (((mask >> axis) & 1UZ) ? occupied_counts[s] : 0);
                  offset /= tile.shape()[axis];
                }
                auto tangent = rotated(slot - mask, spins, at);
                if constexpr (rank == 2) {
                  if constexpr (shared) {
                    for (std::size_t s = 0; s < occupied_counts.size(); ++s) {
                      if (occupied < occupied_counts[s] &&
                          virtual_orbital >= occupied_counts[s]) {
                        tangent += response(spins & 1UZ, at, s);
                      }
                    }
                  } else {
                    tangent += response(spins & 1UZ, at, spin);
                  }
                }
                local_value +=
                    std::real(ArrayConjugate(tile.Read(p)) * tangent);
              }
            }
          },
          gradients[slot]);
    }
    ArrayRequire(std::isfinite(local_value), ArrayErrorCode::kNumeric);
  });
  const auto derivative = context.Sum(local_value);
  ArrayRequire(std::isfinite(derivative), ArrayErrorCode::kNumeric);
  return derivative;
}

// Apply the two-spin Coulomb/exchange map to one rank's raw integral tiles.
// For the real inner product this map is its own transpose, including for
// complex orbitals. The caller owns the reduction of the partial potential.
template <LapackScalar T>
static void UnrestrictedCCSDPotentialLocal(
    std::span<const DistributedWickInput<T>, 56> fields,
    std::array<std::size_t, 2> occupied,
    const std::array<NDArray<const T, 2>, 2>& density,
    const std::array<NDArray<T, 2>, 2>& potential) {
  for (std::size_t group = 0; group < 3; ++group) {
    const auto left = std::size_t{group == 2};
    const auto right = std::size_t{group != 0};
    const auto d_left = density[left], d_right = density[right];
    auto v_left = potential[left], v_right = potential[right];
    for (std::size_t mask = 0; mask < 16; ++mask) {
      const auto view = std::get<1>(fields[8 + 16 * group + mask]);
      const auto& layout = view.Descriptor();
      for (std::size_t row = 0; row < layout.LocalTileCount(); ++row) {
        const auto id = layout.LocalTileId(row);
        auto origin = layout.TileOrigin(id);
        for (std::size_t axis = 0; axis < 4; ++axis) {
          if ((mask >> axis) & 1UZ) {
            origin[axis] += occupied[axis < 2 ? left : right];
          }
        }
        const auto lease = view.LocalTile(id);
        const auto tile = lease.View();
        const auto shape = tile.shape();
        for (std::size_t p = 0; p < shape[0]; ++p) {
          const auto pp = origin[0] + p;
          for (std::size_t q = 0; q < shape[1]; ++q) {
            const auto qq = origin[1] + q;
            T j{};
            const auto charge = d_left.At({qq, pp});
            for (std::size_t r = 0; r < shape[2]; ++r) {
              const auto rr = origin[2] + r;
              const auto exchange = left == right ? d_left.At({qq, rr}) : T{};
              for (std::size_t s = 0; s < shape[3]; ++s) {
                const auto ss = origin[3] + s;
                const auto g = tile.At({p, q, r, s});
                j += g * d_right.At({ss, rr});
                if (left != right) {
                  v_right.At({rr, ss}) += g * charge;
                } else {
                  v_left.At({pp, ss}) -= g * exchange;
                }
              }
            }
            v_left.At({pp, qq}) += j;
          }
        }
      }
    }
  }
}

template <bool shared, LapackScalar T>
static void DistributedCollinearCCSDOrbitalGradient(
    ExecutionContext& context,
    std::span<const DistributedWickInput<T>, 56> fields,
    const std::array<DistributedWickAdjoint<T>, 56>& bars, std::size_t width,
    const std::array<NDArray<T, 2>, 2>& output, std::span<T> packed,
    std::span<T> panel, std::span<T> matrix_work,
    const std::array<std::size_t, 2>& no,
    const std::array<std::size_t, 3>& domains = {}) {
  const auto local_tiles = [](auto view, auto&& visit) {
    const auto& layout = view.Descriptor();
    for (std::size_t i = 0; i < layout.LocalTileCount(); ++i) {
      const auto id = layout.LocalTileId(i);
      const auto lease = view.LocalTile(id);
      visit(layout.TileOrigin(id), lease.View());
    }
  };
  const auto with_tile = [&]<std::size_t rank>(
                             std::size_t slot,
                             const std::array<std::size_t, rank>& at,
                             auto&& use) {
    const auto view = std::get<GlobalArrayView<const T, rank>>(fields[slot]);
    const auto& layout = view.Descriptor();
    const auto id = layout.TileId(at);
    if (layout.IsLocal(id)) {
      const auto lease = view.LocalTile(id);
      use(lease.View());
    } else {
      const auto shape = layout.TileShape(id);
      const auto input = panel.first(ArrayProduct(shape));
      view.ReadTileInto(id, input);
      use(NDArray<const T, rank>(input, shape));
    }
  };
  std::array<NDArray<T, 2>, 2> fock_bars, potential;
  std::array<std::size_t, 2> active{};
  std::size_t square_sum = matrix_work.size() / 2, base = 0;
  for (std::size_t spin = 0; spin < output.size(); ++spin) {
    const auto n = active[spin] =
        shared ? output[0].shape()[0] : no[spin] + output[spin].shape()[1];
    const auto square = n * n;
    fock_bars[spin] = NDArray<T, 2>(matrix_work.subspan(base, square), {n, n});
    potential[spin] =
        NDArray<T, 2>(matrix_work.subspan(square_sum + base, square), {n, n});
    base += square;
  }
  std::ranges::fill(matrix_work, T{});
  CollectivePhase(context, [&] {
    for (std::size_t slot = 0; slot < 8; ++slot) {
      const auto [arity, mask, spins] = kUnrestrictedCCSDSlots[slot];
      (void)arity;
      const auto spin = spins & 1UZ;
      local_tiles(std::get<0>(bars[slot]), [&](auto origin, auto tile) {
        for (std::size_t axis = 0; axis < 2; ++axis) {
          if ((mask >> axis) & 1UZ) {
            origin[axis] += no[spin];
          }
        }
        for (std::size_t i = 0; i < tile.shape()[0]; ++i) {
          for (std::size_t j = 0; j < tile.shape()[1]; ++j) {
            fock_bars[spin].At({origin[0] + i, origin[1] + j}) =
                tile.At({i, j});
          }
        }
      });
    }
  });
  context.Sum(matrix_work.first(square_sum));
  CollectivePhase(context, [&] {
    std::ranges::fill(packed, T{});
    for (std::size_t s = 0; s < output.size(); ++s) {
      local_tiles(std::get<0>(fields[4 * s + 1]), [&](auto origin, auto fock) {
        for (std::size_t a = 0; a < fock.shape()[0]; ++a) {
          for (std::size_t i = 0; i < fock.shape()[1]; ++i) {
            const auto col = origin[0] + a + (shared ? no[s] : 0);
            output[shared ? 0 : s].At({origin[1] + i, col}) +=
                T{2} * fock.At({a, i});
          }
        }
      });
    }
    for (std::size_t slot = 0; slot < bars.size(); ++slot) {
      const auto [arity, mask, spins] = kUnrestrictedCCSDSlots[slot];
      (void)arity;
      std::visit(
          [&]<std::size_t rank>(GlobalArrayView<T, rank> view) {
            local_tiles(view, [&](auto origin, auto bar) {
              auto at = origin;
              for (auto& v : at) {
                v /= width;
              }
              for (std::size_t axis = 0; axis < rank; ++axis) {
                const auto spin = (spins >> axis) & 1UZ;
                auto gradient = output[shared ? 0 : spin];
                const auto flip = 1UZ << axis;
                const bool virtual_axis = (mask & flip) != 0;
                const auto extent = bar.shape()[axis];
                const auto stride = as<std::size_t>(bar.strides()[axis]);
                const auto blocks = bar.Size() / (extent * stride);
                const auto saved = at[axis];
                const auto sector = [&](std::size_t i) {
                  return i < domains[0]                ? 0UZ
                         : i < domains[0] + domains[1] ? 1UZ
                                                       : 2UZ;
                };
                const auto other_sector = [&](bool virtual_target) {
                  const auto target_size =
                      virtual_target ? active[spin] - no[spin] : no[spin];
                  const auto target_mask =
                      (mask & ~flip) | (virtual_target ? flip : 0);
                  for (std::size_t base = 0; base < target_size;
                       base += width) {
                    at[axis] = base / width;
                    with_tile(slot - mask + target_mask, at, [&](auto primal) {
                      const auto other = primal.shape()[axis];
                      for (std::size_t p = 0; p < extent; ++p) {
                        for (std::size_t q = 0; q < other; ++q) {
                          const auto here =
                              origin[axis] + p +
                              (shared && virtual_axis ? no[spin] : 0);
                          const auto away =
                              base + q +
                              (shared && virtual_target ? no[spin] : 0);
                          const bool reverse =
                              shared ? here > away : virtual_axis;
                          if constexpr (shared) {
                            if (sector(here) == sector(away)) {
                              continue;
                            }
                          }
                          T value{};
                          for (std::size_t block = 0; block < blocks; ++block) {
                            const auto* b =
                                bar.data() + (block * extent + p) * stride;
                            const auto* x =
                                primal.data() + (block * other + q) * stride;
                            for (std::size_t k = 0; k < stride; ++k) {
                              value += ArrayConjugate(b[k]) * x[k];
                            }
                          }
                          const bool bra = axis % 2 == 0;
                          if (bra == reverse) {
                            value = ArrayConjugate(value);
                          }
                          if (reverse) {
                            gradient.At({away, here}) -= value;
                          } else {
                            gradient.At({here, away}) += value;
                          }
                        }
                      }
                    });
                  }
                };
                other_sector(!virtual_axis);
                if constexpr (shared) {
                  other_sector(virtual_axis);
                }
                at[axis] = saved;
              }
            });
          },
          bars[slot]);
    }
    UnrestrictedCCSDPotentialLocal<T>(
        fields, no, {fock_bars[0].AsConst(), fock_bars[1].AsConst()},
        potential);
    for (std::size_t spin = 0; spin < output.size(); ++spin) {
      auto g = output[shared ? 0 : spin];
      const auto v = potential[spin].AsConst();
      for (std::size_t i = 0; i < no[spin]; ++i) {
        for (std::size_t a = no[spin]; a < active[spin]; ++a) {
          g.At({i, shared ? a : a - no[spin]}) +=
              v.At({a, i}) + ArrayConjugate(v.At({i, a}));
        }
      }
    }
  });
  context.Sum(packed);
  context.Require(
      std::ranges::all_of(packed, [](T x) { return SolverFinite(x); }),
      ArrayErrorCode::kNumeric);
}

template <LapackScalar T>
static void ZeroCCSDRepeatedDoubles(GlobalArrayView<T, 4> residual) {
  const auto& array = residual.Descriptor();
  for (std::size_t k = 0; k < array.LocalTileCount(); ++k) {
    const auto tile = array.LocalTileId(k);
    const auto coords = array.Coordinates(tile);
    const bool occupied = coords[0] == coords[1],
               virtuals = coords[2] == coords[3];
    if (!occupied && !virtuals) {
      continue;
    }
    const auto lease = residual.WriteLocalTile(tile);
    auto values = lease.View();
    const auto shape = values.shape();
    for (std::size_t i = 0; i < shape[0]; ++i) {
      for (std::size_t j = 0; j < shape[1]; ++j) {
        if (occupied && i == j) {
          const auto width = shape[2] * shape[3];
          std::ranges::fill(
              values.Storage().subspan((i * shape[1] + j) * width, width), T{});
        } else if (virtuals) {
          for (std::size_t a = 0; a < shape[2]; ++a) {
            values.At({i, j, a, a}) = T{};
          }
        }
      }
    }
  }
}

template <bool restricted, LapackScalar T>
static void ProjectCCSDDoubles(GlobalArrayView<const T, 4> source,
                               std::span<T> projected, std::span<T> panel) {
  constexpr auto permutations = [] {
    if constexpr (restricted) {
      return std::array{std::array{0, 1, 2, 3}, std::array{1, 0, 3, 2}};
    } else {
      return std::array{std::array{0, 1, 2, 3}, std::array{1, 0, 2, 3},
                        std::array{0, 1, 3, 2}, std::array{1, 0, 3, 2}};
    }
  }();
  constexpr auto coefficients = [] {
    if constexpr (restricted) {
      return std::array{.5, .5};
    } else {
      return std::array{.25, -.25, -.25, .25};
    }
  }();
  const auto& array = source.Descriptor();
  for (std::size_t i = 0; i < array.LocalTileCount(); ++i) {
    const auto tile = array.LocalTileId(i);
    const auto lease = source.LocalTile(tile);
    const auto local = lease.View();
    const auto offset =
        as<std::size_t>(local.data() - array.LocalStorage().data());
    const NDArray<T, 4> output(projected.subspan(offset, local.Size()),
                               array.TileShape(tile));
    const auto coords = array.Coordinates(tile);
    for (std::size_t p = 0; p < permutations.size(); ++p) {
      const auto order = permutations[p];
      const auto at = array.TileId({coords[order[0]], coords[order[1]],
                                    coords[order[2]], coords[order[3]]});
      auto block = panel.first(local.Size());
      source.ReadTileInto(at, block);
      const NDArray<const T, 4> values(block, array.TileShape(at));
      CopyInto(values.TransposeView(order), output, T(coefficients[p]),
               p ? T{1} : T{});
    }
  }
}

template <LapackScalar T, DistributedCCSDForm form>
class DistributedCCSDResult {
  static constexpr bool kRestricted = form == DistributedCCSDForm::kRestricted;
  using Energy =
      std::conditional_t<kRestricted, CompactRestrictedCCSDEnergyPlanRecipeData,
                         CompactCanonicalCCSDEnergyPlanRecipeData>;
  using SinglesRecipe =
      std::conditional_t<kRestricted,
                         CompactRestrictedCCSDSinglesPlanRecipeData,
                         CompactCanonicalCCSDSinglesPlanRecipeData>;
  using DoublesRecipe =
      std::conditional_t<kRestricted,
                         CompactRestrictedCCSDDoublesPlanRecipeData,
                         CompactCanonicalCCSDDoublesPlanRecipeData>;

 public:
  using Fields = std::array<DistributedWickInput<T>, 20>;
  using FieldAdjoints = std::array<DistributedWickAdjoint<T>, 20>;

  DistributedCCSDResult(const DistributedCCSDResult&) = delete;
  DistributedCCSDResult& operator=(const DistributedCCSDResult&) = delete;
  DistributedCCSDResult(DistributedCCSDResult&&) = default;
  DistributedCCSDResult& operator=(DistributedCCSDResult&&) = delete;
  ~DistributedCCSDResult() = default;

  GlobalArrayView<const T, 2> Singles() const& {
    return singles_.Handle();
  }
  GlobalArrayView<const T, 2> Singles() const&& = delete;
  GlobalArrayView<const T, 4> Doubles() const& {
    return doubles_.Handle();
  }
  GlobalArrayView<const T, 4> Doubles() const&& = delete;
  GlobalArrayView<const T, 2> LambdaSingles() const& {
    ArrayRequire(left_.has_value(), ArrayErrorCode::kLayout);
    return left_->singles.Handle();
  }
  GlobalArrayView<const T, 2> LambdaSingles() const&& = delete;
  GlobalArrayView<const T, 4> LambdaDoubles() const& {
    ArrayRequire(left_.has_value(), ArrayErrorCode::kLayout);
    return left_->doubles.Handle();
  }
  GlobalArrayView<const T, 4> LambdaDoubles() const&& = delete;
  std::size_t LocalBytes() const {
    return ArraySizeAdd(ArraySizeAdd(amplitudes_.Bytes(),
                                     ArraySizeAdd(singles_.MetadataBytes(),
                                                  doubles_.MetadataBytes())),
                        left_ ? left_->bytes : 0);
  }
  const CCSDReport& Report() const& {
    return report_;
  }
  const CCSDReport& Report() const&& = delete;
  bool Converged() const {
    return report_.converged;
  }
  T CorrelationEnergy() const {
    if constexpr (std::is_arithmetic_v<T>) {
      return as<T>(report_.correlation_energy);
    } else {
      return T(report_.correlation_energy, report_.imaginary_energy);
    }
  }
  T TotalEnergy() const {
    return T(report_.reference_energy) + CorrelationEnergy();
  }

  // Adds the derivative of the converged correlation energy to selected field
  // adjoints. The caller publishes bound adjoints for writes on multiple ranks.
  SolverReport AdjointInto(Allocator allocator, const Fields& fields,
                           const FieldAdjoints& gradients,
                           const LinearSolverOptions& options = {},
                           double primal_tolerance = 1e-8,
                           std::size_t byte_limit = kMaxAllocation,
                           EinsumExecutionPolicy execution = {}) const;

  // Field slots 0..19 use the selected generated recipe order. The caller
  // publishes distributed Hamiltonian fields and keeps them immutable here.
  // Context and allocator must outlive the result. byte_limit is additional
  // controlled capacity for result, descriptors, equation plans and solver.
  static DistributedCCSDResult Run(ExecutionContext& context,
                                   Allocator allocator, const Fields& fields,
                                   std::span<const double> occupied,
                                   std::span<const double> virtuals,
                                   const CCSDOptions& options = {},
                                   std::size_t byte_limit = kMaxAllocation,
                                   EinsumExecutionPolicy execution = {}) {
    return RunImpl(context, allocator, fields, occupied, virtuals, options,
                   byte_limit, execution, nullptr);
  }

#if defined(AUTOQC_USE_HDF5)
  // Include cc/checkpoint.hpp. Reference identity encodes the caller's ordered
  // orbital frames and numerical revision.
  static std::pair<DistributedCCSDResult, ScratchPath> RunAndSaveCheckpoint(
      ScratchSession& session, Allocator allocator, const Fields& fields,
      std::span<const double> occupied, std::span<const double> virtuals,
      const std::array<std::uint64_t, 4>& reference_identity,
      std::string_view name, std::uint64_t generation,
      const CCSDOptions& options = {}, std::size_t byte_limit = kMaxAllocation,
      EinsumExecutionPolicy execution = {});
  static DistributedCCSDResult RunFromCheckpoint(
      ExecutionContext& context, Allocator allocator, const Fields& fields,
      std::span<const double> occupied, std::span<const double> virtuals,
      const std::array<std::uint64_t, 4>& reference_identity,
      std::string_view path, std::uint64_t generation = 0,
      const CCSDOptions& options = {}, std::size_t byte_limit = kMaxAllocation,
      EinsumExecutionPolicy execution = {});
#endif

 private:
  template <class>
  friend class CCSDMethod;
  template <class, CCSinglesPolicy, class>
  friend class OOCCSDMethod;

  template <std::size_t rank>
  static GlobalArraySpec<rank> ModelSpec(GlobalArrayView<const T, rank> model) {
    const auto& array = model.Descriptor();
    GlobalArraySpec<rank> value{.shape = array.Shape(),
                                .distribution = array.Distribution()};
    for (std::size_t axis = 0; axis < rank; ++axis) {
      value.boundaries[axis] = array.Boundaries(axis);
    }
    return value;
  }

  struct LeftState {
    LeftState(ExecutionContext& context, Allocator allocator,
              const GlobalArraySpec<2>& s, const GlobalArraySpec<4>& d,
              const TensorMemoryPlan<T, 2>& layout, Buffer<T> values,
              std::size_t local_bytes)
        : values(std::move(values)),
          singles(context, allocator, s, layout.Bind(this->values.Span(), 0)),
          doubles(context, allocator, d, layout.Bind(this->values.Span(), 1)),
          bytes(local_bytes) {}

    Buffer<T> values;
    GlobalArray<T, 2> singles;
    GlobalArray<T, 4> doubles;
    std::size_t bytes;
  };

  void PrepareLeft(Allocator allocator, std::size_t limit) {
    auto& context = Singles().Descriptor().Context();
    const auto s = ModelSpec(Singles());
    const auto d = ModelSpec(Doubles());
    TensorMemoryPlan<T, 2> layout;
    Buffer<T> values;
    std::size_t bytes = 0;
    context.Validate([&] {
      const auto a = GlobalArray<T, 2>::Query(context, s);
      const auto b = GlobalArray<T, 4>::Query(context, d);
      layout.Add(std::array{a.elements}, a.alignment);
      layout.Add(std::array{b.elements}, b.alignment);
      bytes = ArraySizeAdd(layout.Bytes(),
                           ArraySizeAdd(a.metadata_bytes, b.metadata_bytes));
      ArrayRequire(bytes <= limit && !left_, ArrayErrorCode::kWorkspace);
      values = Allocate(layout, allocator);
    });
    left_.emplace(context, allocator, s, d, layout, std::move(values), bytes);
  }

  bool WithinRootStep(const DistributedCCSDResult& previous,
                      double radius) const {
    auto& context = Singles().Descriptor().Context();
    std::array<double, 2> norms{};
    context.Validate([&] {
      const auto accumulate = [&](T current, T prior, double weight) {
        norms[0] = std::hypot(norms[0], weight * std::abs(current - prior));
        norms[1] = std::hypot(norms[1], weight * std::abs(prior));
      };
      const auto measure = [&](auto output, auto start, double weight) {
        GlobalArrayMatchLayout(output, start);
        const auto a = output.Descriptor().LocalStorage();
        const auto b = start.Descriptor().LocalStorage();
        for (std::size_t k = 0; k < a.size(); ++k) {
          accumulate(a[k], b[k], weight);
        }
      };
      measure(Singles(), previous.Singles(), 1.);
      if constexpr (kRestricted) {
        const auto current = Doubles(), prior = previous.Doubles();
        GlobalArrayMatchLayout(current, prior);
        const auto& layout = current.Descriptor();
        for (std::size_t k = 0; k < layout.LocalTileCount(); ++k) {
          const auto id = layout.LocalTileId(k);
          const auto [i0, j0, a0, b0] = layout.TileOrigin(id);
          const auto x = current.LocalTile(id), y = prior.LocalTile(id);
          const auto left = x.View(), right = y.View();
          const auto shape = left.shape();
          for (std::size_t i = 0; i < shape[0]; ++i) {
            for (std::size_t j = 0; j < shape[1]; ++j) {
              for (std::size_t a = 0; a < shape[2]; ++a) {
                for (std::size_t b = 0; b < shape[3]; ++b) {
                  // Joint exchange has one independent coordinate per pair.
                  if (std::pair{i0 + i, a0 + a} >= std::pair{j0 + j, b0 + b}) {
                    accumulate(left.At({i, j, a, b}), right.At({i, j, a, b}),
                               1.);
                  }
                }
              }
            }
          }
        }
      } else {
        // Each independent doubles coordinate has four signed entries.
        measure(Doubles(), previous.Doubles(), .5);
      }
      ArrayRequire(std::isfinite(norms[0]) && std::isfinite(norms[1]),
                   ArrayErrorCode::kNumeric);
    });
    const auto scale = context.Max(std::max({1., norms[0], norms[1]}));
    for (auto& norm : norms) {
      norm /= scale;
      norm *= norm;
    }
    context.Sum(std::span(norms));
    return std::sqrt(norms[0]) <=
           radius * std::max(1. / scale, std::sqrt(norms[1]));
  }

  SolverReport AdjointIntoImpl(Allocator allocator, const Fields& fields,
                               const FieldAdjoints& gradients,
                               const LinearSolverOptions& options,
                               double primal_tolerance, std::size_t byte_limit,
                               EinsumExecutionPolicy execution,
                               std::span<T> retained, bool keep_left,
                               const DistributedCCSDResult* previous) const;

  struct RestartFromResult {
    const DistributedCCSDResult& previous;
    void operator()(GlobalArrayView<T, 2> t1, GlobalArrayView<T, 4> t2,
                    BudgetAllocator<>&) const {
      auto& context = t1.Descriptor().Context();
      Copy(context, previous.Singles(), t1);
      Copy(context, previous.Doubles(), t2);
    }
  };
#if defined(AUTOQC_USE_HDF5)
  enum class CheckpointBinding : std::uint8_t { kFields, kMolecule };
  static std::pair<DistributedCCSDResult, ScratchPath> RunAndSaveCheckpointImpl(
      CheckpointBinding binding, ScratchSession& session, Allocator allocator,
      const Fields& fields, std::span<const double> occupied,
      std::span<const double> virtuals,
      const std::array<std::uint64_t, 4>& reference_identity,
      std::string_view name, std::uint64_t generation,
      const CCSDOptions& options, std::size_t byte_limit,
      EinsumExecutionPolicy execution);
  static DistributedCCSDResult RunFromCheckpointImpl(
      CheckpointBinding binding, ExecutionContext& context, Allocator allocator,
      const Fields& fields, std::span<const double> occupied,
      std::span<const double> virtuals,
      const std::array<std::uint64_t, 4>& reference_identity,
      std::string_view path, std::uint64_t generation,
      const CCSDOptions& options, std::size_t byte_limit,
      EinsumExecutionPolicy execution);
#endif
  static void MatchSolveOptions(ExecutionContext& context, std::size_t no,
                                std::size_t nv, const CCSDOptions& options,
                                EinsumExecutionPolicy execution,
                                bool restoring) {
    context.MatchWords(std::array<std::uint64_t, 16>{
        0x43435344534f4c56ULL + std::to_underlying(form), no, nv,
        options.max_iterations,
        std::bit_cast<std::uint64_t>(options.energy_tolerance),
        std::bit_cast<std::uint64_t>(options.residual_tolerance),
        options.mixing.history, options.mixing.minimum_history,
        std::bit_cast<std::uint64_t>(options.mixing.damping),
        std::bit_cast<std::uint64_t>(options.mixing.rank_cutoff),
        std::bit_cast<std::uint64_t>(options.mixing.coefficient_limit),
        as<std::uint64_t>(execution.max_threads),
        as<std::uint64_t>(execution.threading),
        as<std::uint64_t>(options.mixing.execution.max_threads),
        options.mixing.profile, restoring});
  }

  template <class Restart>
  static DistributedCCSDResult RunImpl(
      ExecutionContext& context, Allocator allocator, const Fields& fields,
      std::span<const double> occupied, std::span<const double> virtuals,
      const CCSDOptions& options, std::size_t byte_limit,
      EinsumExecutionPolicy execution, Restart restart,
      [[maybe_unused]] std::size_t factored_width = 0,
      [[maybe_unused]] bool require_factored = false) {
    constexpr bool restoring = !std::same_as<Restart, std::nullptr_t>;
    const auto no = occupied.size(), nv = virtuals.size();
    const auto limit = std::min(byte_limit, context.MemoryLimit());
    GlobalArraySpec<2> singles{.shape = {no, nv}};
    GlobalArraySpec<4> doubles{.shape = {no, no, nv, nv}};
    TensorMemoryPlan<T, 2> layout;
    std::size_t bytes = 0, panel_elements = 0;
    context.Validate([&] {
      options.Validate();
      ArrayRequire(no && nv, ArrayErrorCode::kShape);
      ArrayRequire(
          execution.max_threads <= context.ThreadLimit() &&
              SolverThreads(options.mixing.execution) <= context.ThreadLimit(),
          ArrayErrorCode::kThread);
      ArrayRequire(context.Size() == 1 ||
                       context.Policy().transfer_bytes >= sizeof(std::int64_t),
                   ArrayErrorCode::kWorkspace);
      for (const auto space : {occupied, virtuals}) {
        for (const auto value : space) {
          ArrayRequire(std::isfinite(value), ArrayErrorCode::kNumeric);
        }
      }
      for (auto i = 0UZ; i < fields.size(); ++i) {
        if (kRestricted && require_factored && !CCSDFieldLayout::kS8Inputs[i]) {
          continue;
        }
        const auto& slot = fields[i];
        std::visit(
            [&](auto view) {
              const auto& source = view.Descriptor();
              ArrayRequire(&source.Context() == &context &&
                               source.State() == GlobalArrayState::kComplete,
                           ArrayErrorCode::kLayout);
              ArrayRequire(context.Size() == 1 || source.RemoteAccessOpen() ||
                               source.Distribution() ==
                                   GlobalArrayDistribution::kReplicated,
                           ArrayErrorCode::kBackend);
            },
            slot);
      }
      const auto width = [&](std::size_t slot, std::size_t extent) {
        const auto* view =
            std::get_if<GlobalArrayView<const T, 2>>(&fields[slot]);
        ArrayRequire(view && view->shape()[0] == extent,
                     ArrayErrorCode::kShape);
        return view->Descriptor().Boundaries(0)[1];
      };
      const auto o = width(0, no), v = width(3, nv);
      singles.tile_shape = {o, v};
      doubles.tile_shape = {o, o, v, v};
      const auto s = GlobalArray<T, 2>::Query(context, singles);
      const auto d = GlobalArray<T, 4>::Query(context, doubles);
      layout.Add(std::array{s.elements}, s.alignment);
      layout.Add(std::array{d.elements}, d.alignment);
      bytes = ArraySizeAdd(layout.Bytes(),
                           ArraySizeAdd(s.metadata_bytes, d.metadata_bytes));
      panel_elements = ArrayProduct(doubles.tile_shape);
      ArrayRequire(bytes <= limit, ArrayErrorCode::kWorkspace);
    });
    MatchSolveOptions(context, no, nv, options, execution, restoring);
    for (const auto space : {occupied, virtuals}) {
      std::array<std::uint64_t, 32> words{};
      for (std::size_t first = 0; first < space.size(); first += words.size()) {
        const auto count = std::min(words.size(), space.size() - first);
        for (std::size_t i = 0; i < count; ++i) {
          words[i] = std::bit_cast<std::uint64_t>(space[first + i]);
        }
        context.MatchWords(std::span(words).first(count));
      }
    }
    Buffer<T> amplitudes;
    context.Validate([&] { amplitudes = Allocate(layout, allocator); });
    DistributedCCSDResult result(context, allocator, singles, doubles, layout,
                                 std::move(amplitudes));
    result.report_.occupied = no;
    result.report_.virtuals = nv;
    BudgetAllocator scratch(allocator, limit - bytes);
    const auto a = scratch.GetAllocator();
    const auto state = result.amplitudes_.Span();
    const auto t1 = result.singles_.Handle();
    const auto t2 = result.doubles_.Handle();
    if constexpr (restoring) {
      restart(t1, t2, scratch);
    }
    using Space = GlobalArraySolverSpace<T, double>;
    const auto space =
        Space::Prepare(context, layout.offsets[1] - layout.counts[0],
                       t1.AsConst(), t2.AsConst());

    Buffer<T> residual, candidate;
    Buffer<double> gaps;
    context.Validate([&] {
      residual = Allocate(layout, a);
      candidate = AllocateSolverBuffer<T>(a, layout.elements);
      gaps = AllocateSolverBuffer<double>(a, layout.elements);
    });
    GlobalArray<T, 2> r1(context, a, singles, layout.Bind(residual.Span(), 0));
    GlobalArray<T, 4> r2(context, a, doubles, layout.Bind(residual.Span(), 1));
    std::array<DistributedWickInput<T>, 22> bindings;
    std::ranges::copy(fields, bindings.begin());
    bindings[20] = t1.AsConst();
    bindings[21] = t2.AsConst();
    using Mixing = MixingWorkspace<Space, Space>;
    std::optional<MixingWorkspacePlan<Space, Space>> mixing_plan;
    Buffer<std::byte> history;
    std::optional<Mixing> mixing;
    context.Validate([&] {
      mixing_plan.emplace(DIISWorkspace(space, space, options.mixing,
                                        scratch.AvailableBytes()));
      auto memory = mixing_plan->Allocate(a);
      ArrayRequire(bool(memory), ArrayErrorCode::kWorkspace);
      history = std::move(memory).Value();
      mixing.emplace(*mixing_plan, space, space, history.Span());
    });
    CollectivePhase(context, [&] {
      const auto padding = layout.offsets[1] - layout.counts[0];
      std::ranges::fill(state.subspan(layout.counts[0], padding), T{});
      std::ranges::fill(residual.Span().subspan(layout.counts[0], padding),
                        T{});
      std::ranges::fill(gaps.Span().subspan(layout.counts[0], padding), 1.);
      Buffer<T> panel;
      if constexpr (!restoring) {
        panel = AllocateSolverBuffer<T>(a, panel_elements);
      }
      Initialize<restoring>(
          t1, std::get<GlobalArrayView<const T, 2>>(fields[1]), state,
          gaps.Span(), panel.Span(), occupied, virtuals);
      Initialize<restoring>(
          t2,
          std::get<GlobalArrayView<const T, 4>>(fields[kRestricted ? 9 : 7]),
          state, gaps.Span(), panel.Span(), occupied, virtuals);
    });
    const auto solve = [&](auto&& evaluate) {
      const auto allocations = scratch.Stats().allocations;
      CCSDIterateInto<T>(state, residual.Span(), candidate.Span(), gaps.Span(),
                         options, options.mixing, *mixing, result.report_,
                         evaluate);
      result.report_.hot_controlled_allocations =
          scratch.Stats().allocations - allocations;
    };
    const auto account_peak = [&] {
      result.report_.controlled_peak_upper_bound_bytes =
          ArraySizeAdd(bytes, scratch.Stats().peak_bytes);
    };
#if defined(AUTOQC_USE_MPI)
    if constexpr ((!kRestricted || std::same_as<T, double>) && !restoring) {
      if (factored_width && context.Size() > 1) {
        using Data =
            std::conditional_t<kRestricted, RestrictedCCSDS8ContractionData,
                               CanonicalCCSDFactoredContractionData>;
        using Program = DistributedWickValueProgram<Data, 20, T>;
        typename Program::Shapes shapes{};
        context.Validate([&] {
          for (std::size_t i = 0; i < shapes.size(); ++i) {
            shapes[i] = std::visit([](const auto view) { return view.shape(); },
                                   bindings[Data::bindings[i]]);
          }
        });
        std::optional<Program> program;
        try {
          program.emplace(context, a, shapes, factored_width,
                          scratch.AvailableBytes(), execution);
        } catch (const ArrayError& error) {
          if (require_factored || error.Code() != ArrayErrorCode::kWorkspace) {
            throw;
          }
        }
        if (program) {
          CollectivePhase(context, [&] { program->Load(bindings, false); });
          program->Open();
          try {
            solve([&] {
              CollectivePhase(context, [&] { program->Load(bindings, true); });
              program->Evaluate();
              CollectivePhase(context, [&] {
                program->Store(1, r1.Handle());
                program->Store(2, r2.Handle());
                if constexpr (!kRestricted) {
                  ZeroCCSDRepeatedDoubles(r2.Handle());
                }
              });
              return program->Energy();
            });
          } catch (...) {
            program->Close();
            throw;
          }
          program->Close();
          account_peak();
          return result;
        }
      }
    }
#endif
    DistributedWickEquationPlan<T, Energy> e(
        context, a, bindings, scratch.AvailableBytes(), execution);
    DistributedWickEquationPlan<T, SinglesRecipe> s(
        context, a, bindings, scratch.AvailableBytes(), execution);
    DistributedWickEquationPlan<T, DoublesRecipe> d(
        context, a, bindings, scratch.AvailableBytes(), execution);
    const auto immutable = kRestricted || context.NodeSize() < context.Size()
                               ? fields.size()
                               : 0UZ;
    d.PrepareRemotePanelCache(scratch.AvailableBytes(), immutable);
    s.PrepareRemotePanelCache(scratch.AvailableBytes(), immutable);
    e.PrepareRemotePanelCache(scratch.AvailableBytes(), immutable);
    WithEpochs(
        context,
        [&] {
          bool first = true;
          solve([&] {
            if (!std::exchange(first, false) && context.Size() > 1) {
              t1.Sync();
              t2.Sync();
            }
            const auto energy = e.Value();
            s.ResidualInto(r1.Handle());
            d.ResidualInto(r2.Handle());
            if constexpr (!kRestricted) {
              CollectivePhase(context,
                              [&] { ZeroCCSDRepeatedDoubles(r2.Handle()); });
            }
            return energy;
          });
        },
        t1, t2);
    account_peak();
    return result;
  }

  template <class F, class... Views>
  static void WithEpochs(ExecutionContext& context, F&& work, Views... views) {
    const auto close_one = [](auto view) {
      if (view.Descriptor().RemoteAccessOpen()) {
        view.CloseRemoteAccess();
      }
    };
    try {
      if (context.Size() > 1) {
        (views.OpenRemoteAccess(), ...);
      }
      work();
    } catch (...) {
      (close_one(views), ...);
      throw;
    }
    (close_one(views), ...);
  }

  DistributedCCSDResult(ExecutionContext& context, Allocator allocator,
                        const GlobalArraySpec<2>& singles,
                        const GlobalArraySpec<4>& doubles,
                        const TensorMemoryPlan<T, 2>& layout,
                        Buffer<T> amplitudes)
      : amplitudes_(std::move(amplitudes)),
        singles_(context, allocator, singles,
                 layout.Bind(amplitudes_.Span(), 0)),
        doubles_(context, allocator, doubles,
                 layout.Bind(amplitudes_.Span(), 1)) {}

  static Buffer<T> Allocate(const TensorMemoryPlan<T, 2>& layout,
                            Allocator allocator) {
    auto result = layout.Allocate(allocator);
    ArrayRequire(bool(result), ArrayErrorCode::kWorkspace);
    return std::move(result).Value();
  }

  template <bool restoring, std::size_t rank>
  static void Initialize(GlobalArrayView<T, rank> output,
                         GlobalArrayView<const T, rank> source,
                         std::span<T> amplitudes, std::span<double> gaps,
                         std::span<T> panel, std::span<const double> occupied,
                         std::span<const double> virtuals) {
    const auto& target = output.Descriptor();
    const auto& input = source.Descriptor();
    constexpr auto half = rank / 2;
    const auto to_source = [](std::array<std::size_t, rank> indices) {
      if constexpr (rank == 4 && kRestricted) {
        // RCCSD uses (ai|bj); the generalized equation uses <ab||ij>.
        return std::array{indices[2], indices[0], indices[3], indices[1]};
      } else {
        std::rotate(indices.begin(), indices.begin() + half, indices.end());
        return indices;
      }
    };
    ForLocalCCSDTiles(output, [&](std::size_t tile, auto values) {
      const auto origin = target.TileOrigin(tile);
      NDArray<const T, rank> integrals;
      if constexpr (!restoring) {
        const auto from = input.TileId(to_source(target.Coordinates(tile)));
        const auto buffer = panel.first(values.Size());
        source.ReadTileInto(from, buffer);
        integrals = NDArray<const T, rank>(buffer, input.TileShape(from));
      }
      const auto start = as<std::size_t>(values.data() - amplitudes.data());
      for (std::size_t p = 0; p < values.Size(); ++p) {
        std::array<std::size_t, rank> index{};
        auto entry = p;
        for (std::size_t axis = rank; axis-- > 0;) {
          index[axis] = entry % values.shape()[axis];
          entry /= values.shape()[axis];
        }
        if constexpr (rank == 4 && !kRestricted) {
          if (origin[0] + index[0] == origin[1] + index[1] ||
              origin[2] + index[2] == origin[3] + index[3]) {
            if constexpr (restoring) {
              ArrayRequire(values.Storage()[p] == T{}, ArrayErrorCode::kLayout);
            } else {
              values.Storage()[p] = T{};
            }
            gaps[start + p] = 1;
            continue;
          }
        }
        double gap = 0;
        for (std::size_t axis = 0; axis < half; ++axis) {
          gap += virtuals[origin[half + axis] + index[half + axis]] -
                 occupied[origin[axis] + index[axis]];
        }
        ArrayRequire(std::isfinite(gap) && gap != 0, ArrayErrorCode::kNumeric);
        gaps[start + p] = gap;
        if constexpr (!restoring) {
          values.Storage()[p] =
              -integrals.Read(integrals.Offset(to_source(index))) / gap;
        }
      }
    });
  }

  std::shared_ptr<const MoleOwner> owner_;
  Buffer<T> amplitudes_;
  GlobalArray<T, 2> singles_;
  GlobalArray<T, 4> doubles_;
  std::optional<LeftState> left_;
  CCSDReport report_;
};

template <LapackScalar T, DistributedCCSDForm form>
SolverReport DistributedCCSDResult<T, form>::AdjointInto(
    Allocator allocator, const Fields& fields, const FieldAdjoints& gradients,
    const LinearSolverOptions& options, double primal_tolerance,
    std::size_t byte_limit, EinsumExecutionPolicy execution) const {
  return AdjointIntoImpl(allocator, fields, gradients, options,
                         primal_tolerance, byte_limit, execution, {}, false,
                         nullptr);
}

template <LapackScalar T, DistributedCCSDForm form>
SolverReport DistributedCCSDResult<T, form>::AdjointIntoImpl(
    Allocator allocator, const Fields& fields, const FieldAdjoints& gradients,
    const LinearSolverOptions& options, double primal_tolerance,
    std::size_t byte_limit, EinsumExecutionPolicy execution,
    std::span<T> retained, bool keep_left,
    const DistributedCCSDResult* previous) const {
  const auto t1 = Singles();
  const auto t2 = Doubles();
  auto& context = t1.Descriptor().Context();
  const auto singles = ModelSpec(t1);
  const auto doubles = ModelSpec(t2);
  BudgetAllocator scratch(allocator,
                          std::min(byte_limit, context.MemoryLimit()));
  const auto a = scratch.GetAllocator();
  TensorMemoryPlan<T, 2> layout;
  Buffer<T> seed, adjoints, rhs, lambda, panel;
  context.Validate([&] {
    options.Validate();
    ArrayRequire(std::isfinite(primal_tolerance) && primal_tolerance > 0,
                 ArrayErrorCode::kNumeric);
    ArrayRequire(SolverThreads(options.execution) <= context.ThreadLimit(),
                 ArrayErrorCode::kThread);
    ArrayRequire(!t1.Descriptor().RemoteAccessOpen() &&
                     !t2.Descriptor().RemoteAccessOpen(),
                 ArrayErrorCode::kLayout);
    layout.Add(std::array{t1.Descriptor().LocalStorage().size()});
    layout.Add(std::array{t2.Descriptor().LocalStorage().size()});
    std::array<std::size_t, 4> width{};
    for (std::size_t i = 0; i < width.size(); ++i) {
      width[i] = doubles.boundaries[i][1];
    }
    seed = Allocate(layout, a);
    adjoints = Allocate(layout, a);
    rhs = AllocateSolverBuffer<T>(a, layout.elements);
    if (keep_left) {
      ArrayRequire(retained.size() == layout.elements, ArrayErrorCode::kShape);
      if (previous) {
        ArrayRequire(previous->left_.has_value() &&
                         previous->left_->values.Size() == retained.size(),
                     ArrayErrorCode::kLayout);
      }
    } else {
      lambda = AllocateSolverBuffer<T>(a, layout.elements);
      retained = lambda.Span();
    }
    panel = AllocateSolverBuffer<T>(a, ArrayProduct(width));
  });
  context.MatchWords(std::array<std::uint64_t, 4>{
      0x4343534441444a54ULL, t1.Descriptor().Identity(),
      t2.Descriptor().Identity(),
      std::bit_cast<std::uint64_t>(primal_tolerance)});
  using Space = GlobalArraySolverSpace<T, double>;
  const auto space =
      Space::Prepare(context, layout.offsets[1] - layout.counts[0], t1, t2);
  GlobalArray<T, 2> r1(context, a, singles, layout.Bind(seed.Span(), 0));
  GlobalArray<T, 4> r2(context, a, doubles, layout.Bind(seed.Span(), 1));
  GlobalArray<T, 2> b1(context, a, singles, layout.Bind(adjoints.Span(), 0));
  GlobalArray<T, 4> b2(context, a, doubles, layout.Bind(adjoints.Span(), 1));
  std::array<DistributedWickInput<T>, 22> bindings;
  std::ranges::copy(fields, bindings.begin());
  bindings[20] = t1;
  bindings[21] = t2;
  std::array<DistributedWickAdjoint<T>, 22> amplitude_bars{}, field_bars{};
  amplitude_bars[20] = b1.Handle();
  amplitude_bars[21] = b2.Handle();
  std::ranges::copy(gradients, field_bars.begin());
  DistributedWickEquationPlan<T, Energy, true> e(
      context, a, bindings, scratch.AvailableBytes(), execution);
  DistributedWickEquationPlan<T, SinglesRecipe, true> s(
      context, a, bindings, scratch.AvailableBytes(), execution);
  DistributedWickEquationPlan<T, DoublesRecipe, true> d(
      context, a, bindings, scratch.AvailableBytes(), execution);
  e.ValidateAdjoints(field_bars);

  std::optional<SolverWorkspacePlan<Space>> plan;
  Buffer<std::byte> backing;
  std::optional<SolverWorkspace<Space>> krylov;
  context.Validate([&] {
    plan.emplace(GmresWorkspace(space, options, scratch.AvailableBytes()));
    auto memory = plan->Allocate(a);
    ArrayRequire(bool(memory), ArrayErrorCode::kWorkspace);
    backing = std::move(memory).Value();
    krylov.emplace(*plan, space, backing.Span());
  });
  d.PrepareCotangentBuffer(scratch.AvailableBytes());
  s.PrepareCotangentBuffer(scratch.AvailableBytes());
  e.PrepareCotangentBuffer(scratch.AvailableBytes());
  const auto immutable =
      context.NodeSize() < context.Size() ? bindings.size() : 0UZ;
  d.PrepareRemotePanelCache(scratch.AvailableBytes(), immutable);
  s.PrepareRemotePanelCache(scratch.AvailableBytes(), immutable);
  e.PrepareRemotePanelCache(scratch.AvailableBytes(), immutable);
  const auto vector = [](auto values) {
    return NDArray<typename decltype(values)::element_type, 1>(values,
                                                               {values.size()});
  };
  const auto clear_bars = [&] {
    std::ranges::fill(adjoints.Span(), T{});
    if (context.Size() > 1) {
      b1.Handle().Sync();
      b2.Handle().Sync();
    }
  };
  const auto project = [&](std::span<T> out) {
    std::ranges::copy(adjoints.Span().first(layout.offsets[1]), out.begin());
    CollectivePhase(context, [&] {
      // Krylov columns need only scalar alignment. Only GA backing uses Bind.
      ProjectCCSDDoubles<kRestricted>(
          b2.Handle().AsConst(),
          out.subspan(layout.offsets[1], layout.counts[1]), panel.Span());
    });
  };
  const auto pull_residual = [&](const auto& bars) {
    s.ResidualVjpInto(r1.Handle().AsConst(), bars);
    d.ResidualVjpInto(r2.Handle().AsConst(), bars);
  };
  SolverReport report;
  report.output_valid = false;
  WithEpochs(
      context,
      [&] {
        std::ranges::fill(seed.Span(), T{});
        const auto energy = e.Value();
        s.ResidualInto(r1.Handle());
        d.ResidualInto(r2.Handle());
        if constexpr (!kRestricted) {
          CollectivePhase(context,
                          [&] { ZeroCCSDRepeatedDoubles(r2.Handle()); });
        }
        const auto residual = space.Norm(vector(seed.Span()));
        if (!SolverFinite(energy) || !std::isfinite(residual)) {
          report.status = SolverStatus::kNonfinite;
          return;
        }
        if (residual > primal_tolerance) {
          report.status = SolverStatus::kInvalidAssumption;
          return;
        }
        clear_bars();
        e.ValueVjpInto(T{1}, amplitude_bars);
        project(rhs.Span());
        space.Scale(-1., vector(rhs.Span()));
        if (previous) {
          std::ranges::copy(previous->left_->values.Span(), retained.begin());
        } else {
          std::ranges::fill(retained, T{});
        }
        // The projected rhs and a zero initial iterate keep real-linear Krylov
        // combinations in the physical doubles subspace.
        const auto action = [&](auto x, auto y) {
          PackRangeInto(x, 0, seed.Span());
          clear_bars();
          pull_residual(amplitude_bars);
          project(std::span(y.data(), y.Size()));
        };
        report = GlobalArrayFgmresInto(space, action, IdentityPreconditioner{},
                                       vector(std::span<const T>(rhs.Span())),
                                       vector(retained), options, *krylov);
        report.output_valid = false;
        if (report.status != SolverStatus::kConverged ||
            !report.final_verified) {
          return;
        }
        std::ranges::copy(retained, seed.Span().begin());
        e.ValueVjpInto(T{1}, field_bars);
        pull_residual(field_bars);
        bool finite = true;
        for (const auto& slot : gradients) {
          std::visit(
              [&](auto view) {
                if (view.IsBound()) {
                  finite &=
                      std::ranges::all_of(view.Descriptor().LocalStorage(),
                                          [](T x) { return SolverFinite(x); });
                }
              },
              slot);
        }
        report.output_valid = context.MaxCount(!finite) == 0;
        if (!report.output_valid) {
          report.status = SolverStatus::kNonfinite;
        }
      },
      t1, t2, b1.Handle(), b2.Handle());
  report.backing_bytes = scratch.Stats().peak_bytes;
  return report;
}

}  // namespace autoqc

#endif  // AUTOQC_CC_DISTRIBUTED_CCSD_HPP
