#ifndef AUTOQC_SCF_ATOMIC_FOCK_HPP
#define AUTOQC_SCF_ATOMIC_FOCK_HPP

#include <algorithm>
#include <array>
#include <atomic>
#include <complex>
#include <cstddef>
#include <new>
#include <optional>
#include <span>
#include <vector>

#include "mol/gto.hpp"
#include "mol/gto_backend.hpp"
#include "mol/mole.hpp"
#include "scf/atomic_radial.hpp"
#include "scf/jk.hpp"
#include "scf/rkb.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/threading.hpp"

namespace autoqc {

// On a spherical atomic density, the physical Fock is diagonal in kappa and
// magnetic rows. Cache its linear J-K map between radial density pairs. The
// input magnetic sum is part of the map; a single output row represents its
// entire multiplet. Unlike a spinor ERI cache, this has no magnetic dimensions.
class AtomicRkbFock {
  using C = std::complex<double>;

  struct Pair {
    std::size_t first, second, degeneracy, sector;
    bool mirror;
  };
  struct Tile {
    std::size_t first, second, begin, end;
  };
  struct Worker {
    std::optional<GtoEngine> engine;
    Buffer<C> values;
  };

 public:
  // Preserve the direct path if the radial map cannot fit the caller's budget.
  static void TryPrepare(std::optional<AtomicRkbFock>& fock, MoleView atom,
                         std::span<const double> populations,
                         GtoRequest request, RkbTermTable terms,
                         Allocator allocator, ExecutionContext& context,
                         std::size_t byte_limit) {
    try {
      fock.emplace(atom, populations, request, terms, allocator, context,
                   byte_limit);
    } catch (const std::bad_alloc&) {
      return;
    } catch (const ArrayError& error) {
      if (error.Code() != ArrayErrorCode::kWorkspace) {
        throw;
      }
    }
  }

  AtomicRkbFock(MoleView atom, std::span<const double> populations,
                GtoRequest request, RkbTermTable terms, Allocator upstream,
                ExecutionContext& context, std::size_t byte_limit)
      : budget_(upstream, RkbJKPlan::Remaining(byte_limit, sizeof(*this))),
        resource_(budget_.GetAllocator()),
        rows_(&resource_),
        columns_(&resource_) {
    ArrayRequire(atom.centers.size() == 1 && !atom.layout.ao_loc[2].empty() &&
                     request.representation == AoRepresentation::kSpinor &&
                     request.schwarz_cutoff == 0,
                 ArrayErrorCode::kLayout);
    std::pmr::vector<Tile> output(&resource_), input(&resource_);
    const auto offsets = atom.layout.ao_loc[2];
    spinors_ = offsets.back();
    const auto shells = atom.layout.shells.size();
    const auto basis = [&](std::size_t shell) -> const RadialShell& {
      const auto item = atom.layout.shells[shell];
      return atom.bases[item.basis_slot].shells[item.radial_shell];
    };
    std::size_t extent = 0;
    for (std::size_t p = 0; p < shells; ++p) {
      const auto l = basis(p).l;
      extent = std::max(extent, offsets[p + 1] - offsets[p]);
      for (std::size_t q = 0; q < shells; ++q) {
        if (basis(q).l != l) {
          continue;
        }
        const auto row = rows_.size(), column = columns_.size();
        for (auto k = l ? 2 * l - 1 : 0; k <= 2 * l; ++k) {
          const auto degeneracy = std::size_t{2} * (k / 2 + 1);
          const auto angular = std::size_t{4} * l + 2;
          const auto start = k == 2 * l ? 2 * l : 0;
          const bool occupied = k < populations.size() && populations[k] > 0;
          for (std::size_t i = 0; i < basis(p).nctr; ++i) {
            for (std::size_t j = 0; j < basis(q).nctr; ++j) {
              const Pair pair{offsets[p] + i * angular + start,
                              offsets[q] + j * angular + start, degeneracy, k,
                              p != q};
              if (p >= q) {
                rows_.push_back(pair);
              }
              if (occupied) {
                columns_.push_back(pair);
              }
            }
          }
        }
        if (rows_.size() != row) {
          output.push_back({p, q, row, rows_.size()});
        }
        if (columns_.size() != column) {
          input.push_back({p, q, column, columns_.size()});
        }
      }
    }
    const auto nrows = ArrayMultiply(4, rows_.size());
    const auto ncols = ArrayMultiply(4, columns_.size());
    matrix_ =
        GtoAllocate<C>(budget_.GetAllocator(), ArrayMultiply(nrows, ncols));
    density_ = GtoAllocate<C>(budget_.GetAllocator(), ncols);
    result_ = GtoAllocate<C>(budget_.GetAllocator(), nrows);
    if (input.empty()) {
      return;
    }
    const auto square = ArrayMultiply(extent, extent);
    const auto block_size = ArrayMultiply(square, square);
    const auto count = ArrayMultiply(output.size(), input.size());
    const auto workers = std::min(
        count, as<std::size_t>(ThreadingFor(context.Policy()).outer_threads));
    const std::array inputs{atom};
    const bool analytic = CanSeparate(atom, request);
    if (analytic) {
      BuildRadial(atom, terms, output, input, context, workers);
    }
    for (std::size_t kernel = 0; kernel < terms.kernels; ++kernel) {
      request.op = terms.operators[kernel];
      if (analytic && Separable(request.op)) {
        continue;
      }
      const bool magnetic = request.op >= GtoOperator::kGauntLSLS &&
                            request.op <= GtoOperator::kBreitSLSL;
      const GtoPlan plan(request, atom, GtoSymmetry::kS1,
                         budget_.GetAllocator(),
                         budget_.Limit() - budget_.Stats().live_bytes);
      const auto external = plan.ExternalMemory();
      const bool md = request.backend == GtoBackend::kMd;
      const auto reserved = ArraySizeAdd(
          ArrayMultiply(md ? workers : 1, external.packing_payload_bytes),
          ArrayMultiply(workers, md ? ArrayMultiply(block_size, sizeof(C))
                                    : external.batch_payload_bytes));
      const auto worker_bytes = ArraySizeAdd(
          sizeof(Worker), ArraySizeAdd(plan.Memory().Bytes(),
                                       ArrayMultiply(block_size, sizeof(C))));
      ArrayRequire(
          ArraySizeAdd(
              sizeof(plan),
              ArraySizeAdd(reserved, ArrayMultiply(workers, worker_bytes))) <=
              budget_.Limit() - budget_.Stats().live_bytes,
          ArrayErrorCode::kWorkspace);
      std::pmr::vector<Worker> workspace(workers, &resource_);
      for (auto& worker : workspace) {
        worker.engine.emplace(plan, inputs, budget_.GetAllocator());
        worker.values = GtoAllocate<C>(budget_.GetAllocator(), block_size);
      }
      std::atomic<std::size_t> next{0};
      context.ForEach(workers, [&](std::size_t worker_id, WorkerContext&) {
        auto& worker = workspace[worker_id];
        for (auto task = next.fetch_add(1, std::memory_order_relaxed);
             task < count;
             task = next.fetch_add(1, std::memory_order_relaxed)) {
          const auto p = output[task / input.size()];
          const auto d = input[task % input.size()];
          for (std::size_t t = 0; t < terms.count; ++t) {
            const auto term = terms.terms[t];
            if (term.kernel != kernel || term.factor == 0) {
              continue;
            }
            // A time-reversal-even density has zero Dirac current. The
            // magnetic direct terms cancel between LS and SL.
            if (!magnetic) {
              Add<false>(worker, inputs, p, d, term);
            }
            Add<true>(worker, inputs, p, d, term);
          }
        }
      });
    }
  }

  // The radial density is guaranteed by the equal occupations in the atomic
  // solver. Output may already hold an additive one-body or AMF term.
  void Accumulate(NDArray<const C, 2> density, NDArray<C, 2> output,
                  C factor = C{1}) {
    const auto ncols = density_.Size(), nrows = result_.Size();
    for (std::size_t i = 0; i < columns_.size(); ++i) {
      const auto pair = columns_[i];
      for (std::size_t a = 0; a < 2; ++a) {
        for (std::size_t b = 0; b < 2; ++b) {
          C value{};
          for (std::size_t m = 0; m < pair.degeneracy; ++m) {
            value += density.At({a * spinors_ + pair.first + m,
                                 b * spinors_ + pair.second + m});
          }
          density_.Span()[4 * i + 2 * a + b] =
              value / as<double>(pair.degeneracy);
        }
      }
    }
    MatmulInto(NDArray<const C, 2>(matrix_.Span(), {nrows, ncols}),
               NDArray<const C, 2>(density_.Span(), {ncols, 1}),
               NDArray<C, 2>(result_.Span(), {nrows, 1}), {}, factor);
    for (std::size_t i = 0; i < rows_.size(); ++i) {
      const auto row = rows_[i];
      for (std::size_t a = 0; a < 2; ++a) {
        for (std::size_t b = 0; b < 2; ++b) {
          const auto first = a * spinors_ + row.first,
                     second = b * spinors_ + row.second;
          const auto value = result_.Span()[4 * i + 2 * a + b];
          for (std::size_t m = 0; m < row.degeneracy; ++m) {
            output.At({first + m, second + m}) += value;
            if (row.mirror) {
              output.At({second + m, first + m}) += std::conj(value);
            }
          }
        }
      }
    }
  }

 private:
  static bool Separable(GtoOperator op) {
    return op == GtoOperator::kCoulomb ||
           (op >= GtoOperator::kCoulombSSLL && op <= GtoOperator::kBreitSLSL) ||
           op == GtoOperator::kScalarCoulombSSLL ||
           op == GtoOperator::kScalarCoulombSSSS;
  }
  static bool CanSeparate(MoleView atom, const GtoRequest& request) {
    if (request.precision != GtoPrecision::kBinary64 ||
        request.memory_mode != GtoMemoryMode::kAllowExternal) {
      return false;
    }
    for (const auto& instance : atom.layout.shells) {
      const auto basis = atom.bases[instance.basis_slot];
      const auto& shell = basis.shells[instance.radial_shell];
      const auto exponents =
          basis.exponents.subspan(shell.exponent_offset, shell.nprim);
      if (shell.l > AtomicRadialIntegral::kAngularLimit ||
          std::ranges::any_of(exponents,
                              [](double x) { return x < 1e-7 || x > 1e10; })) {
        return false;
      }
    }
    return true;
  }
  void BuildRadial(MoleView atom, RkbTermTable terms,
                   std::span<const Tile> output, std::span<const Tile> input,
                   ExecutionContext& context, std::size_t workers) {
    using Integral = AtomicRadialIntegral;
    constexpr auto kSectors = as<std::size_t>(Integral::kSectors);
    const auto allocator = budget_.GetAllocator();
    struct Shell {
      std::span<const double> exponents, weights;
      std::size_t nctr;
      double Weight(std::size_t c, std::size_t p) const {
        return weights[c * exponents.size() + p];
      }
    };
    const auto shells = atom.layout.shells.size();
    std::size_t total = 0;
    for (const auto instance : atom.layout.shells) {
      const auto& shell =
          atom.bases[instance.basis_slot].shells[instance.radial_shell];
      total = ArraySizeAdd(total, ArrayMultiply(shell.nprim, shell.nctr));
    }
    const bool contracted = total != shells;
    auto primitives =
        GtoAllocate<Integral::Primitive>(allocator, contracted ? 0 : shells);
    std::pmr::vector<Shell> radial(contracted ? shells : 0, &resource_);
    auto weights = GtoAllocate<double>(allocator, contracted ? total : 0);
    auto remaining = weights.Span();
    for (std::size_t i = 0; i < shells; ++i) {
      const auto instance = atom.layout.shells[i];
      const auto basis = atom.bases[instance.basis_slot];
      const auto& shell = basis.shells[instance.radial_shell];
      if (contracted) {
        const auto w = remaining.first(ArrayMultiply(shell.nprim, shell.nctr));
        remaining = remaining.subspan(w.size());
        NormalizeRadialCoefficientsInto(basis, instance.radial_shell, w);
        radial[i] = {
            basis.exponents.subspan(shell.exponent_offset, shell.nprim), w,
            shell.nctr};
        continue;
      }
      auto& primitive = primitives.Span()[i];
      primitive.exponent = basis.exponents[shell.exponent_offset];
      NormalizeRadialCoefficientsInto(basis, instance.radial_shell,
                                      std::span(&primitive.norm, 1));
    }
    struct Channel {
      std::array<Integral, 2> integral;
      bool magnetic = false;
    };
    std::pmr::vector<Channel> channels(
        ArrayMultiply(terms.count, ArrayMultiply(kSectors, kSectors)),
        &resource_);
    std::array<bool, kSectors> target{}, source{};
    for (const auto row : rows_) {
      target[row.sector] = true;
    }
    for (const auto column : columns_) {
      source[column.sector] = true;
    }
    const auto offset = [](std::size_t t, std::size_t a, std::size_t b) {
      return (t * kSectors + a) * kSectors + b;
    };
    for (std::size_t t = 0; t < terms.count; ++t) {
      const auto term = terms.terms[t];
      const auto op = terms.operators[term.kernel];
      if (!Separable(op)) {
        continue;
      }
      using Operator = Integral::Operator;
      const auto physical =
          op >= GtoOperator::kScalarCoulombSSLL ? Operator::kSpinFree
          : op >= GtoOperator::kBreitLSLS       ? Operator::kBreit
          : op >= GtoOperator::kGauntLSLS       ? Operator::kGaunt
                                                : Operator::kCoulomb;
      const bool magnetic = physical >= Operator::kGaunt;
      for (std::size_t a = 0; a < kSectors; ++a) {
        for (std::size_t b = 0; b < kSectors; ++b) {
          if (!target[a] || !source[b]) {
            continue;
          }
          auto& channel = channels[offset(t, a, b)];
          channel.magnetic = magnetic;
          if (!magnetic) {
            channel.integral[0] = Integral(as<int>(a), as<int>(b),
                                           term.components, false, physical);
          }
          channel.integral[1] = Integral::Exchange(as<int>(a), as<int>(b),
                                                   term.components, physical);
        }
      }
    }
    const auto evaluate = [&](const Integral::Quartet& quartet, std::size_t i,
                              std::size_t j, auto add) {
      for (std::size_t t = 0; t < terms.count; ++t) {
        const auto term = terms.terms[t];
        if (!Separable(terms.operators[term.kernel])) {
          continue;
        }
        const auto& channel =
            channels[offset(t, rows_[i].sector, columns_[j].sector)];
        const auto [a, b, c, d] = term.components;
        if (!channel.magnetic) {
          add(2 * a + b, 2 * d + c, term.factor * channel.integral[0](quartet));
        }
        add(2 * a + d, 2 * b + c, -term.factor * channel.integral[1](quartet));
      }
    };
    // Each kappa sector contains the Cartesian product of radial contractions,
    // with the second shell varying fastest. The weights include normalization.
    const auto pair_count = [&](Tile tile) {
      return ArrayMultiply(radial[tile.first].nctr, radial[tile.second].nctr);
    };
    const auto for_each_pair = [&](Tile tile, auto visit) {
      const auto& a = radial[tile.first];
      const auto& b = radial[tile.second];
      for (auto p = 0UZ; p < a.exponents.size(); ++p) {
        for (auto q = 0UZ; q < b.exponents.size(); ++q) {
          visit(Integral::Primitive{a.exponents[p], 1.},
                Integral::Primitive{b.exponents[q], 1.}, [&](std::size_t c) {
                  return a.Weight(c / b.nctr, p) * b.Weight(c % b.nctr, q);
                });
        }
      }
    };
    // Contract the input pair first. Only its 4 x 4 component blocks are live
    // for one primitive output pair, independent of the primitive quartet
    // count.
    using Block = std::array<double, 16>;
    const auto stride = density_.Size();
    const auto contract = [&](Tile out, Tile in, int angular,
                              std::span<Block> scratch) {
      const auto no = pair_count(out), ni = pair_count(in);
      const auto inner = scratch.first(ni);
      for (auto i = out.begin; i < out.end; i += no) {
        for (auto j = in.begin; j < in.end; j += ni) {
          for_each_pair(out, [&](auto p, auto q, auto bra) {
            std::ranges::fill(inner, Block{});
            for_each_pair(in, [&](auto r, auto s, auto ket) {
              Block block{};
              evaluate(Integral::Quartet(p, q, r, s, angular), i, j,
                       [&](auto x, auto y, double value) {
                         block[4 * x + y] += value;
                       });
              for (auto v = 0UZ; v < ni; ++v) {
                const auto weight = ket(v);
                for (auto k = 0UZ; k < block.size(); ++k) {
                  inner[v][k] += weight * block[k];
                }
              }
            });
            for (auto u = 0UZ; u < no; ++u) {
              const auto weight = bra(u);
              for (auto v = 0UZ; v < ni; ++v) {
                for (auto x = 0UZ; x < 4; ++x) {
                  auto* row =
                      matrix_.Data() + (4 * (i + u) + x) * stride + 4 * (j + v);
                  for (auto y = 0UZ; y < 4; ++y) {
                    row[y] += weight * inner[v][4 * x + y];
                  }
                }
              }
            }
          });
        }
      }
    };
    std::size_t pitch = 0;
    if (contracted) {
      for (const auto tile : input) {
        pitch = std::max(pitch, pair_count(tile));
      }
    }
    auto scratch = GtoAllocate<Block>(allocator, ArrayMultiply(workers, pitch));
    const auto values = primitives.Span();
    const auto count = ArrayMultiply(output.size(), input.size());
    const auto grain = contracted ? 1UZ : 32UZ;
    std::atomic<std::size_t> next{0};
    context.ForEach(workers, [&](std::size_t lane, WorkerContext&) {
      for (auto begin = next.fetch_add(grain, std::memory_order_relaxed);
           begin < count;
           begin = next.fetch_add(grain, std::memory_order_relaxed)) {
        const auto end = begin + std::min(grain, count - begin);
        for (auto task = begin; task < end; ++task) {
          const auto out = output[task / input.size()];
          const auto in = input[task % input.size()];
          const auto angular = as<int>((rows_[out.begin].sector + 1) / 2 +
                                       (columns_[in.begin].sector + 1) / 2);
          if (contracted) {
            contract(out, in, angular,
                     scratch.Span().subspan(lane * pitch, pitch));
            continue;
          }
          const Integral::Quartet quartet(values[out.first], values[out.second],
                                          values[in.first], values[in.second],
                                          angular);
          for (auto i = out.begin; i < out.end; ++i) {
            for (auto j = in.begin; j < in.end; ++j) {
              evaluate(quartet, i, j, [&](auto a, auto b, double value) {
                matrix_.Data()[(4 * i + a) * stride + 4 * j + b] += value;
              });
            }
          }
        }
      }
    });
  }

  template <bool exchange>
  void Add(Worker& worker, std::span<const MoleView, 1> inputs, Tile out,
           Tile in, RkbContraction term) {
    const auto [a, b, c, d] = term.components;
    const auto row_component = 2 * a + (exchange ? d : b);
    const auto col_component = 2 * (exchange ? b : d) + c;
    const auto offsets = inputs.front().layout.ao_loc[2];
    const auto nshell = offsets.size() - 1;
    const std::array order = exchange ? std::array{0UZ, 2UZ, 3UZ, 1UZ}
                                      : std::array{0UZ, 1UZ, 3UZ, 2UZ};
    const std::array shells{out.first, out.second, in.first, in.second};
    const auto shift = term.order == JKIntegralOrder::kPairExchange ? 2UZ : 0UZ;
    std::array<std::size_t, 4> shape{}, strides{};
    std::size_t task = 0, elements = 1;
    for (std::size_t axis = 4; axis--;) {
      const auto shell = shells[order[(axis + shift) % 4]];
      shape[axis] = offsets[shell + 1] - offsets[shell];
      strides[order[(axis + shift) % 4]] = elements;
      elements *= shape[axis];
    }
    for (std::size_t axis = 0; axis < 4; ++axis) {
      task = nshell * task + shells[order[(axis + shift) % 4]];
    }
    const NDArray<C, 4> block(worker.values.Span(), shape);
    const std::array outputs{block.AsDynamic()};
    worker.engine->ComputeBatch(inputs, task, outputs);
    const auto factor = exchange ? -term.factor : term.factor;
    const auto values = worker.values.Span();
    for (auto i = out.begin; i < out.end; ++i) {
      const auto row = rows_[i];
      const auto start = strides[0] * (row.first - offsets[out.first]) +
                         strides[1] * (row.second - offsets[out.second]);
      auto* target = matrix_.Data() + (4 * i + row_component) * density_.Size();
      for (auto j = in.begin; j < in.end; ++j) {
        const auto column = columns_[j];
        const auto offset = start +
                            strides[2] * (column.first - offsets[in.first]) +
                            strides[3] * (column.second - offsets[in.second]);
        C sum{};
        for (std::size_t m = 0; m < column.degeneracy; ++m) {
          sum += values[offset + m * (strides[2] + strides[3])];
        }
        target[4 * j + col_component] += factor * sum;
      }
    }
  }

  BudgetAllocator<false> budget_;
  PmrResource resource_;
  std::pmr::vector<Pair> rows_, columns_;
  std::size_t spinors_ = 0;
  Buffer<C> matrix_, density_, result_;
};

}  // namespace autoqc
#endif  // AUTOQC_SCF_ATOMIC_FOCK_HPP
