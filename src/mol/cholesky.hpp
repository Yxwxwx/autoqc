#ifndef AUTOQC_MOL_CHOLESKY_HPP
#define AUTOQC_MOL_CHOLESKY_HPP

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <numbers>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "mol/gto.hpp"
#include "mol/gto_backend.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "mol/mole_builder.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/threading.hpp"

namespace autoqc {

// Shell-local qualified pivots and blocked updates, inspired by eT's
// eri_cd_class.F90 (Folkestad et al., JCP 150, 194112). We retain the
// accepted columns directly. No dense pair matrix or second integral pass.
template <class T>
class BasicCoulombCholesky {
  static constexpr bool kSpinor = std::is_same_v<T, std::complex<double>>;
  static_assert(kSpinor || std::is_same_v<T, double>);

 public:
  BasicCoulombCholesky(const Mole& molecule, AoRepresentation representation,
                       GtoBackend backend, double tolerance,
                       Allocator allocator, std::size_t byte_limit,
                       ExecutionContext* context = nullptr)
    requires(!kSpinor)
      : BasicCoulombCholesky(molecule, representation, backend, tolerance,
                             allocator, byte_limit, false, 1., context) {}

  BasicCoulombCholesky(const Mole& molecule, GtoBackend backend,
                       double tolerance, Allocator allocator,
                       std::size_t byte_limit, bool include_small = false,
                       double small_scale = .5 / 137.03599967994,
                       ExecutionContext* context = nullptr)
    requires kSpinor
      : BasicCoulombCholesky(molecule, AoRepresentation::kSpinor, backend,
                             tolerance, allocator, byte_limit, include_small,
                             small_scale, context) {}

  // (ij|kl) = sum_P B[P,i,j] B[P,k,l]. Including RKB small components
  // uses a joint pivot space. Both outputs follow the unscaled GTO convention.
  NDArray<const T, 3> Factors() const& {
    return {large_.Span(), {rank_, n_, n_}};
  }
  NDArray<const T, 3> Factors() const&& = delete;
  NDArray<const T, 3> SmallFactors() const&
    requires kSpinor
  {
    ArrayRequire(include_small_, ArrayErrorCode::kLayout);
    return {small_.Span(), {rank_, n_, n_}};
  }
  NDArray<const T, 3> SmallFactors() const&& = delete;
  // Largest remaining diagonal in the scaled real product basis.
  double MaxResidual() const {
    return residual_;
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(sizeof(*this), budget_.Stats().live_bytes);
  }
  std::size_t PreparationBytes() const {
    return ArraySizeAdd(sizeof(*this), budget_.Stats().peak_bytes);
  }
  std::size_t ExternalBytes() const {
    return external_bytes_;
  }

 private:
  struct Pair {
    std::size_t a, b;
    bool small;
  };
  struct Coordinate {
    std::size_t index, local, reversed;
    bool imaginary;
    double scale;
    bool negate = false;
  };
  static constexpr std::size_t kBlock = 16;
  using Columns = std::pmr::vector<Buffer<double>>;

  BasicCoulombCholesky(const Mole& molecule, AoRepresentation representation,
                       GtoBackend backend, double tolerance,
                       Allocator allocator, std::size_t byte_limit,
                       bool include_small, double small_scale,
                       ExecutionContext* context)
      : owner_(molecule.ResourceOwner()),
        budget_(allocator,
                std::min({byte_limit, molecule.MaxMemoryBytes(),
                          context ? context->MemoryLimit() : kMaxAllocation})),
        include_small_(include_small) {
    const double square = small_scale * small_scale;
    auto fixed = budget_.ReserveBytes(sizeof(*this));
    CollectivePhase(context, [&] {
      n_ = molecule.NumAOs(representation);
      ArrayRequire(
          !molecule.View().coulomb &&
              (representation == AoRepresentation::kSpinor) == kSpinor &&
              n_ > 0,
          ArrayErrorCode::kLayout);
      ArrayRequire(
          backend == GtoBackend::kMd || backend == GtoBackend::kLibcint,
          ArrayErrorCode::kBackend);
      ArrayRequire(std::isfinite(tolerance) && tolerance > 0 &&
                       std::isfinite(square * square) && square * square > 0 &&
                       small_scale > 0,
                   ArrayErrorCode::kNumeric);
      ArrayRequire(static_cast<bool>(fixed), ArrayErrorCode::kWorkspace);
    });
    if (context && context->Size() > 1) {
      const auto state = std::bit_cast<std::array<std::uint64_t, 4>>(
          molecule.View().state_hash);
      context->MatchWords(std::array<std::uint64_t, 9>{
          state[0], state[1], state[2], state[3],
          as<std::uint64_t>(representation), as<std::uint64_t>(backend),
          std::bit_cast<std::uint64_t>(tolerance), include_small,
          std::bit_cast<std::uint64_t>(small_scale)});
    }
    const auto resource = budget_.GetAllocator();
    PmrResource memory(resource);
    Columns columns(&memory);
    const auto count =
        kSpinor ? ArrayMultiply(n_, n_) : PairCount(n_, PairKind::kSymmetric);
    const auto width = ArrayMultiply(count, include_small ? 2UZ : 1UZ);
    (void)GtoInteger(width);
    Factorize(molecule.View(), representation, backend, tolerance, square,
              count, width, columns, context);
    CollectivePhase(context, [&] {
      const auto size = ArrayProduct(std::array{rank_, n_, n_});
      const auto allocate = [&]() {
        const auto workers =
            context ? ThreadingFor(context->Policy()).outer_threads : 1;
        auto result = Buffer<T>::CreateParallel(resource, size, workers);
        if (!result) {
          throw std::bad_alloc();
        }
        return std::move(result).Value();
      };
      large_ = allocate();
      if (include_small) {
        small_ = allocate();
      }
      const auto unpack = [&](std::size_t p) {
        const auto* row = columns[p / kBlock].Data() + (p % kBlock) * width;
        const auto expand = [&](T* destination, const double* values,
                                double scale) {
          auto* out = destination + p * n_ * n_;
          for (std::size_t i = 0; i < n_; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
              if constexpr (kSpinor) {
                const T value =
                    i == j ? T(values[i * n_ + i] / scale)
                           : T{values[i * n_ + j], values[j * n_ + i]} /
                                 (scale * std::numbers::sqrt2);
                out[i * n_ + j] = value;
                out[j * n_ + i] = std::conj(value);
              } else {
                out[i * n_ + j] = out[j * n_ + i] = values[GtoPair(i, j)];
              }
            }
          }
        };
        expand(large_.Data(), row, 1.);
        if (include_small) {
          expand(small_.Data(), row + count, square);
        }
      };
      if (context) {
        context->ForEach(rank_,
                         [&](std::size_t p, WorkerContext&) { unpack(p); });
      } else {
        for (auto p = 0UZ; p < rank_; ++p) {
          unpack(p);
        }
      }
    });
  }

  void Factorize(MoleView molecule, AoRepresentation representation,
                 GtoBackend backend, double tolerance, double square,
                 std::size_t count, std::size_t width, Columns& columns,
                 ExecutionContext* context) {
    const auto resource = budget_.GetAllocator();
    const auto loc = molecule.layout.ao_loc[as<std::size_t>(representation)];
    const std::array inputs{molecule};
    constexpr std::array operators{GtoOperator::kCoulomb,
                                   GtoOperator::kCoulombSSLL,
                                   GtoOperator::kCoulombSSSS};
    std::array<BudgetAllocator<>::Reservation, 3> reservations;
    std::array<std::optional<decltype(owner_->ReserveExternalBytes(0))>, 3>
        external_guards;
    std::array<std::optional<GtoPlan>, 3> plans;
    struct Worker {
      std::array<std::optional<GtoEngine>, 3> engines;
      Buffer<T> direct;
    };
    const auto pairs = PairCount(loc.size() - 1, PairKind::kSymmetric);
    const auto tasks = ArrayMultiply(pairs, include_small_ ? 2UZ : 1UZ);
    const auto owner = context ? as<std::size_t>(context->Rank()) : 0;
    const auto ranks = context ? as<std::size_t>(context->Size()) : 1;
    const auto lanes =
        context ? std::min(1 + (tasks - 1) / ranks,
                           as<std::size_t>(
                               ThreadingFor(context->Policy()).outer_threads))
                : 1;
    PmrResource memory(resource);
    // Engines retain references to their plans and must not move.
    std::optional<std::pmr::vector<Worker>> workers;
    Buffer<double> diagonal, panel;
    Buffer<SpinorPartner> partners;
    const auto extent = [&](std::size_t s) { return loc[s + 1] - loc[s]; };
    std::size_t largest = 0;
    for (std::size_t i = 0; i + 1 < loc.size(); ++i) {
      largest = std::max(largest, extent(i));
    }
    const auto max_size =
        ArrayProduct(std::array{largest, largest, largest, largest});
    CollectivePhase(context, [&] {
      for (std::size_t op = 0; op < (include_small_ ? 3UZ : 1UZ); ++op) {
        GtoRequest request(backend, operators[op], representation);
        request.memory_mode = GtoMemoryMode::kAllowExternal;
        auto& plan = plans[op].emplace(request, molecule, GtoSymmetry::kS1,
                                       resource, budget_.AvailableBytes());
        const auto external = plan.ExternalMemory();
        const auto bytes = ArraySizeAdd(
            ArrayMultiply(external.packing_payload_bytes,
                          backend == GtoBackend::kLibcint ? 1UZ : lanes),
            ArrayMultiply(external.batch_payload_bytes, lanes));
        auto reserve = budget_.ReserveBytes(bytes);
        ArrayRequire(static_cast<bool>(reserve), ArrayErrorCode::kWorkspace);
        reservations[op] = std::move(reserve).Value();
        if (owner_ && bytes) {
          external_guards[op].emplace(owner_->ReserveExternalBytes(bytes));
        }
        external_bytes_ = ArraySizeAdd(external_bytes_, bytes);
      }

      workers.emplace(lanes, &memory);
      for (auto& worker : *workers) {
        for (std::size_t op = 0; op < (include_small_ ? 3UZ : 1UZ); ++op) {
          worker.engines[op].emplace(*plans[op], inputs, resource);
        }
        worker.direct = GtoAllocate<T>(resource, max_size);
      }
      if constexpr (kSpinor) {
        partners = GtoAllocate<SpinorPartner>(resource, n_);
        auto order = GtoAllocate<std::size_t>(resource, n_);
        SpinorKramersOrderInto(molecule, order.Span());
        // Native partners stay inside one shell. Theta^2 = -1 fixes the signs.
        for (auto i = 0UZ; i < n_ / 2; ++i) {
          const auto a = order.Data()[i], b = order.Data()[n_ / 2 + i];
          partners.Data()[a] = {b, 1};
          partners.Data()[b] = {a, -1};
        }
      }
      diagonal = GtoAllocate<double>(resource, width);
      panel = GtoAllocate<double>(
          resource, ArrayMultiply(std::min(width, kBlock), width));
    });
    const auto parallel = [&](auto&& work) {
      if (context) {
        context->ForEach(lanes,
                         [&](std::size_t lane, WorkerContext&) { work(lane); });
      } else {
        work(0);
      }
    };
    const auto assemble = [&](std::span<double> values, auto&& work) {
      if (ranks > 1) {
        context->Sum(values, [&] {
          std::ranges::fill(values, 0.);
          work();
        });
      } else {
        work();
      }
    };
    const auto read = [&](Worker& worker, Pair row, Pair pivot,
                          std::span<T> output) {
      const auto op = as<std::size_t>(row.small) + as<std::size_t>(pivot.small);
      // The mixed kernel accepts SS on the first pair only. Keep real
      // quartets in canonical order to respect backend cache bounds.
      const bool exchange =
          kSpinor ? !row.small && pivot.small
                  : GtoPair(row.a, row.b) < GtoPair(pivot.a, pivot.b);
      if (exchange) {
        std::swap(row, pivot);
      }
      const std::array tasks{
          GtoTask{{GtoShell{0, row.a}, GtoShell{0, row.b}, GtoShell{0, pivot.a},
                   GtoShell{0, pivot.b}}}};
      const NDArray<T, 4> block(output, {extent(row.a), extent(row.b),
                                         extent(pivot.a), extent(pivot.b)});
      const std::array blocks{block.AsDynamic()};
      worker.engines[op]->template ComputeTasksInto<T>(inputs, tasks, blocks);
      return exchange;
    };
    const auto batches = tasks / ranks + (owner < tasks % ranks);
    const auto shells = [&](auto&& visit) {
      // Start with the expensive SS pairs. Only lane ownership changes.
      std::atomic<std::size_t> next{lanes};
      parallel([&](std::size_t lane) {
        for (auto i = lane; i < batches;
             i = kSpinor && lanes > 1
                     ? next.fetch_add(1, std::memory_order_relaxed)
                     : i + lanes) {
          const auto task = owner + (kSpinor ? batches - 1 - i : i) * ranks;
          const auto [a, b] = PairCoordinates(task % pairs, loc.size() - 1,
                                              PairKind::kSymmetric);
          visit((*workers)[lane], Pair{a, b, task >= pairs});
        }
      });
    };
    const auto coordinates = [&](Pair pair, auto&& visit) {
      const auto [a, b, small] = pair;
      for (std::size_t i = loc[a]; i < loc[a + 1]; ++i) {
        for (std::size_t j = loc[b]; j < loc[b + 1] && j <= i; ++j) {
          const auto ij = (i - loc[a]) * extent(b) + j - loc[b];
          if constexpr (kSpinor) {
            const auto u = partners.Data()[i], v = partners.Data()[j];
            // Within one shell, use the native transpose to retain the
            // original diagonal rounding for nearly tied pivots.
            const auto ji =
                a == b ? (j - loc[b]) * extent(a) + i - loc[a]
                       : (u.index - loc[a]) * extent(b) + v.index - loc[b];
            const bool negate = a != b && u.phase != v.phase;
            const auto base = small ? count : 0;
            const double scale =
                (small ? square : 1.) * (i == j ? 1. : std::numbers::sqrt2);
            visit(Coordinate{base + i * n_ + j, ij, ji, false, scale, negate});
            if (i != j) {
              visit(Coordinate{base + j * n_ + i, ij, ji, true, scale, negate});
            }
          } else {
            visit(Coordinate{GtoPair(i, j), ij, ij, false, 1.});
          }
        }
      }
    };

    // Re and Im of the Hermitian transition densities are real functions.
    // Resolve them from (ij|kl) and (ij|lk); using |(ij|ij)| as the
    // diagonal instead would lose imaginary directions.
    const auto evaluate = [&](Worker& worker, Pair row, Pair pivot,
                              auto&& consume) {
      auto& direct = worker.direct;
      const bool exchange = read(worker, row, pivot, direct.Span());
      const auto rows = extent(row.a) * extent(row.b);
      const auto cols = extent(pivot.a) * extent(pivot.b);
      coordinates(row, [&](Coordinate r) {
        consume(r, [&](Coordinate c) {
          const auto offset = [&](std::size_t j) {
            return exchange ? j * rows + r.local : r.local * cols + j;
          };
          const T g = direct.Span()[offset(c.local)];
          if constexpr (kSpinor) {
            // Both charge operators are time-even. The reversed transition
            // density is already present in the same shell quartet.
            const auto bar = direct.Span()[offset(c.reversed)];
            const T h = c.negate ? -bar : bar;
            const T projected =
                c.imaginary ? T(0., -.5) * (g - h) : .5 * (g + h);
            return (r.imaginary ? projected.imag() : projected.real()) *
                   r.scale * c.scale;
          } else {
            return g;
          }
        });
      });
    };

    // Inversion about a common center cancels odd quartets. Each SS pair
    // adds two derivatives, so the same parity rule applies to RKB.
    const auto odd_quartet = [&](Pair row, Pair pivot) {
      const auto basis = molecule.layout.shells;
      const auto& a = basis[row.a];
      const auto& b = basis[row.b];
      const auto& c = basis[pivot.a];
      const auto& d = basis[pivot.b];
      const auto l = [&](const auto& shell) {
        return molecule.bases[shell.basis_slot].shells[shell.radial_shell].l;
      };
      return a.center == b.center && a.center == c.center &&
             a.center == d.center && ((l(a) ^ l(b) ^ l(c) ^ l(d)) & 1U);
    };
    const auto d = diagonal.Span();
    assemble(d, [&] {
      shells([&](Worker& worker, Pair row) {
        evaluate(worker, row, row, [&](Coordinate r, auto&& element) {
          d[r.index] = element(r);
          ArrayRequire(std::isfinite(d[r.index]), ArrayErrorCode::kNumeric);
        });
      });
    });
    const auto reference = std::max(1., *std::ranges::max_element(d));
    const BlasThreadScope threads(context ? 0 : 1);
    for (;;) {
      const auto maximum = std::ranges::max_element(d);
      residual_ = std::max(0., *maximum);
      if (residual_ <= tolerance) {
        if (ranks > 1) {
          context->MatchWords(std::array<std::uint64_t, 1>{rank_});
        }
        return;
      }
      const auto index = as<std::size_t>(maximum - d.begin());
      const auto x = index % count;
      auto [i, j] = kSpinor ? std::array{x / n_, x % n_}
                            : PairCoordinates(x, n_, PairKind::kSymmetric);
      if (i < j) {
        std::swap(i, j);
      }
      const auto shell = [&](std::size_t ao) {
        return as<std::size_t>(std::ranges::upper_bound(loc, ao) - loc.begin() -
                               1);
      };
      const Pair pivot{shell(i), shell(j), index >= count};
      const double cutoff = .01 * residual_;
      std::array<Coordinate, kBlock> candidates{};
      std::size_t used = 1;
      coordinates(pivot, [&](Coordinate c) {
        if (c.index == index) {
          candidates[0] = c;
        } else if (used < kBlock && d[c.index] > tolerance &&
                   d[c.index] >= cutoff) {
          candidates[used++] = c;
        }
      });
      if (ranks > 1) {
        std::array<std::uint64_t, kBlock + 1> pivots{rank_};
        for (auto p = 0UZ; p < used; ++p) {
          pivots[1 + p] = candidates[p].index;
        }
        context->MatchWords(std::span(pivots).first(used + 1));
      }
      // Each quartet and previous column block contributes on exactly one
      // rank. Combine both in a single reduction before accepting pivots.
      assemble(panel.Span().first(used * width), [&] {
        shells([&](Worker& worker, Pair row) {
          if (odd_quartet(row, pivot)) {
            // Collective assembly already cleared every rank's contribution.
            if (ranks == 1) {
              coordinates(row, [&](Coordinate r) {
                for (auto p = 0UZ; p < used; ++p) {
                  panel.Span()[p * width + r.index] = 0.;
                }
              });
            }
            return;
          }
          evaluate(worker, row, pivot, [&](Coordinate r, auto&& element) {
            for (std::size_t p = 0; p < used; ++p) {
              panel.Span()[p * width + r.index] = element(candidates[p]);
            }
          });
        });
        if (!rank_) {
          return;
        }
        // Partition the previous-column correction by disjoint AO pair
        // intervals.
        parallel([&](std::size_t lane) {
          const auto start = width * lane / lanes;
          const auto size = width * (lane + 1) / lanes - start;
          if (!size) {
            return;
          }
          std::array<double, kBlock * kBlock> coefficients;
          for (std::size_t first = owner * kBlock; first < rank_;
               first += ranks * kBlock) {
            const auto* previous = columns[first / kBlock].Data();
            const auto k = std::min(kBlock, rank_ - first);
            for (std::size_t p = 0; p < used; ++p) {
              for (std::size_t q = 0; q < k; ++q) {
                coefficients[p * k + q] =
                    previous[q * width + candidates[p].index];
              }
            }
            ArrayRequire(
                BlasGemm(BlasOperation::kNone, BlasOperation::kNone, used, size,
                         k, -1., coefficients.data(), k, previous + start,
                         width, 1., panel.Data() + start, width),
                ArrayErrorCode::kBackend);
          }
        });
      });
      CollectivePhase(ranks > 1 ? context : nullptr, [&] {
        while (used) {
          std::size_t selected = 0;
          for (std::size_t p = 1; p < used; ++p) {
            if (d[candidates[p].index] > d[candidates[selected].index]) {
              selected = p;
            }
          }
          const auto key = candidates[selected].index;
          if (d[key] <= tolerance || d[key] < cutoff) {
            break;
          }
          if (rank_ % kBlock == 0) {
            columns.push_back(GtoAllocate<double>(
                resource,
                ArrayMultiply(std::min(kBlock, width - rank_), width)));
          }
          const double root = std::sqrt(d[key]);
          auto* out = columns.back().Data() + (rank_ % kBlock) * width;
          const auto* source = panel.Data() + selected * width;
          const auto roundoff = 256 * std::numeric_limits<double>::epsilon() *
                                reference * as<double>(rank_ + 1);
          for (std::size_t q = 0; q < width; ++q) {
            out[q] = q == key ? root : d[q] <= 0 ? 0. : source[q] / root;
            d[q] -= out[q] * out[q];
            ArrayRequire(std::isfinite(d[q]) && d[q] >= -roundoff,
                         ArrayErrorCode::kNumeric);
          }
          d[key] = 0.;
          ++rank_;
          --used;
          if (selected != used) {
            candidates[selected] = candidates[used];
            std::copy_n(panel.Data() + used * width, width,
                        panel.Data() + selected * width);
          }
          for (std::size_t p = 0; p < used; ++p) {
            const double weight = out[candidates[p].index];
            auto* next = panel.Data() + p * width;
            for (std::size_t q = 0; q < width; ++q) {
              next[q] -= weight * out[q];
            }
          }
        }
      });
    }
  }

  std::shared_ptr<const MoleOwner> owner_;
  BudgetAllocator<> budget_;
  std::size_t n_ = 0, rank_ = 0, external_bytes_ = 0;
  bool include_small_;
  double residual_ = 0;
  Buffer<T> large_, small_;
};

using CoulombCholesky = BasicCoulombCholesky<double>;
using SpinorCoulombCholesky = BasicCoulombCholesky<std::complex<double>>;

}  // namespace autoqc
#endif  // AUTOQC_MOL_CHOLESKY_HPP
