#ifndef AUTOQC_DF_HPP
#define AUTOQC_DF_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "ao2mo/factors.hpp"
#include "ao2mo/fitting.hpp"
#include "mol/auxiliary.hpp"
#include "mol/cholesky.hpp"
#include "mol/df.hpp"
#include "mol/md_df.hpp"
#include "mol/mole_builder.hpp"
#include "scf/jk.hpp"
#include "scf/rkb.hpp"
#include "utils/cast.hpp"
#include "utils/parallel.hpp"
#include "utils/resources.hpp"
#include "wick/program.hpp"

namespace autoqc {

// kDirac keeps the LL and SS pairs without the additional spin-free SS
// transform needed by scalar reductions of the RKB Hamiltonian.
enum class DFSpace : std::uint8_t {
  kSpherical,
  kCartesian,
  kSpinor,
  kRkb,
  kDirac
};

// Explicit, immutable after Build. Methods snapshot the bound Mole, sharing
// the same factor storage and the original molecular memory budget.
class DF {
  using C = std::complex<double>;
  struct Storage {
    Storage(Allocator origin, std::size_t bytes) : budget(origin, bytes) {}
    BudgetAllocator<> budget;
    CoulombFactors factors;
    std::optional<CoulombCholesky> cd;
    std::optional<SpinorCoulombCholesky> rkb;
    Buffer<double> spatial;
    Buffer<C> large, small, scalar;
  };

 public:
  explicit DF(const Mole& molecule)
      : molecule_(MoleOwner::Snapshot(molecule.View(), molecule.View().centers,
                                      LengthUnit::kBohr,
                                      molecule.ResourceOwner())) {}

  // Empty selects the local BSE catalog first. "autoaux" forces generation.
  DF& Build(std::string_view auxiliary = {},
            DFSpace space = DFSpace::kSpherical, double cutoff = 1e-10,
            EinsumExecutionPolicy execution = {}) & {
    const AuxiliaryBasis basis(molecule_, auxiliary);
    return Build(basis.View(), space, cutoff, execution);
  }
  DF& Build(MoleView auxiliary, DFSpace space = DFSpace::kSpherical,
            double cutoff = 1e-10, EinsumExecutionPolicy execution = {}) & {
    return BuildRI(nullptr, auxiliary, space, cutoff, execution);
  }
  DF& Build(ExecutionContext& context, std::string_view auxiliary = {},
            DFSpace space = DFSpace::kSpherical, double cutoff = 1e-10) & {
    std::optional<AuxiliaryBasis> basis;
    context.Validate([&] { basis.emplace(molecule_, auxiliary); });
    return Build(context, basis->View(), space, cutoff);
  }
  DF& Build(ExecutionContext& context, MoleView auxiliary,
            DFSpace space = DFSpace::kSpherical, double cutoff = 1e-10) & {
    return BuildRI(context.Size() > 1 ? &context : nullptr, auxiliary, space,
                   cutoff, Execution(context));
  }

  DF& BuildCD(double tolerance = 1e-8, DFSpace space = DFSpace::kSpherical,
              GtoBackend backend = kGtoBackend,
              double light_speed = DiracOptions{}.light_speed) & {
    return BuildCDImpl(nullptr, tolerance, space, backend, light_speed);
  }
  DF& BuildCD(ExecutionContext& context, double tolerance = 1e-8,
              DFSpace space = DFSpace::kSpherical,
              GtoBackend backend = kGtoBackend,
              double light_speed = DiracOptions{}.light_speed) & {
    return BuildCDImpl(&context, tolerance, space, backend, light_speed);
  }

  const Mole& Molecule() const& {
    ArrayRequire(bool(molecule_.coulomb_), ArrayErrorCode::kLayout);
    return molecule_;
  }
  const Mole& Molecule() const&& = delete;
  const CoulombFactors& Factors() const& {
    return *Molecule().View().coulomb;
  }
  const CoulombFactors& Factors() const&& = delete;
  std::size_t GetNAux() const {
    return Factors().Rank();
  }
  double MaxResidual() const {
    ArrayRequire(molecule_.coulomb_ && residual_.has_value(),
                 ArrayErrorCode::kLayout);
    return *residual_;
  }

  template <class T>
  void GetJKInto(NDArray<const T, 2> density, NDArray<T, 2> j, NDArray<T, 2> k,
                 EinsumExecutionPolicy execution = {}) const {
    const auto& f = Factors();
    const auto run = [&]<class A>(AoRepresentation rep) {
      GtoRequest request(kGtoBackend, GtoOperator::kCoulomb, rep);
      request.memory_mode = GtoMemoryMode::kAllowExternal;
      WithJK<A, T>(
          Molecule(), request, JKAlgorithm::kInCore, GtoSymmetry::kS1, 1,
          [&](const AOFrame& frame, auto& workspace) {
            const std::array inputs{DensityView<T>{frame, density}};
            const std::array outputs{JKOutput<T>{j, k}};
            workspace.Compute(inputs, outputs);
          },
          execution, Available());
    };
    if constexpr (std::same_as<T, C>) {
      if (!f.large.empty() && density.shape()[0] != f.frame.dimension) {
        run.template operator()<C>(AoRepresentation::kSpinor);
        return;
      }
    }
    run.template operator()<double>(f.representation);
  }

  template <DiracOptions options, RkbCoulomb coulomb>
  void GetJKInto(RkbHamiltonian<options, coulomb> hamiltonian,
                 NDArray<const C, 2> density, NDArray<C, 2> j, NDArray<C, 2> k,
                 EinsumExecutionPolicy execution = {}) const {
    GtoRequest request(kGtoBackend, GtoOperator::kCoulomb,
                       AoRepresentation::kSpinor);
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    WithJK(
        Molecule(), request, JKAlgorithm::kInCore, hamiltonian, 1,
        [&](const AOFrame& frame, auto& workspace) {
          const std::array inputs{DensityView<C>{frame, density}};
          const std::array outputs{JKOutput<C>{j, k}};
          workspace.Compute(inputs, outputs);
        },
        execution, Available());
  }

  template <AO2MOScalar T>
  void AO2MOInto(const AO2MORequest<T, T, T, T>& request, NDArray<T, 4> output,
                 EinsumExecutionPolicy execution = {}) const {
    AO2MOFittedInto(Molecule().View(), request, output, Origin(), Available(),
                    execution);
  }

 private:
  static EinsumExecutionPolicy Execution(const ExecutionContext& context) {
    const auto& policy = context.Policy();
    return {policy.max_threads,
            policy.mode == ExecutionMode::kSerial ? EinsumThreading::kSerial
            : policy.mode == ExecutionMode::kInnerBlas ? EinsumThreading::kGemm
                                                       : EinsumThreading::kAuto,
            policy.blas};
  }

  DF& BuildCDImpl(ExecutionContext* context, double tolerance, DFSpace space,
                  GtoBackend backend, double light_speed) {
    std::shared_ptr<Storage> data;
    CollectivePhase(context, [&] {
      data = Prepare(space, tolerance,
                     context ? context->MemoryLimit() : kMaxAllocation);
      auto& f = data->factors;
      ArrayRequire(std::isfinite(light_speed) && light_speed > 0,
                   ArrayErrorCode::kNumeric);
      BasisHash cd;
      cd.Text("ao-pivoted-cholesky");
      cd.Word(as<std::uint64_t>(backend));
      cd.Word(std::bit_cast<std::uint64_t>(light_speed));
      f.identity = Identity(space, tolerance, cd.Finish());
    });
    auto& f = data->factors;
    if (context && context->Size() > 1) {
      context->MatchWords(
          std::bit_cast<std::array<std::uint64_t, 4>>(f.identity));
    }
    auto& budget = data->budget;
    if (space == DFSpace::kRkb || space == DFSpace::kDirac) {
      data->rkb.emplace(molecule_, backend, tolerance, budget.GetAllocator(),
                        budget.AvailableBytes(), true, .5 / light_speed,
                        context);
      f.rank = data->rkb->Factors().shape()[0];
      f.large = data->rkb->Factors().Storage();
      f.small = data->rkb->SmallFactors().Storage();
    } else {
      data->cd.emplace(molecule_, f.representation, backend, tolerance,
                       budget.GetAllocator(), budget.AvailableBytes(), context);
      f.rank = data->cd->Factors().shape()[0];
      f.spatial = data->cd->Factors().Storage();
    }
    return Publish(std::move(data), space,
                   context ? Execution(*context) : EinsumExecutionPolicy{},
                   context);
  }

  DF& BuildRI(ExecutionContext* context, MoleView auxiliary, DFSpace space,
              double cutoff, EinsumExecutionPolicy execution) {
    std::shared_ptr<Storage> data;
    std::size_t m = 0;
    CollectivePhase(context, [&] {
      data = Prepare(space, cutoff,
                     context ? context->MemoryLimit() : kMaxAllocation);
      auto& f = data->factors;
      const auto aux = MakeAOFrame(auxiliary, f.representation);
      ArrayRequire(aux.dimension > 0, ArrayErrorCode::kShape);
      BasisHash ri;
#ifdef AUTOQC_USE_LIBCINT
      ri.Text("ri-libcint");
#else
      ri.Text("ri-mdgint");
#endif
      for (auto byte : aux.identity) {
        ri.Byte(byte);
      }
      f.identity = Identity(space, cutoff, ri.Finish());
      m = aux.dimension;
    });
    if (context) {
      context->MatchWords(
          std::bit_cast<std::array<std::uint64_t, 4>>(data->factors.identity));
    }
    const auto make = [&]<AoRepresentation rep>() {
#if defined(AUTOQC_USE_LIBCINT) || defined(AUTOQC_USE_MD)
      const auto owner = molecule_.ResourceOwner();
      std::optional<decltype(owner->ReserveExternalBytes(0))> reserved;
      BudgetAllocator<>::Reservation external;
      const auto reserve = [&](std::size_t bytes) {
        auto guard = data->budget.ReserveBytes(bytes);
        ArrayRequire(bool(guard), ArrayErrorCode::kWorkspace);
        external = std::move(guard).Value();
        reserved.emplace(owner->ReserveExternalBytes(bytes));
      };
#ifdef AUTOQC_USE_LIBCINT
      std::optional<GtoDFWorkspace<rep>> source;
      CollectivePhase(context, [&] {
        source.emplace(molecule_.View(), auxiliary, data->budget.GetAllocator(),
                       data->budget.AvailableBytes(), 0, reserve);
      });
#else
      std::optional<MDDFWorkspace<rep>> source;
      CollectivePhase(context, [&] {
        source.emplace(molecule_.View(), auxiliary, data->budget.GetAllocator(),
                       data->budget.AvailableBytes(), reserve);
      });
#endif
      Fit<rep>(*data, *source, space, m, cutoff, execution, context);
#else
      ArrayRequire(false, ArrayErrorCode::kBackend);
#endif
    };
    if (space == DFSpace::kCartesian) {
      make.template operator()<AoRepresentation::kCartesian>();
    } else {
      make.template operator()<AoRepresentation::kSpherical>();
    }
    return Publish(std::move(data), space, execution, context);
  }

  Allocator Origin() const {
    return molecule_.GetAllocator();
  }
  std::size_t Available() const {
    return molecule_.ResourceOwner()->AvailableBytes();
  }
  BasisDigest Identity(DFSpace space, double cutoff,
                       const BasisDigest& source) const {
    BasisHash hash;
    hash.Text("autoqc-coulomb-factors-v1");
    for (auto byte : molecule_.View().state_hash) {
      hash.Byte(byte);
    }
    for (auto byte : source) {
      hash.Byte(byte);
    }
    hash.Word(as<std::uint64_t>(space));
    hash.Word(std::bit_cast<std::uint64_t>(cutoff));
    return hash.Finish();
  }
  std::shared_ptr<Storage> Prepare(DFSpace space, double cutoff,
                                   std::size_t limit = kMaxAllocation) const {
    ArrayRequire(!molecule_.coulomb_ && space <= DFSpace::kDirac,
                 ArrayErrorCode::kLayout);
    ArrayRequire(std::isfinite(cutoff) && cutoff > 0, ArrayErrorCode::kNumeric);
    auto data = std::allocate_shared<Storage>(
        ResourceAllocator<Storage, std::shared_ptr<const MoleOwner>>(
            Origin(), molecule_.ResourceOwner()),
        Origin(), std::min(limit, Available()));
    auto& f = data->factors;
    f.representation = space == DFSpace::kCartesian
                           ? AoRepresentation::kCartesian
                           : AoRepresentation::kSpherical;
    f.frame = MakeAOFrame(molecule_.View(), f.representation);
    ArrayRequire(f.frame.dimension > 0, ArrayErrorCode::kShape);
    return data;
  }

  template <class T>
  static std::span<T> AllocateFactors(Buffer<T>& backing, Allocator alloc,
                                      std::size_t rank, std::size_t cols,
                                      EinsumExecutionPolicy execution) {
    ArrayRequire(rank && cols, ArrayErrorCode::kShape);
    const auto team = RowsTeam(rank, execution, 0, kMaxAllocation);
    auto memory = Buffer<T>::CreateParallel(alloc, ArrayMultiply(rank, cols),
                                            team.outer_workers);
    ArrayRequire(bool(memory), ArrayErrorCode::kWorkspace);
    backing = std::move(memory).Value();
    return backing.Span();
  }
  // For a real auxiliary function, the upper quaternion pair of
  // (a,b) = (alpha-alpha,alpha-beta) is (conj(a),-b).
  template <class T>
  static void CompletePair(T* out, std::size_t n, std::size_t i, std::size_t j,
                           T value) {
    if constexpr (std::same_as<T, C>) {
      out[(j / 2) * n + 2 * i + j % 2] = j % 2 ? -value : std::conj(value);
    } else {
      out[j * n + i] = value;
    }
  }
  // Each rank owns lower shell rows and their conjugate images. Splitting
  // a row into smaller panels does not change its owner or its AO order.
  template <class T, class Source>
  void FitRows(Source& source, NDArray<const double, 2> transform,
               std::span<T> output, EinsumExecutionPolicy execution,
               BudgetAllocator<>& budget, std::span<const std::size_t> prefix,
               std::size_t begin, std::size_t end_shell) {
    constexpr bool spinor = std::same_as<T, C>;
    constexpr auto step = spinor ? 2UZ : 1UZ;
    const auto offsets = source.PrimaryOffsets();
    const auto n = ArrayMultiply(step, offsets.back()),
               square = ArrayMultiply(n, n);
    const auto rank = transform.shape()[0], m = transform.shape()[1];
    const auto tasks = end_shell - begin;
    if (!tasks) {
      return;
    }
    std::size_t block = 0, cache = 0, external = 0;
#ifdef AUTOQC_USE_LIBCINT
    block = spinor ? source.spinor_block_.Size() : source.block_.Size();
    cache = spinor ? source.spinor_cache_.Size() : source.cache_.Size();
#else
    external = source.result_bytes_;
#endif
    const auto available = std::min(budget.AvailableBytes(), Available());
    const auto overhead = ArraySizeAdd(ArrayMultiply(block, sizeof(T)),
                                       ArrayMultiply(cache, sizeof(double)));
    const auto width = ArraySizeAdd(m, rank);
    ArrayRequire(available > overhead, ArrayErrorCode::kWorkspace);
    const auto shell_for = [&](std::size_t task) {
      return end_shell - 1 - task;
    };
    std::size_t columns = 0;
    for (auto t = 0UZ; t < tasks; ++t) {
      const auto h = shell_for(t);
      columns = std::max(columns,
                         step * offsets[h + 1] * (offsets[h + 1] - offsets[h]));
    }
    columns =
        std::min({columns, (available - overhead) / sizeof(T) / width,
                  as<std::size_t>(BlasCapabilities::kIntegerLimit) / step});
    ArrayRequire(columns > 0, ArrayErrorCode::kWorkspace);
    const auto data = ArrayMultiply(width, columns);
    const auto stride = ArraySizeAdd(data, block);
    const auto bytes = ArraySizeAdd(overhead, ArrayMultiply(data, sizeof(T)));
    const auto team =
        RowsTeam(tasks, execution, ArraySizeAdd(bytes, external), available);
    const auto workers = as<std::size_t>(team.outer_workers);
    const auto additional = ArrayMultiply(workers - 1, external);
    const auto reserved =
        molecule_.ResourceOwner()->ReserveExternalBytes(additional);
    const auto allocator = budget.GetAllocator();
    auto panels = GtoAllocate<T>(allocator, ArrayMultiply(stride, workers));
    auto scratch =
        GtoAllocate<double>(allocator, ArrayMultiply(cache, workers));
    WickParallelForTasks(
        tasks, team, [&](int lane, int, auto inner, auto next) {
          inner.blas = execution.blas;
          const BlasThreadScope threads(
              execution.blas.local_thread_override ? inner.max_threads : 0);
          const auto panel =
              panels.Span().subspan(as<std::size_t>(lane) * stride, stride);
          const auto temp =
              scratch.Span().subspan(as<std::size_t>(lane) * cache, cache);
          while (const auto task = next()) {
            const auto shell = shell_for(*task);
            const auto first = step * offsets[shell],
                       end = step * offsets[shell + 1];
            const auto lo = offsets[shell] * end, hi = offsets[shell + 1] * end;
            for (auto pos = lo; pos < hi;) {
              const auto count = std::min(hi - pos, columns);
              const NDArray<T, 2> raw(panel.first(m * count), {m, count});
              source.template ReadPairs<spinor>(
                  pos, end, raw, spinor, temp.data(), panel.data() + data);
              // A real metric acts independently on interleaved real and
              // imaginary parts.
              const auto real = [](std::span<T> values) {
                if constexpr (spinor)
                  return std::span<double>(
                      reinterpret_cast<double*>(values.data()),
                      2 * values.size());
                else
                  return values;
              };
              const auto fitted = panel.subspan(m * count, rank * count);
              MatmulInto(
                  inner, transform,
                  NDArray<const double, 2>(real(panel.first(m * count)),
                                           {m, step * count}),
                  NDArray<double, 2>(real(fitted), {rank, step * count}));
              for (std::size_t q = 0; q < rank; ++q) {
                const auto* src = fitted.data() + q * count;
                if (!prefix.empty()) {
                  std::copy_n(
                      src, count,
                      output.data() + q * square + prefix[shell] + (pos - lo));
                  continue;
                }
                auto* dst = output.data() + q * square;
                for (auto i = 0UZ; i < count;) {
                  const auto mu = (pos + i) / end, nu = (pos + i) % end;
                  const auto length = std::min(end - nu, count - i);
                  std::copy_n(src + i, length, dst + mu * n + nu);
                  for (auto j = nu; j < std::min(nu + length, first); ++j) {
                    CompletePair(dst, n, mu, j, src[i + (j - nu)]);
                  }
                  i += length;
                }
              }
              pos += count;
            }
          }
        });
  }

  static WickTaskTeamPlan RowsTeam(std::size_t tasks,
                                   EinsumExecutionPolicy execution,
                                   std::size_t bytes, std::size_t limit) {
    const bool serial = execution.threading == EinsumThreading::kSerial;
    const bool outer =
        execution.threading != EinsumThreading::kGemm &&
        execution.blas.concurrent_calls == BlasSupport::kSupported &&
        execution.blas.SupportsThreads(1);
    const auto plan =
        WickComputeOuterWorkers(tasks, serial ? 1 : execution.max_threads,
                                outer ? tasks : 1, bytes, limit);
    const auto threads =
        ThreadingPlan{plan.outer_workers,
                      plan.outer_workers > 1 || !execution.blas.SupportsThreads(
                                                    plan.inner_threads)
                          ? 1
                          : plan.inner_threads}
            .ForCurrentTeam(execution.blas, execution.max_threads);
    return {threads.outer_threads, threads.blas_threads};
  }

  template <AoRepresentation rep, class Source>
  void Fit(Storage& data, Source& source, DFSpace space, std::size_t m,
           double cutoff, EinsumExecutionPolicy execution,
           ExecutionContext* context) {
    auto& f = data.factors;
    const auto pairs = ArrayMultiply(f.frame.dimension, f.frame.dimension);
    const auto alloc = data.budget.GetAllocator();
    Buffer<double> gauge;
    // A single eigensolve fixes the same auxiliary gauge even for
    // degenerate eigenvalues. Reuse the input matrix for the transform.
    CollectivePhase(context, [&] {
      ArrayRequire(execution.max_threads > 0, ArrayErrorCode::kThread);
      ArrayRequire(execution.threading <= EinsumThreading::kGemm &&
                       BlasCapabilitiesCompatible(execution.blas),
                   ArrayErrorCode::kBackend);
      gauge = GtoAllocate<double>(alloc, ArrayMultiply(m, m));
      if (!context || context->Rank() == 0) {
        const NDArray<double, 2> matrix(gauge.Span(), {m, m});
        source.MetricInto(matrix);
        const AO2MOMetricWorkspace<double> metric(
            matrix.AsConst(), {f.identity, 1}, alloc,
            data.budget.AvailableBytes(),
            WhiteningOptions{.absolute_cutoff = cutoff, .relative_cutoff = 0},
            1);
        f.rank = metric.Report().rank;
        ArrayRequire(f.rank != 0, ArrayErrorCode::kNumeric);
        std::copy_n(metric.Transform().data(), f.rank * m, gauge.Data());
      }
    });
    if (context) {
      context->Broadcast(std::span(&f.rank, 1), 0);
      context->Broadcast(gauge.Span().first(f.rank * m), 0);
    }
    const NDArray<const double, 2> transform(gauge.Span(), {f.rank, m});
    const auto fill = [&]<class T>(Buffer<T>& storage, std::size_t columns) {
      constexpr auto step = std::same_as<T, double> ? 1UZ : 2UZ;
      const auto offsets = source.PrimaryOffsets();
      const auto n = step * offsets.back();
      Buffer<std::size_t> prefix;
      std::span<T> buffer;
      const auto ranks = context ? as<std::size_t>(context->Size()) : 1UZ;
      const auto owner = context ? as<std::size_t>(context->Rank()) : 0UZ;
      // The cumulative lower shell areas give contiguous owner ranges.
      const auto cut = [&](std::size_t r) {
        if (!r) {
          return 0UZ;
        }
        if (r == ranks) {
          return offsets.size() - 1;
        }
        const auto rows = prefix.Span();
        const auto at =
            rows.back() / ranks * r + std::min(r, rows.back() % ranks);
        const auto i = as<std::size_t>(
            std::lower_bound(rows.begin(), rows.end(), at) - rows.begin());
        return i && at - rows[i - 1] < rows[i] - at ? i - 1 : i;
      };
      CollectivePhase(context, [&] {
        buffer = AllocateFactors<T>(storage, alloc, f.rank, columns, execution);
        if (ranks > 1) {
          prefix = GtoAllocate<std::size_t>(alloc, offsets.size());
          auto rows = prefix.Span();
          for (auto h = 1UZ; h < rows.size(); ++h) {
            rows[h] =
                rows[h - 1] + step * offsets[h] * (offsets[h] - offsets[h - 1]);
          }
        }
        FitRows(source, transform, buffer, execution, data.budget,
                prefix.Span(), cut(owner), cut(owner + 1));
      });
      if (ranks > 1) {
        const auto rows = prefix.Span();
        ShareFittedRows(*context, alloc, buffer, f.rank, columns,
                        [&](auto r) { return rows[cut(r)]; });
        // Expand backwards inside each independently writable Q plane.
        context->ForEach(f.rank, [&](std::size_t q, WorkerContext) {
          auto* out = buffer.data() + q * columns;
          for (auto h = rows.size() - 1; h > 0; --h) {
            const auto end = step * offsets[h], first = offsets[h - 1];
            for (auto i = offsets[h]; i-- > first;) {
              const auto* src = out + rows[h - 1] + (i - first) * end;
              if (src != out + i * n) {
                std::copy_backward(src, src + end, out + i * n + end);
              }
            }
          }
          for (auto h = 1UZ; h < rows.size(); ++h) {
            const auto first = step * offsets[h - 1];
            for (auto i = offsets[h - 1]; i < offsets[h]; ++i) {
              for (auto j = 0UZ; j < first; ++j) {
                CompletePair(out, n, i, j, out[i * n + j]);
              }
            }
          }
        });
      }
      return buffer;
    };
    f.spatial = fill(data.spatial, pairs);
    if constexpr (rep == AoRepresentation::kSpherical) {
      if (space == DFSpace::kRkb || space == DFSpace::kDirac) {
        if constexpr (requires { source.PrepareSpinor(); }) {
          CollectivePhase(context, [&] { source.PrepareSpinor(); });
        }
        // Stage the independent SS row in the future LL buffer, then
        // couple it in Spinors before filling LL. No extra factor array.
        fill(data.large, ArrayMultiply(pairs, 4));
      }
    }
  }

  // The spin-free SS pair is the scalar Pauli component in the uncoupled
  // frame. It shares the LL/SS auxiliary gauge even for joint RKB pivots.
  void Spinors(Storage& data, DFSpace space,
               EinsumExecutionPolicy execution) const {
    auto& f = data.factors;
    const auto alloc = data.budget.GetAllocator();
    const auto n = f.frame.dimension, m = ArrayMultiply(2, n),
               square = ArrayMultiply(m, m);
    enum class Action : std::uint8_t { kExpand, kTrace, kPauli };
    const bool joint = f.spatial.empty();
    std::span<C> large, spin_free, coupled;
    std::span<double> spatial;
    if (joint) {
      spatial = AllocateFactors<double>(data.spatial, alloc, f.rank, square / 4,
                                        execution);
      f.spatial = spatial;
    } else if (data.large.Size()) {
      coupled =
          AllocateFactors<C>(data.small, alloc, f.rank, square, execution);
      large = data.large.Span();
      f.small = coupled;
      f.large = large;
    } else {
      large = AllocateFactors<C>(data.large, alloc, f.rank, square, execution);
      f.large = large;
    }
    if (space == DFSpace::kRkb) {
      spin_free =
          AllocateFactors<C>(data.scalar, alloc, f.rank, square, execution);
      f.spin_free = spin_free;
    }
    auto angular = GtoAllocate<C>(alloc, square);
    const NDArray<C, 2> u(angular.Span(), {m, m});
    GtoMolecularSpinorTransformInto(molecule_.View(), u, alloc);
    // A column contains at most two real harmonics per spin. Conversely
    // a real harmonic couples to ±m in each of the two kappa branches.
    struct AngularRow {
      std::array<std::size_t, 4> index{};
      std::array<C, 4> value{};
      std::size_t count = 0;
      void Add(std::size_t k, C z) {
        ArrayRequire(count < index.size(), ArrayErrorCode::kLayout);
        index[count] = k;
        value[count++] = z;
      }
    };
    std::vector<AngularRow, ResourceAllocator<AngularRow>> support(
        ArrayMultiply(2, m), ResourceAllocator<AngularRow>(alloc));
    const auto forward = std::span(support).first(m),
               backward = std::span(support).last(m);
    for (auto i = 0UZ; i < m; ++i) {
      for (auto j = 0UZ; j < m; ++j) {
        const C z = u.data()[i * m + j];
        if (z != C{}) {
          forward[i].Add(j, z);
          backward[j].Add(i, std::conj(z));
        }
      }
    }
    angular = {};
    f.large_from_spatial = !joint;
    auto order = GtoAllocate<std::size_t>(alloc, joint ? 0 : m);
    if (!joint) {
      SpinorKramersOrderInto(molecule_.View(), order.Span());
    }
    const auto partner = order.Span();
    const auto stride =
        joint || !spin_free.empty() ? ArraySizeAdd(m, square / 4) : m;
    const auto team =
        RowsTeam(f.rank, execution, ArrayMultiply(stride, sizeof(C)),
                 std::min(Available(), data.budget.AvailableBytes()));
    auto work = GtoAllocate<C>(
        alloc, ArrayMultiply(as<std::size_t>(team.outer_workers), stride));
    WickParallelForTasks(f.rank, team, [&](int w, int, auto, auto next) {
      const auto part =
          work.Span().subspan(as<std::size_t>(w) * stride, stride);
      const BlasThreadScope threads(
          execution.blas.local_thread_override ? team.inner_threads : 0);
      while (const auto task = next()) {
        const auto q = *task;
        auto* scalar = part.data() + m;
        // The uncoupled scalar operator has only two identical spin blocks.
        // For the inverse transform only their trace is needed.
        const auto transform = [&]<Action action>(const auto* src, C* dst) {
          constexpr bool expand = action != Action::kTrace;
          const auto rows = expand ? backward : forward;
          const auto width = expand ? n : m;
          // Real scalar and Pauli rows commute with time reversal. The
          // inverse trace and general complex input need both partners.
          constexpr bool pair =
              action == Action::kPauli ||
              (action == Action::kExpand &&
               std::is_same_v<std::remove_cvref_t<decltype(*src)>, double>);
          auto* temp = part.data();
          // Finite angular coefficients. Keep the Cartesian products visible
          // to the vectorizer in the interleaved Pauli loop.
          const auto product = [](C a, C b) {
            return C{a.real() * b.real() - a.imag() * b.imag(),
                     a.real() * b.imag() + a.imag() * b.real()};
          };
          for (auto ii = 0UZ; ii < (pair ? n : m); ++ii) {
            const auto i = pair ? partner[ii] : ii;
            const auto& row = rows[i];
            std::fill_n(temp, m, C{});
            for (auto k = 0UZ; k < row.count; ++k) {
              const auto h = row.index[k];
              if constexpr (action == Action::kPauli) {
                const auto* from = src + (h % n) * m;
                const auto z = row.value[k];
                if (h < n) {
                  for (auto j = 0UZ; j < n; ++j) {
                    temp[j] += product(z, from[2 * j]);
                    temp[j + n] += product(z, from[2 * j + 1]);
                  }
                } else {
                  // The beta row is (-conj(b),conj(a)).
                  for (auto j = 0UZ; j < n; ++j) {
                    temp[j] -= product(z, std::conj(from[2 * j + 1]));
                    temp[j + n] += product(z, std::conj(from[2 * j]));
                  }
                }
              } else {
                const auto* from = src + (h % width) * width;
                auto* to = temp + (h / width) * width;
                const auto add = [&](auto z) {
                  for (auto j = 0UZ; j < width; ++j)
                    to[j] += z * from[j];
                };
                auto z = row.value[k];
                if (z.imag() == 0.)
                  add(z.real());
                else
                  add(z);
              }
            }
            const auto eval = [&](auto j) {
              const auto& col = rows[j];
              C sum{};
              for (auto k = 0UZ; k < col.count; ++k) {
                sum += product(temp[col.index[k]], std::conj(col.value[k]));
              }
              return sum;
            };
            if constexpr (pair) {
              auto* r = dst + i * m;
              auto* t = dst + partner[n + ii] * m;
              for (auto j = 0UZ; j < n; ++j) {
                const auto a = partner[j], b = partner[n + j];
                const auto x = eval(a), y = eval(b);
                r[a] = x;
                r[b] = y;
                t[a] = -std::conj(y);
                t[b] = std::conj(x);
              }
            } else {
              const auto first = expand || i < n ? 0UZ : n;
              const auto last = expand ? m : first + n;
              for (auto j = first; j < last; ++j) {
                const auto sum = eval(j);
                if constexpr (expand)
                  dst[i * m + j] = sum;
                else if (i < n)
                  dst[i * n + j] = .5 * sum;
                else
                  dst[(i - n) * n + j - n] += .5 * sum;
              }
            }
          }
        };
        if (!coupled.empty()) {
          const auto* raw = large.data() + q * square;
          transform.template operator()<Action::kPauli>(
              raw, coupled.data() + q * square);
          if (!spin_free.empty()) {
            for (auto k = 0UZ; k < n * n; ++k) {
              scalar[k] = raw[2 * k].real();
            }
          }
        }
        if (joint) {
          transform.template operator()<Action::kTrace>(
              f.large.data() + q * square, scalar);
          for (auto k = 0UZ; k < n * n; ++k)
            spatial.data()[q * n * n + k] = scalar[k].real();
        } else {
          transform.template operator()<Action::kExpand>(
              f.spatial.data() + q * n * n, large.data() + q * square);
        }
        if (!spin_free.empty()) {
          if (joint) {
            transform.template operator()<Action::kTrace>(
                f.small.data() + q * square, scalar);
          }
          transform.template operator()<Action::kExpand>(
              scalar, spin_free.data() + q * square);
        }
      }
    });
  }
  DF& Publish(std::shared_ptr<Storage> data, DFSpace space,
              EinsumExecutionPolicy execution = {},
              ExecutionContext* context = nullptr) {
    ArrayRequire(data->factors.rank != 0, ArrayErrorCode::kNumeric);
    if (space == DFSpace::kSpinor || space == DFSpace::kRkb ||
        space == DFSpace::kDirac) {
      CollectivePhase(context, [&] { Spinors(*data, space, execution); });
    }
    if (data->rkb) {
      residual_ = data->rkb->MaxResidual();
    } else if (data->cd) {
      residual_ = data->cd->MaxResidual();
    }
    const auto* view = &data->factors;
    molecule_.coulomb_ =
        std::shared_ptr<const CoulombFactors>(std::move(data), view);
    return *this;
  }
  Mole molecule_;
  std::optional<double> residual_;
};
}  // namespace autoqc
#endif  // AUTOQC_DF_HPP
