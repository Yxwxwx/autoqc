#ifndef AUTOQC_SCF_JK_HPP
#define AUTOQC_SCF_JK_HPP

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "autoqc/wick_factors.hpp"
#include "mol/basis.hpp"
#include "mol/gto.hpp"
#include "mol/gto_backend.hpp"
#include "mol/mole.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/einsum.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/resources.hpp"
#include "utils/simd.hpp"
#include "utils/symmetry.hpp"
#include "utils/threading.hpp"
#include "utils/timer.hpp"

namespace autoqc {

enum class JKAlgorithm : std::uint8_t { kInCore, kDirect };

// Borrowed s4 matrix of unscaled spherical Coulomb integrals at the backend's
// default screening. The pair matrix has exact pair exchange symmetry.
struct SCFSphericalCoulombView {
  AOFrame frame{};
  GtoBackend backend = GtoBackend::kMd;
  std::span<const double> pairs;
};
enum class JKIntegralOrder : std::uint8_t { kNative, kPairExchange };
// Reserve projected exchange only for SCF builds that can supply occupied
// orbitals. Matrix-only JK clients keep their original density kernels.
enum class JKPairing : std::uint8_t { kGeneral, kKramers };
struct JKProjection {
  std::size_t columns = 0;
  bool rkb = false;
  JKPairing pairing = JKPairing::kGeneral;
};
enum class DensitySymmetry : std::uint8_t { kGeneral, kHermitian };

template <class T>
struct JKOccupied {
  NDArray<const T, 2> columns;
  double weight = 0;
  void PackInto(NDArray<T, 2> dst) const {
    const auto n = columns.shape()[1];
    CopyInto(columns.SliceAxis(0, NDArraySlice::Range(0, dst.shape()[0])),
             dst.SliceAxis(1, NDArraySlice::Range(0, n)));
    if (n < dst.shape()[1]) {
      FillInto(dst.SliceAxis(1, NDArraySlice::Range(n, dst.shape()[1])), T{});
    }
  }
};
template <class T>
struct DensityView {
  AOFrame frame;
  NDArray<const T, 2> matrix;
  DensitySymmetry symmetry = DensitySymmetry::kGeneral;
  std::uint64_t version = 0;
  // Optional borrowed certificate D = weight * columns * columns†.
  const JKOccupied<T>* occupied = nullptr;
};
template <class T>
struct JKOutput {
  NDArray<T, 2> j, k;
};
// Half-open canonical task sequence; disjoint sequences sum to the full JK.
struct JKTaskRange {
  std::size_t begin = 0, end = 0, step = 1;
  bool operator==(const JKTaskRange&) const = default;

  std::size_t Count() const {
    ArrayRequire(begin <= end && step > 0, ArrayErrorCode::kShape);
    return (end - begin) / step + ((end - begin) % step != 0);
  }
  // Result indices are relative to the contiguous group's origin.
  JKTaskRange Intersect(JKTaskRange group) const {
    (void)Count();
    ArrayRequire(group.begin <= group.end && group.step == 1,
                 ArrayErrorCode::kShape);
    const auto first = std::max(begin, group.begin);
    const auto last = std::min(end, group.end);
    if (first >= last) {
      return {0, 0, step};
    }
    const auto remainder = (first - begin) % step;
    const auto shift = remainder ? step - remainder : 0;
    return shift < last - first ? JKTaskRange{first + shift - group.begin,
                                              last - group.begin, step}
                                : JKTaskRange{0, 0, step};
  }
};
struct JKReport {
  std::size_t integral_batches = 0, shell_quartets = 0;
  double wall_seconds = 0;
};

// A prefix of one fixed shell stream. BeginSweep and FinishSweep bracket
// the complete stream, including all RKB kernels in their visitation order.
template <class A>
class JKShellBlockCache {
 public:
  explicit JKShellBlockCache(Buffer<A> values) : values_(std::move(values)) {}

  void BeginSweep() {
    cursor_ = 0;
    limit_ = ready_ ? used_ : values_.Size();
  }

  std::span<A> Next(std::size_t elements) {
    if (elements > limit_ - cursor_) {
      limit_ = cursor_;
      return {};
    }
    auto block = values_.Span().subspan(cursor_, elements);
    cursor_ += elements;
    return block;
  }

  bool Ready() const {
    return ready_;
  }

  void FinishSweep() {
    if (!ready_) {
      used_ = cursor_;
      ready_ = true;
    }
  }

 private:
  Buffer<A> values_;
  std::size_t cursor_ = 0, limit_ = 0, used_ = 0;
  bool ready_ = false;
};

// Common caller-boundary validation; implementation scratch is checked by the
// owning workspace. General densities are never projected to Hermitian form.
template <class T>
void CheckJKBindings(const AOFrame& frame, std::size_t rhs,
                     std::span<const DensityView<T>> densities,
                     std::span<const JKOutput<T>> outputs, bool with_j,
                     bool with_k, GtoWrite write) {
  ArrayRequire(densities.size() == rhs && outputs.size() == rhs &&
                   write <= GtoWrite::kAccumulate,
               ArrayErrorCode::kShape);
  const std::array shape{frame.dimension, frame.dimension};
  for (const auto& density : densities) {
    ArrayRequire(density.frame == frame &&
                     std::ranges::equal(density.matrix.shape(), shape) &&
                     density.symmetry <= DensitySymmetry::kHermitian,
                 ArrayErrorCode::kLayout);
    if (const auto* occ = density.occupied) {
      ArrayRequire(occ->columns.shape()[0] == shape[0] &&
                       occ->columns.shape()[1] &&
                       occ->columns.shape()[1] <= shape[0] &&
                       (occ->weight == 1 || occ->weight == 2),
                   ArrayErrorCode::kShape);
    }
    const auto check_finite = [](auto values) {
      for (auto i = 0UZ; i < values.shape()[0]; ++i) {
        for (auto j = 0UZ; j < values.shape()[1]; ++j) {
          const auto value = values.At({i, j});
          ArrayRequire(std::isfinite(std::real(value)) &&
                           std::isfinite(std::imag(value)),
                       ArrayErrorCode::kNumeric);
        }
      }
    };
    check_finite(density.matrix);
    if (density.occupied) {
      check_finite(density.occupied->columns);
    }
  }
  const auto check = [&](const auto& output, std::size_t h, bool is_j) {
    ArrayRequire(
        !output.IsConjugated() && std::ranges::equal(output.shape(), shape),
        ArrayErrorCode::kLayout);
    ArrayCheckOutput(output);
    ArrayCheckScratch(densities, output);
    ArrayCheckScratch(outputs, output);
    for (const auto& density : densities) {
      ArrayCheckOutput(output, density.matrix);
      if (const auto* occ = density.occupied) {
        ArrayCheckScratch(std::span(occ, 1), output);
        ArrayCheckOutput(output, occ->columns);
      }
    }
    for (std::size_t g = 0; g <= h; ++g) {
      if (with_j && (g < h || !is_j)) {
        ArrayCheckOutput(output, outputs[g].j);
      }
      if (with_k && g < h) {
        ArrayCheckOutput(output, outputs[g].k);
      }
    }
  };
  for (std::size_t h = 0; h < rhs; ++h) {
    if (with_j) {
      check(outputs[h].j, h, true);
    }
    if (with_k) {
      check(outputs[h].k, h, false);
    }
  }
}

template <class T, std::size_t rank>
void CheckJKMoleculeOutput(MoleView molecule, NDArray<T, rank> output) {
  CheckGtoMoleculeOutput(molecule, output);
}

// Slice a square two-component matrix without losing stride or conjugation.
template <class T>
NDArray<T, 2> SpinorBlock(NDArray<T, 2> matrix, std::size_t row,
                          std::size_t column) {
  const auto n = matrix.shape()[0];
  ArrayRequire(n == matrix.shape()[1] && n % 2 == 0 && row < 2 && column < 2,
               ArrayErrorCode::kLayout);
  const auto m = as<std::ptrdiff_t>(n / 2);
  const std::array slices{
      NDArraySlice::Range(as<std::ptrdiff_t>(row) * m,
                          as<std::ptrdiff_t>(row + 1) * m),
      NDArraySlice::Range(as<std::ptrdiff_t>(column) * m,
                          as<std::ptrdiff_t>(column + 1) * m)};
  std::array<std::size_t, 2> shape{};
  std::array<std::ptrdiff_t, 2> strides{};
  const auto view = matrix.Slice(slices, shape, strides);
  return {view.Storage(), shape, strides, view.Origin(), view.IsConjugated()};
}

// Expert preparation borrows immutable molecule data. The molecule, allocator
// and plan must outlive its workspaces. Raw RKB kernels retain GtoRequest's
// unscaled conventions; the Hamiltonian layer applies physical factors once.
template <class A>
class JKPlan {
 public:
  // A nonzero native_rhs binds the in-core plan to a native SCF contraction.
  // Leave it zero for clients requiring IntegralView() or arbitrary RHS.
  JKPlan(MoleView molecule, GtoRequest request, JKAlgorithm algorithm,
         GtoSymmetry storage, Allocator allocator, ExecutionContext& context,
         std::size_t byte_limit = kMaxAllocation,
         std::span<const A> borrowed_pairs = {}, std::size_t native_rhs = 0)
      : molecule_(molecule),
        frame_(MakeAOFrame(molecule, request.representation)),
        algorithm_(algorithm),
        storage_(storage),
        limit_(std::min(byte_limit, MoleMemoryBytes(molecule.max_memory))),
        budget_(allocator, limit_),
        integrals_(CheckRequest(request, algorithm), molecule, storage,
                   budget_.GetAllocator(), limit_),
        borrowed_pairs_(borrowed_pairs) {
    if (HasBorrowedPairs()) {
      // A borrowed s4 buffer carries no fitting identity.
      ArrayRequire(
          !molecule_.coulomb && algorithm == JKAlgorithm::kInCore &&
              request.op == GtoOperator::kCoulomb &&
              request.representation == AoRepresentation::kSpherical &&
              storage == GtoSymmetry::kS4 &&
              borrowed_pairs_.size() == ArrayProduct(integrals_.Shape()),
          ArrayErrorCode::kLayout);
      return;
    }
    if (Fitted()) {
      return;
    }
    if (algorithm == JKAlgorithm::kInCore) {
      // An SCF binding knows the native RHS count. Store the equivalent
      // spherical s8 in its workspace, never a second, complex s1 tensor.
      if (native_rhs == 1 && SupportsSphericalCoulomb()) {
        spherical_cache_ = true;
        return;
      }
      const auto count = ArrayProduct(integrals_.Shape());
      ArrayRequire(ArraySizeAdd(MetadataBytes(),
                                ArrayMultiply(count, sizeof(A))) <= limit_,
                   ArrayErrorCode::kWorkspace);
      // Whole-tensor Into assigns every element, including screened zeros.
      auto values =
          Buffer<A>::CreateForOverwrite(budget_.GetAllocator(), count);
      if (!values) {
        throw std::bad_alloc();
      }
      values_ = std::move(values).Value();
      if constexpr (std::is_same_v<A, double>) {
        const auto& policy = context.Policy();
        if (request.backend == GtoBackend::kLibcint &&
            request.op == GtoOperator::kCoulomb &&
            storage == GtoSymmetry::kS8 &&
            values_.Bytes() >= 256UZ * 1024 * 1024 && context.Size() == 1 &&
            policy.mode == ExecutionMode::kOuterParallel &&
            policy.max_threads > 1) {
          // Contiguous first touch avoids competing faults from shell writes.
          // This is a tuning grain, not a required system page size.
          constexpr auto kStep = 4096UZ / sizeof(A);
          const auto touches = count / kStep + (count % kStep != 0);
          const auto workers = as<std::size_t>(policy.max_threads);
          context.ForEach(workers, [&](std::size_t w, WorkerContext&) {
            const auto chunk = touches / workers, remainder = touches % workers;
            const auto begin = w * chunk + std::min(w, remainder);
            const auto end = begin + chunk + (w < remainder);
            for (auto i = begin; i < end; ++i) {
              values_.Span()[i * kStep] = 0.;
            }
          });
          values_.Span().back() = 0.;
        }
      }
      std::array<std::ptrdiff_t, 4> strides{};
      const auto active = std::span(strides).first(integrals_.Shape().size());
      ContiguousStrides(integrals_.Shape(), active, ArrayOrder::kRowMajor);
      const NDArray<A> output(values_.Span(), integrals_.Shape(), active);
      integrals_.Into(molecule, output, budget_.GetAllocator(), context);
    }
  }
  JKPlan(const JKPlan&) = delete;
  JKPlan& operator=(const JKPlan&) = delete;
  ~JKPlan() = default;
  const AOFrame& Frame() const {
    return frame_;
  }
  JKAlgorithm Algorithm() const {
    return algorithm_;
  }
  std::size_t Limit() const {
    return limit_;
  }
  std::size_t PayloadBytes() const {
    return values_.Bytes();
  }
  bool HasBorrowedPairs() const {
    return !borrowed_pairs_.empty();
  }
  std::size_t ControlledBytes() const {
    return budget_.Stats().live_bytes;
  }
  std::size_t MetadataBytes() const {
    return ArraySizeAdd(sizeof(*this), integrals_.MetadataBytes());
  }
  const GtoPlan& Integrals() const {
    return integrals_;
  }
  MoleView Molecule() const {
    return molecule_;
  }
  bool Fitted() const {
    // A Schwarz mask acts on whole quartets and cannot be applied per Q.
    const auto& request = integrals_.Request();
    return molecule_.coulomb && IsFittedCoulomb(request.op) &&
           request.schwarz_cutoff == 0;
  }
  bool SphericalCache() const {
    return spherical_cache_;
  }
  bool SupportsSphericalCoulomb() const {
    const auto& request = integrals_.Request();
    return frame_.dimension >= 24 && request.op == GtoOperator::kCoulomb &&
           request.representation == AoRepresentation::kSpinor &&
           request.precision == GtoPrecision::kBinary64 &&
           request.derivative_order == 0 && request.components == 1 &&
           request.schwarz_cutoff == 0;
  }
  bool RealCoulomb() const {
    return integrals_.Request().op == GtoOperator::kCoulomb &&
           integrals_.Request().representation != AoRepresentation::kSpinor;
  }
  SymmetryView<const A> IntegralView() const {
    ArrayRequire(
        !Fitted() && !spherical_cache_ && algorithm_ == JKAlgorithm::kInCore,
        ArrayErrorCode::kLayout);
    std::array<std::ptrdiff_t, 4> strides{};
    const auto active = std::span(strides).first(integrals_.Shape().size());
    ContiguousStrides(integrals_.Shape(), active, ArrayOrder::kRowMajor);
    const NDArray<const A> payload(
        HasBorrowedPairs() ? borrowed_pairs_ : values_.Span(),
        integrals_.Shape(), active);
    const auto space = Space();
    const std::array spaces{space, space, space, space};
    return SymmetryView<const A>::Trusted(
        payload, spaces,
        RealCoulomb() ? ArraySymmetry::kCoulomb : ArraySymmetry::kNone,
        storage_ == GtoSymmetry::kS1   ? SymmetryLayout::kDense
        : storage_ == GtoSymmetry::kS4 ? SymmetryLayout::kPairs
                                       : SymmetryLayout::kPairTriangle);
  }
  IndexSpace Space() const {
    // Planner-local labels; full scientific identity is checked at the
    // boundary.
    return {1, 0, frame_.dimension};
  }

 private:
  static GtoRequest CheckRequest(GtoRequest request, JKAlgorithm algorithm) {
    static_assert(std::is_same_v<A, double> ||
                  std::is_same_v<A, std::complex<double>>);
    ArrayRequire(algorithm <= JKAlgorithm::kDirect &&
                     GtoRank(request.op) == 4 && request.components == 1 &&
                     (request.representation == AoRepresentation::kSpinor) ==
                         std::is_same_v<A, std::complex<double>>,
                 ArrayErrorCode::kLayout);
    ArrayRequire(request.backend == GtoBackend::kLibcint ||
                     request.backend == GtoBackend::kMd,
                 ArrayErrorCode::kBackend);
    return request;
  }
  MoleView molecule_;
  AOFrame frame_;
  JKAlgorithm algorithm_;
  GtoSymmetry storage_;
  std::size_t limit_;
  BudgetAllocator<true> budget_;
  GtoPlan integrals_;
  Buffer<A> values_;
  std::span<const A> borrowed_pairs_;
  bool spherical_cache_ = false;
};

// One shape for all Wick calls. Borrow full panels and pad the immutable
// tail once, using the value-initialized storage of the workspace.
template <class A, class T>
class FittedJK {
  template <class, class>
  friend class JKWorkspace;
  // RKB terms run serially. LL and SS each need at most one padded
  // tail, and only one Wick workspace is live at a time.
  struct Panels {
    explicit Panels(Allocator origin) : allocator(origin) {}
    void Prepare() {
      if (!work.Size()) {
        ArrayRequire(dense <= allocator.AvailableBytes() / sizeof(A),
                     ArrayErrorCode::kWorkspace);
        work = GtoAllocate<A>(allocator, dense);
      }
      ArrayRequire(work.Size() >= dense, ArrayErrorCode::kWorkspace);
    }
    Allocator allocator;
    Buffer<A> data, work;
    std::array<const A*, 2> sources{};
    std::size_t dense = 0;
  };

 public:
  ~FittedJK() = default;
  FittedJK(const FittedJK&) = delete;
  FittedJK& operator=(const FittedJK&) = delete;

  static constexpr std::size_t TileRows(std::size_t n, std::size_t rank) {
    ArrayRequire(rank != 0, ArrayErrorCode::kShape);
    // Balance large panels in groups of eight, independent of local thread
    // counts. Retain the original reduction order for small real panels
    // (16 matrices below 128 AOs occupy less than 2 MiB).
    const auto tasks =
        rank <= 128 ? 1 + (rank - 1) / 16 : 8 * (1 + (rank - 1) / 128);
    return std::same_as<T, double> && n < 128 ? std::min(rank, 16UZ)
                                              : 1 + (rank - 1) / tasks;
  }
  static constexpr TensorMemoryPlan<A, 4> FactorWorkspace(std::size_t n,
                                                          std::size_t rank,
                                                          bool mixed) {
    const auto tile = TileRows(n, rank);
    const auto padded = rank % tile ? tile : 0UZ;
    TensorMemoryPlan<A, 4> plan;
    for (auto rows : {padded, mixed ? padded : 0UZ, 1UZ, 1UZ}) {
      plan.Add(std::array{rows, n, n}, alignof(A));
    }
    return plan;
  }
  // Private values and Wick scratch for one projected lane. The three
  // charges follow the LL and optional SS products. Gram may pack both.
  static constexpr TensorMemoryPlan<A, 2> ProjectionWorkspace(std::size_t n,
                                                              std::size_t tile,
                                                              std::size_t cols,
                                                              bool paired) {
    const auto matrices = ArrayProduct(std::array{paired ? 5UZ : 2UZ, n, n});
    const auto panels =
        ArraySizeAdd(3, ArrayProduct(std::array{paired ? 2UZ : 1UZ, n, cols}));
    TensorMemoryPlan<A, 2> plan;
    plan.Add(std::array{ArraySizeAdd(matrices, ArrayMultiply(tile, panels))},
             alignof(A));
    plan.Add(std::array{2UZ, tile, n, cols}, alignof(A));
    return plan;
  }
  FittedJK(const JKPlan<A>& plan, JKIntegralOrder order, Allocator allocator,
           EinsumExecutionPolicy execution, std::size_t limit,
           JKProjection input, Panels* joint = nullptr)
      : factors_(CoulombPairFactors<A>(*plan.Molecule().coulomb,
                                       plan.Integrals().Request().op)),
        n_(plan.Frame().dimension),
        rank_(factors_.first.shape()[0]),
        square_(ArrayMultiply(n_, n_)),
        local_(allocator),
        panels_(joint ? *joint : local_) {
    if (order == JKIntegralOrder::kPairExchange) {
      std::swap(factors_.first, factors_.second);
    }
    tile_ = TileRows(n_, rank_);
    const auto tail = rank_ % tile_;
    const bool shared = factors_.first.data() == factors_.second.data();
    const auto matrix = FactorWorkspace(n_, rank_, joint || !shared);
    auto& data = panels_.data;
    if (!data.Size()) {
      ArrayRequire(matrix.Bytes() <= panels_.allocator.AvailableBytes(),
                   ArrayErrorCode::kWorkspace);
      data = GtoAllocate<A>(panels_.allocator, matrix.elements);
    }
    const auto last_panel = [&](auto source) {
      if (!tail) {
        return source.SliceAxis(0, NDArraySlice::Range(0, tile_));
      }
      auto& keys = panels_.sources;
      const auto slot = keys[0] && keys[0] != source.data() ? 1UZ : 0UZ;
      const auto buffer = matrix.Bind(data.Span(), slot);
      if (!keys[slot]) {
        keys[slot] = source.data();
        std::copy_n(source.data() + (rank_ - tail) * square_, tail * square_,
                    buffer.data());
      }
      ArrayRequire(keys[slot] == source.data(), ArrayErrorCode::kLayout);
      return NDArray<const A, 3>(buffer, {tile_, n_, n_});
    };
    left_ = last_panel(factors_.first);
    right_ = shared ? left_ : last_panel(factors_.second);
    density_ = {matrix.Bind(data.Span(), 2), {n_, n_}};
    result_ = {matrix.Bind(data.Span(), 3), {n_, n_}};
    if constexpr (!std::same_as<A, T>) {
      // Avoid starting a team for each small real/imaginary block.
      if (n_ <= 32 && execution.threading == EinsumThreading::kAuto) {
        execution.max_threads = 1;
      }
    }
    const auto inputs = Bindings();
    j_.emplace(allocator, inputs, result_.AsDynamic(), limit, execution);
    k_.emplace(allocator, inputs, result_.AsDynamic(), limit, execution);
    panels_.dense = std::max(
        {panels_.dense, j_->WorkspaceElements(), k_->WorkspaceElements()});
    if constexpr (std::same_as<A, T>) {
      if (input.columns && input.columns <= n_ / 2 &&
          plan.Integrals().Request().op == GtoOperator::kCoulomb) {
        // The real LL transform is optional. Retry the original projection
        // first if even its small rotation and tail do not fit the budget.
        const auto mol = plan.Molecule();
        bool real = std::same_as<A, std::complex<double>> && input.rkb &&
                    n_ >= 48 && mol.coulomb->large_from_spatial;
        bool kr = std::same_as<A, std::complex<double>> &&
                  input.pairing == JKPairing::kKramers &&
                  input.columns % 2 == 0 && mol.coulomb->large_from_spatial;
        for (;;) {
          try {
            projected_.emplace(*this, mol, allocator,
                               kr ? input.columns / 2 : input.columns,
                               input.rkb, real, kr, limit, execution);
            return;
          } catch (const ArrayError& e) {
            if (e.Code() != ArrayErrorCode::kWorkspace) {
              throw;
            }
            panels_.work = {};
          } catch (const std::bad_alloc&) {
            panels_.work = {};
          }
          if (!real && !kr) {
            break;
          }
          real = false;
          kr = false;
        }
      }
    }
    if (!joint) {
      panels_.Prepare();
    }
  }
  std::size_t OccupiedColumns() const {
    return projected_ ? projected_->columns.shape()[1] *
                            (projected_->paired_columns ? 2 : 1)
                      : 0;
  }
  bool CanProject(const JKOccupied<A>& occupied) const {
    const auto c = occupied.columns;
    if (!projected_ || c.shape()[1] > OccupiedColumns()) {
      return false;
    }
    if constexpr (std::same_as<A, std::complex<double>>) {
      if (projected_->paired_columns) {
        const auto order = projected_->order.Span();
        const auto n = c.shape()[1];
        return n == OccupiedColumns() &&
               SpinorHasKramersPartners(
                   c.SliceAxis(1, NDArraySlice::Range(0, n, 2)),
                   c.SliceAxis(1, NDArraySlice::Range(1, n, 2)), order);
      }
    }
    return true;
  }
  void SplitChannels() {
    split_ = true;
  }
  std::size_t Tasks() const {
    return 1 + (rank_ - 1) / tile_;
  }
  void Compute(std::span<const DensityView<T>> densities, std::span<T> j,
               std::span<T> k, bool with_j, bool with_k, JKTaskRange range) {
    if (with_j) {
      std::ranges::fill(j, T{});
    }
    if (with_k) {
      std::ranges::fill(k, T{});
    }
    if constexpr (std::same_as<A, T>) {
      if (with_j && with_k && projected_ &&
          std::ranges::all_of(densities, [&](const auto& d) {
            return d.occupied && CanProject(*d.occupied);
          })) {
        for (auto h = 0UZ; h < densities.size(); ++h) {
          const auto block = [&](auto values) {
            // JKWorkspace stores [p,q,channel] with the channel contiguous.
            const auto stride = as<std::ptrdiff_t>(densities.size());
            return NDArray<A, 2>(values, {n_, n_},
                                 {as<std::ptrdiff_t>(n_) * stride, stride}, h);
          };
          ComputeOccupied(*densities[h].occupied, {block(j), block(k)}, range);
        }
        return;
      }
    }
    const auto size = range.Count();
    for (std::size_t t = 0; t < size; ++t) {
      const auto first = (range.begin + t * range.step) * tile_;
      auto inputs = Bindings();
      if (rank_ - first >= tile_) {
        inputs[0] = inputs[0].Rebind(factors_.first.Storage(), first * square_);
        inputs[1] =
            inputs[1].Rebind(factors_.second.Storage(), first * square_);
      }
      // Real factors act independently on both components of a complex density.
      constexpr auto kComponents = std::same_as<A, T> ? 1UZ : 2UZ;
      for (std::size_t u = 0; u < kComponents * densities.size(); ++u) {
        const auto h = u / kComponents;
        if constexpr (std::same_as<A, T>) {
          CopyInto(densities[h].matrix, density_);
        } else {
          const auto& d = densities[h].matrix;
          for (auto i = 0UZ; i < n_; ++i) {
            for (auto j = 0UZ; j < n_; ++j) {
              const auto x = d.At({i, j});
              density_.data()[i * n_ + j] = u % 2 ? x.imag() : x.real();
            }
          }
        }
        const auto accumulate = [&](std::span<T> out) {
          for (std::size_t i = 0; i < square_; ++i) {
            auto& value = out[i * densities.size() + h];
            const auto x = result_.data()[i];
            if constexpr (std::same_as<A, T>) {
              value += x;
            } else if (u % 2) {
              value.imag(value.imag() + x);
            } else {
              value.real(value.real() + x);
            }
          }
        };
        if (with_j && (!split_ || h % 2 == 0)) {
          j_->Execute(inputs, result_.AsDynamic(), panels_.work.Span());
          accumulate(j);
        }
        if (with_k && (!split_ || h % 2)) {
          k_->Execute(inputs, result_.AsDynamic(), panels_.work.Span());
          accumulate(k);
        }
      }
    }
  }

 private:
  typename WickFactorJ<A>::Inputs Bindings() const {
    return {left_.AsDynamic(), right_.AsDynamic(),
            density_.AsDynamic().AsConst()};
  }
  std::pair<NDArray<const A, 3>, NDArray<const A, 3>> factors_;
  std::size_t n_, rank_, tile_, square_;
  Panels local_;
  Panels& panels_;
  NDArray<const A, 3> left_, right_;
  NDArray<A, 2> density_, result_;
  std::optional<WickFactorJ<A>> j_;
  std::optional<WickFactorK<A>> k_;
  // The existing dense-density kernels and their scratch stay available for
  // guesses, responses and any occupation pattern without a compact product.
  friend class RkbJKWorkspace;
  struct Projected {
    TensorMemoryPlan<A, 2> lane;
    TaskTeamPlan team;
    int blas_threads;
    NDArray<A, 2> columns;
    std::optional<WickFactorProject<A>> apply;
    std::optional<WickFactorCharge<A>> trace;
    std::optional<WickFactorPotential<A>> potential;
    std::optional<WickFactorExchange<A>> gram;
    std::optional<GtoSpinorTransform> angular;
    Buffer<A> rotation_matrix;
    using Product = GtoSpinorTransform::Product;
    template <Product op>
    void Rotate(NDArray<const A, 2> in, NDArray<A, 2> out,
                int threads = 1) const
      requires std::same_as<A, std::complex<double>>
    {
      static_assert(op != Product::kRightAdjoint);
      if (angular) {
        angular->ApplyInto<op>(in, out, threads);
        return;
      }
      const auto n = columns.shape()[0];
      const NDArray<const A, 2> u(rotation_matrix.Span(), {n, n});
      if constexpr (op == Product::kLeft) {
        MatmulInto(rotation, u, in, out);
      } else if constexpr (op == Product::kLeftAdjoint) {
        MatmulInto(rotation, u.Adjoint(), in, out);
      } else {
        MatmulInto(rotation, in, u, out);
      }
    }
    Buffer<std::size_t> order;
    const bool paired_columns;
    Buffer<double> tail_storage;
    NDArray<const double, 3> spatial;
    std::optional<WickFactorProject<double>> scalar;
    std::optional<WickFactorProject<double>> scalar_j;
    NDArray<const double, 3> RealBlock(std::size_t tile, std::size_t t) const {
      const auto start = tile * t, n = spatial.shape()[1];
      return spatial.shape()[0] - start < t
                 ? NDArray<const double, 3>(tail_storage.Span(), {t, n, n})
                 : spatial.SliceAxis(0, NDArraySlice::Range(start, start + t));
    }
    static NDArray<const double, 2> Charge(const A* x, std::size_t t) {
      return {std::span(reinterpret_cast<const double*>(x), 2 * t), {t, 2}};
    }
    static NDArray<double, 3> Coulomb(A* x, std::size_t n) {
      return {std::span(reinterpret_cast<double*>(x), 2 * n * n), {n, n, 2}};
    }
    const EinsumExecutionPolicy rotation;
    // Interleave both spin components, then expose the standard complex
    // component layout to the real Wick projection as four columns per MO.
    static NDArray<const double, 2> Occupied(const A* x, std::size_t m,
                                             std::size_t cols) {
      return {std::span(reinterpret_cast<const double*>(x), 2 * m * cols),
              {m / 2, 4 * cols}};
    }
    static NDArray<double, 3> Project(A* x, std::size_t t, std::size_t m,
                                      std::size_t cols) {
      return {std::span(reinterpret_cast<double*>(x), 2 * t * m * cols),
              {t, m / 2, 4 * cols}};
    }
    Projected(FittedJK& jk, MoleView mol, Allocator allocator, std::size_t cols,
              bool paired, bool real, bool kr, std::size_t limit,
              EinsumExecutionPolicy execution)
        : lane(ProjectionWorkspace(jk.n_, jk.tile_, cols, paired)),
          columns(jk.density_.Storage(), {jk.n_, cols}),
          paired_columns(kr),
          rotation(execution) {
      if constexpr (std::same_as<A, std::complex<double>>) {
        if (kr || real) {
          order = GtoAllocate<std::size_t>(allocator, jk.n_);
          SpinorKramersOrderInto(mol, order.Span());
        }
        if (real) {
          const auto tile = jk.tile_, m = jk.n_, n = m / 2;
          // Time-even B commutes with Theta. Each native pair contains
          // one even row, so B[C,Theta C] on those rows gives all of BC.
          for (auto i = 0UZ; i < n; ++i) {
            ArrayRequire((order.Data()[i] % 2) != (order.Data()[n + i] % 2),
                         ArrayErrorCode::kLayout);
          }
          // Small matrices fit in cache. Retain BLAS summation order there
          // since roundoff in a nearly degenerate Fock can change WMK trials.
          if (m < 128 && jk.square_ <= allocator.AvailableBytes() / sizeof(A)) {
            rotation_matrix = GtoAllocate<A>(allocator, jk.square_);
            ForEachSpinorCoefficient(mol, [&](auto i, auto j, A z) {
              rotation_matrix.Data()[(2 * (i % n) + i / n) * m + j] = z;
            });
          } else {
            angular.emplace(mol, allocator,
                            GtoSpinorTransform::Order::kInterleaved);
          }
          spatial = mol.coulomb->Real();
          const auto tail = jk.rank_ % tile;
          if (tail) {
            tail_storage = GtoAllocate<double>(
                allocator, ArrayMultiply(tile, jk.square_ / 4));
            std::copy_n(spatial.data() + (jk.rank_ - tail) * n * n,
                        tail * n * n, tail_storage.Data());
          }
        }
      }
      // Guesses and general densities use the same allocation as the
      // projected products. Only one of these two paths is live per call.
      const auto room = std::min(allocator.AvailableBytes(), limit);
      const auto dense = jk.panels_.dense;
      ArrayRequire(dense <= room / sizeof(A), ArrayErrorCode::kWorkspace);
      team = TaskTeamPlan::Prepare(
          jk.Tasks(), execution.AllowsOuter() ? execution.max_threads : 1, 0,
          lane.Bytes(), room);
      blas_threads =
          team.outer_workers > 1 && execution.blas.local_thread_override ? 1
                                                                         : 0;
      const auto needed =
          ArrayMultiply(lane.elements, as<std::size_t>(team.outer_workers));
      jk.panels_.work =
          GtoAllocate<A>(jk.panels_.allocator, std::max(dense, needed));
      auto values = lane.Bind(jk.panels_.work.Span(), 0);
      if (team.outer_workers > 1) {
        execution = {1, EinsumThreading::kSerial, execution.blas};
      }
      const NDArray<A, 3> x(values, {jk.tile_, jk.n_, cols});
      const NDArray<A, 3> y(values.subspan(paired ? x.Size() : 0),
                            {jk.tile_, jk.n_, cols});
      const NDArray<A, 1> rho(values.last(jk.tile_), {jk.tile_});
      const auto c = columns.AsDynamic().AsConst();
      const auto f = jk.left_.AsDynamic();
      const auto r = jk.result_.AsDynamic();
      if constexpr (std::same_as<A, std::complex<double>>) {
        if (real) {
          const auto tile = jk.tile_, m = jk.n_, n = m / 2;
          const auto even = jk.left_.SliceAxis(1, NDArraySlice::Range(0, m, 2));
          const NDArray<const A, 2> both(jk.result_.Storage(), {m, 2 * cols});
          const auto buf_even = x.template Reshape<3>({tile, n, 2 * cols});
          apply.emplace(allocator,
                        typename WickFactorProject<A>::Inputs{even.AsDynamic(),
                                                              both.AsDynamic()},
                        buf_even.AsDynamic(), limit, execution);
          const auto g = spatial.SliceAxis(0, NDArraySlice::Range(0, tile));
          const auto co = Occupied(c.data(), m, cols);
          const auto buf = Project(x.data(), tile, m, cols);
          scalar.emplace(allocator,
                         typename WickFactorProject<double>::Inputs{
                             g.AsDynamic(), co.AsDynamic()},
                         buf.AsDynamic(), limit, execution);
          const auto tr = g.TransposeView({1, 2, 0});
          const auto rho2 = Charge(rho.data(), tile);
          const auto j = Coulomb(jk.result_.data(), n);
          scalar_j.emplace(allocator,
                           typename WickFactorProject<double>::Inputs{
                               tr.AsDynamic(), rho2.AsDynamic()},
                           j.AsDynamic(), limit, execution);
          ArrayRequire(scalar_j->WorkspaceElements() == 0,
                       ArrayErrorCode::kWorkspace);
          ArrayRequire(scalar->WorkspaceElements() == 0,
                       ArrayErrorCode::kWorkspace);
        }
      }
      if (!apply) {
        apply.emplace(allocator, typename WickFactorProject<A>::Inputs{f, c},
                      x.AsDynamic(), limit, execution);
      }
      trace.emplace(
          allocator,
          typename WickFactorCharge<A>::Inputs{x.AsDynamic().AsConst(), c},
          rho.AsDynamic(), limit, execution);
      potential.emplace(
          allocator,
          typename WickFactorPotential<A>::Inputs{f, rho.AsDynamic().AsConst()},
          r, limit, execution);
      gram.emplace(allocator,
                   typename WickFactorExchange<A>::Inputs{
                       x.AsDynamic().AsConst(), y.AsDynamic().AsConst()},
                   r, limit, execution);
      ArrayRequire(
          std::max({apply->WorkspaceElements(), trace->WorkspaceElements(),
                    potential->WorkspaceElements(),
                    gram->WorkspaceElements()}) <= lane.counts[1],
          ArrayErrorCode::kWorkspace);
    }
  };
  std::optional<Projected> projected_;
  bool split_ = false;
  NDArray<const A> Panel(std::size_t tile) const {
    const auto start = tile * tile_;
    return rank_ - start < tile_
               ? left_.AsDynamic()
               : left_.AsDynamic().Rebind(factors_.first.Storage(),
                                          start * square_);
  }
  // Each lane accumulates its panels in a private block. Only for a certified
  // density is the other mixed exchange the adjoint of this one.
  void ComputeOccupied(const JKOccupied<A>& occupied, JKOutput<A> out,
                       JKTaskRange range, const FittedJK* partner = nullptr,
                       std::array<double, 3> scale = {1., 0., 0.}) {
    auto& p = *projected_;
    const auto cols = p.columns.shape()[1];
    const NDArray<A, 2> c(density_.Storage(), {partner ? 2 * n_ : n_, cols});
    const auto lanes =
        std::min(range.Count(), as<std::size_t>(p.team.outer_workers));
    if (!lanes) {
      return;
    }
    const auto order = p.order.Span();
    if (!p.paired_columns) {
      occupied.PackInto(c);
    } else {
      const auto first =
          occupied.columns.SliceAxis(1, NDArraySlice::Range(0, 2 * cols, 2));
      JKOccupied<A>{first, occupied.weight}.PackInto(c);
    }
    const NDArray<A, 2> tmp(result_.Storage(), {n_, n_});
    if constexpr (std::same_as<A, std::complex<double>>) {
      if (p.scalar) {
        const auto co = c.SliceAxis(0, NDArraySlice::Range(0, n_));
        const NDArray<A, 2> last(result_.Storage(), {n_, cols});
        p.template Rotate<GtoSpinorTransform::Product::kLeft>(co.AsConst(),
                                                              last);
        CopyInto(last.AsConst(), co);
      }
    }

    // The result buffer is free between the LL rotations. Hold both C_S
    // and its time reverse even when the occupied spinors are unpaired.
    if (p.scalar && partner) {
      const auto* small = c.data() + n_ * cols;
      for (auto i = 0UZ; i < n_ / 2; ++i) {
        const auto a = order[i], b = order[i + n_ / 2];
        for (auto j = 0UZ; j < cols; ++j) {
          const auto u = small[a * cols + j], v = small[b * cols + j];
          tmp.data()[2 * a * cols + j] = u;
          tmp.data()[2 * b * cols + j] = v;
          tmp.data()[(2 * a + 1) * cols + j] = -ArrayConjugate(v);
          tmp.data()[(2 * b + 1) * cols + j] = ArrayConjugate(u);
        }
      }
    }
    // Per worker layout is J_LL, K_LL and (for RKB) J_SS, K_LS, K_SS.
    const auto matrix = [&](auto lane, auto index) {
      return NDArray<A, 2>(
          panels_.work.Span().subspan(lane * p.lane.elements + index * square_,
                                      square_),
          {n_, n_});
    };
    ParallelForTasks(
        lanes, {as<int>(lanes), 1}, p.rotation.blas,
        [&](int, int, auto, auto&& next) {
          const BlasThreadScope threads(p.blas_threads);
          while (const auto job = next()) {
            const auto u = *job;
            const auto storage = panels_.work.Span().subspan(
                u * p.lane.elements, p.lane.elements);
            const auto span = p.lane.Bind(storage, 0);
            const auto work = p.lane.Bind(storage, 1);
            const auto data = span.subspan((partner ? 5 : 2) * square_);
            const NDArray<A, 3> x(data, {tile_, n_, cols});
            const NDArray<A, 3> y(data.subspan(partner ? x.Size() : 0),
                                  {tile_, n_, cols});
            const NDArray<A, 1> large(span.last(3 * tile_), {tile_}),
                small(span.last(2 * tile_), {tile_}),
                total(span.last(tile_), {tile_});
            const auto project = [&](auto tile, auto panel, auto first,
                                     auto dst, auto rho) {
              // Preserve the planned stride even for one occupied orbital.
              const auto mo = p.columns.AsDynamic().AsConst().Rebind(
                  c.Storage(), first * cols);
              if (p.scalar && first != 0) {
                const auto h = n_ / 2;
                const auto even =
                    panel.template Reshape<3>({tile_, n_, n_})
                        .SliceAxis(1, NDArraySlice::Range(0, n_, 2));
                const NDArray<const A, 2> both(tmp.Storage(), {n_, 2 * cols});
                const auto buf = x.template Reshape<3>({tile_, h, 2 * cols});
                p.apply->Execute({even.AsDynamic(), both.AsDynamic()},
                                 buf.AsDynamic(), work);
                for (auto q = 0UZ; q < tile_; ++q) {
                  const auto* src = x.data() + q * n_ * cols;
                  auto* out = dst.data() + q * n_ * cols;
                  for (auto i = 0UZ; i < h; ++i) {
                    const auto r = order[i], s = order[h + i];
                    const auto a = r % 2 ? s : r, b = r % 2 ? r : s;
                    std::copy_n(src + a * cols, cols, out + a * cols);
                    for (auto j = 0UZ; j < cols; ++j) {
                      const auto v = ArrayConjugate(src[(a + 1) * cols + j]);
                      out[b * cols + j] = r % 2 ? v : -v;
                    }
                  }
                }
              } else if (p.scalar) {
                const auto g = p.RealBlock(tile, tile_);
                const auto co = Projected::Occupied(mo.data(), n_, cols);
                const auto buf =
                    Projected::Project(dst.data(), tile_, n_, cols);
                p.scalar->Execute({g.AsDynamic(), co.AsDynamic()},
                                  buf.AsDynamic(), {});
              } else {
                p.apply->Execute({panel, mo}, dst.AsDynamic(), work);
              }
              p.trace->Execute({dst.AsDynamic().AsConst(), mo}, rho.AsDynamic(),
                               work);
            };
            for (auto t = u; t < range.Count(); t += lanes) {
              const auto tile = range.begin + t * range.step;
              const auto left = Panel(tile);
              const A beta = t == u ? A{} : A{1};
              const auto direct = [&](auto panel, auto side) {
                for (auto q = 0UZ; q < tile_; ++q) {
                  total.data()[q] =
                      scale[side] * large.data()[q] +
                      (partner ? scale[side + 1] * small.data()[q] : A{});
                  if (p.paired_columns) {
                    total.data()[q] += ArrayConjugate(total.data()[q]);
                  }
                }
                const auto dest = matrix(u, 2 * side);
                if (!side && p.scalar) {
                  const auto g =
                      p.RealBlock(tile, tile_).TransposeView({1, 2, 0});
                  const auto rho = Projected::Charge(total.data(), tile_);
                  const auto dst = Projected::Coulomb(dest.data(), n_ / 2);
                  p.scalar_j->Execute({g.AsDynamic(), rho.AsDynamic()},
                                      dst.AsDynamic(), {}, 1., std::real(beta));
                } else {
                  p.potential->Execute({panel, total.AsDynamic().AsConst()},
                                       dest.AsDynamic(), work, A{1}, beta);
                }
              };
              const auto exchange = [&](auto a, auto b, auto slot,
                                        double factor) {
                if (factor != 0.) {
                  const auto dest = matrix(u, slot);
                  p.gram->Execute(
                      {a.AsDynamic().AsConst(), b.AsDynamic().AsConst()},
                      dest.AsDynamic(), work, A{1}, beta);
                }
              };
              // The SS projection can borrow x until the LL projection.
              if (partner) {
                project(tile, partner->Panel(tile), n_, y, small);
              }
              project(tile, left, 0UZ, x, large);
              if (partner) {
                direct(partner->Panel(tile), 1UZ);
                exchange(x, y, 3, scale[1]);
                exchange(y, y, 4, scale[2]);
              }
              direct(left, 0UZ);
              exchange(x, x, 1, scale[0]);
            }
            if (p.scalar) {
              const auto n = n_ / 2;
              auto* j = matrix(u, 0).data();
              // Expand each scalar element to a spin diagonal in place,
              // backwards to avoid overwriting unread values.
              for (auto i = n; i-- > 0;) {
                for (auto h = n; h-- > 0;) {
                  const auto z = j[i * n + h];
                  auto* entry = j + 2 * (i * n_ + h);
                  entry[0] = entry[n_ + 1] = z;
                  entry[1] = entry[n_] = A{};
                }
              }
            }
          }
        });
    const auto block = [&](auto dst, auto i, auto j) {
      return dst.SliceAxis(0, NDArraySlice::Range(i * n_, (i + 1) * n_))
          .SliceAxis(1, NDArraySlice::Range(j * n_, (j + 1) * n_));
    };
    // Disjoint row owners keep the reduction order of the Q panels.
    const auto workers = square_ >= 16384 ? lanes : 1;
    ParallelForTasks(
        workers, {as<int>(workers), 1}, p.rotation.blas,
        [&](int, int, auto, auto&& next) {
          while (const auto task = next()) {
            const auto lane = *task;
            const auto rows = NDArraySlice::Range(n_ * lane / workers,
                                                  n_ * (lane + 1) / workers);
            for (auto i = 0UZ; i < lanes; ++i) {
              const auto add = [&](auto dst, auto index, double factor = 1.) {
                if (factor != 0.) {
                  CopyInto(matrix(i, index).AsConst().SliceAxis(0, rows),
                           dst.SliceAxis(0, rows), A(occupied.weight * factor),
                           A{1});
                }
              };
              add(block(out.j, 0, 0), 0);
              add(block(out.k, 0, 0), 1, scale[0]);
              if (partner) {
                add(block(out.j, 1, 1), 2);
                add(block(out.k, 0, 1), 3, scale[1]);
                add(block(out.k, 1, 1), 4, scale[2]);
              }
            }
          }
        });
    // The LS block has only one rotated index. SL follows by adjoint.
    if constexpr (std::same_as<A, std::complex<double>>) {
      if (p.scalar) {
        using Product = GtoSpinorTransform::Product;
        const auto nt = as<int>(workers);
        for (auto ll : {block(out.j, 0, 0), block(out.k, 0, 0)}) {
          p.template Rotate<Product::kLeftAdjoint>(ll.AsConst(), tmp, nt);
          p.template Rotate<Product::kRight>(tmp.AsConst(), ll, nt);
        }
        if (partner) {
          const auto ls = block(out.k, 0, 1);
          p.template Rotate<Product::kLeftAdjoint>(ls.AsConst(), tmp, nt);
          CopyInto(tmp.AsConst(), ls);
        }
      }
    }
    if (p.paired_columns) {
      // Only the exchange with the first member of each pair is stored.
      // Restore K + Theta K Theta^-1 once, after reduction in native AO order.
      const auto h = n_ / 2;
      ParallelForTasks(
          workers, {as<int>(workers), 1}, p.rotation.blas,
          [&](int, int, auto, auto&& next) {
            while (const auto task = next()) {
              const auto restore = [&](auto k) {
                const auto at = [&](auto i, auto j) -> A& {
                  return k.data()[as<std::ptrdiff_t>(i) * k.strides()[0] +
                                  as<std::ptrdiff_t>(j) * k.strides()[1]];
                };
                const auto lane = *task;
                for (auto i = h * lane / workers; i < h * (lane + 1) / workers;
                     ++i) {
                  const auto a = order[i], b = order[h + i];
                  for (auto j = 0UZ; j < h; ++j) {
                    const auto col = order[j], other = order[h + j];
                    const auto x = at(a, col) + ArrayConjugate(at(b, other));
                    const auto y = at(a, other) - ArrayConjugate(at(b, col));
                    at(a, col) = x;
                    at(b, other) = ArrayConjugate(x);
                    at(a, other) = y;
                    at(b, col) = -ArrayConjugate(y);
                  }
                }
              };
              restore(block(out.k, 0, 0));
              if (partner) {
                restore(block(out.k, 0, 1));
                restore(block(out.k, 1, 1));
              }
            }
          });
    }
    if (partner) {
      CopyInto(block(out.k, 0, 1).Adjoint(), block(out.k, 1, 0));
    }
  }
};

// One mutable binding per concurrent invocation. Plans are read-only and may
// be shared; outputs and workspaces must be independent.
template <class A, class T = A>
class JKWorkspace {
  template <class, class>
  friend class JKWorkspace;
  friend class RkbJKWorkspace;
  struct ScalarCoulomb;
  struct NoScalarCoulomb {};
  struct Worker {
    Buffer<T> values;
    Buffer<A> block;
    std::optional<GtoEngine> engine;
    std::size_t batches = 0;
  };

 public:
  // The optional local context is borrowed through Compute; it schedules direct
  // workers and stored-S8 contractions; other in-core nodes use einsum.
  JKWorkspace(const JKPlan<A>& plan, std::size_t rhs, Allocator allocator,
              EinsumExecutionPolicy execution = {},
              JKIntegralOrder order = JKIntegralOrder::kNative,
              ExecutionContext* context = nullptr, JKProjection input = {},
              typename FittedJK<A, T>::Panels* joint = nullptr)
      : plan_(plan),
        rhs_(rhs),
        order_(order),
        budget_(allocator, plan.Limit()),
        resource_(budget_.GetAllocator()),
        context_(context) {
    static_assert((std::is_same_v<T, double> ||
                   std::is_same_v<T, std::complex<double>>) &&
                  std::is_convertible_v<A, T>);
    // Native spinor pair densities admit signed Kramers reversal. SSLL does
    // not admit pair exchange within the same operator.
    if constexpr (std::same_as<A, std::complex<double>>) {
      const auto request = plan.Integrals().Request();
      if (plan.Algorithm() == JKAlgorithm::kDirect &&
          request.representation == AoRepresentation::kSpinor) {
        spinor_orbit_ = (request.op == GtoOperator::kCoulomb ||
                         request.op == GtoOperator::kCoulombSSSS)
                            ? 8
                        : request.op == GtoOperator::kCoulombSSLL ? 4
                                                                  : 1;
      }
    }
    ArrayRequire(rhs > 0, ArrayErrorCode::kShape);
    ArrayRequire(order <= JKIntegralOrder::kPairExchange,
                 ArrayErrorCode::kLayout);
    if (plan.Algorithm() == JKAlgorithm::kInCore) {
      ArrayRequire(execution.max_threads > 0 &&
                       execution.threading <= EinsumThreading::kGemm &&
                       BlasCapabilitiesCompatible(execution.blas),
                   ArrayErrorCode::kBackend);
      stream_s8_ =
          rhs <= 4 && plan.RealCoulomb() &&
          (plan.Integrals().Shape().size() == 1 || plan.HasBorrowedPairs()) &&
          execution.max_threads == 1 &&
          execution.threading <= EinsumThreading::kSerial;
    }
    const auto n = plan.Frame().dimension;
    shape_ = {n, n, rhs};
    const auto count = ArrayProduct(shape_);
    const auto caller_bytes = ArrayMultiply(count, 3 * sizeof(T));
    if (plan.Fitted()) {
      const auto origin = budget_.GetAllocator();
      main_.values = GtoAllocate<T>(origin, ArrayMultiply(count, 3));
      // The spinor AO-to-MO visitors also consume raw shell blocks.
      if (plan.Algorithm() == JKAlgorithm::kDirect) {
        main_.engine.emplace(plan.Integrals(), std::array{plan.Molecule()},
                             origin);
        main_.block = GtoAllocate<A>(origin, IntegralBlockElements(plan));
      }
      if (context && context->Policy().mode == ExecutionMode::kOuterParallel) {
        execution.max_threads = context->Policy().max_threads;
        execution.threading = EinsumThreading::kAuto;
      }
      if constexpr (std::same_as<A, std::complex<double>>) {
        if (!input.columns || rhs != 1 ||
            input.columns > plan.Frame().dimension / 2) {
          PrepareScalarCoulomb(execution);
        }
        if (scalar_coulomb_) {
          return;
        }
      }
      fitted_ = std::allocate_shared<FittedJK<A, T>>(
          ResourceAllocator<FittedJK<A, T>>(origin), plan, order, origin,
          execution, budget_.AvailableBytes(), input, joint);
      ArrayRequire(PreparedBytes() <= plan.Limit(), ArrayErrorCode::kWorkspace);
      return;
    }
    if constexpr (std::same_as<A, std::complex<double>>) {
      if (plan.SphericalCache()) {
        ArrayRequire(context && rhs == 1 && order == JKIntegralOrder::kNative,
                     ArrayErrorCode::kLayout);
        main_.values =
            GtoAllocate<T>(budget_.GetAllocator(), ArrayMultiply(count, 3));
        PrepareScalarCoulomb({1, EinsumThreading::kAuto, execution.blas});
        ArrayRequire(bool(scalar_coulomb_), ArrayErrorCode::kWorkspace);
        return;
      }
    }
    external_bytes_ = NativeExternalPayloadBytes(plan, context_);
    const auto worker_count = WorkerCount(plan, context_, stream_s8_);
    std::size_t block_count = 0, engine_bytes = 0;
    if (plan.Algorithm() == JKAlgorithm::kDirect) {
      ArrayRequire(execution.max_threads == 1, ArrayErrorCode::kThread);
      block_count = IntegralBlockElements(plan);
      engine_bytes = ArraySizeAdd(plan.Integrals().Memory().Bytes(),
                                  ArrayMultiply(block_count, sizeof(A)));
    }
    const auto partner_bytes =
        spinor_orbit_ > 1 ? ArrayMultiply(n, sizeof(SpinorPartner)) : 0;
    const auto worker_bytes =
        ArraySizeAdd(sizeof(Worker), ArraySizeAdd(engine_bytes, caller_bytes));
    const auto fixed_bytes = ArraySizeAdd(
        partner_bytes,
        ArraySizeAdd(
            ArrayMultiply(worker_count - 1, worker_bytes),
            ArraySizeAdd(
                sizeof(*this),
                ArraySizeAdd(
                    external_bytes_,
                    ArraySizeAdd(
                        engine_bytes,
                        ArraySizeAdd(ArrayMultiply(caller_bytes, 2),
                                     ArraySizeAdd(plan.PayloadBytes(),
                                                  plan.MetadataBytes())))))));
    ArrayRequire(fixed_bytes <= plan.Limit(), ArrayErrorCode::kWorkspace);
    if constexpr (std::same_as<A, double> && std::same_as<T, double>) {
      if (stream_s8_ && rhs <= 2 && n >= 24 &&
          ArrayMultiply(count, 2 * sizeof(double)) <=
              (plan.Limit() - fixed_bytes) / worker_count) {
        block_count = ArrayMultiply(2, count);
      }
    }
    if (partner_bytes) {
      partners_ = GtoAllocate<SpinorPartner>(budget_.GetAllocator(), n);
      const auto molecule = plan.Molecule();
      const auto offsets = molecule.layout.ao_loc[2];
      for (std::size_t i = 0; i < molecule.layout.shells.size(); ++i) {
        const auto instance = molecule.layout.shells[i];
        const auto shell =
            molecule.bases[instance.basis_slot].shells[instance.radial_shell];
        const auto angular = SpinorAngularSize(shell.l);
        ArrayRequire(
            ArraySizeAdd(offsets[i], ArrayMultiply(shell.nctr, angular)) ==
                offsets[i + 1],
            ArrayErrorCode::kLayout);
        for (std::size_t c = 0; c < shell.nctr; ++c) {
          for (std::size_t j = 0; j < angular; ++j) {
            const auto offset = offsets[i] + c * angular;
            const auto partner = TimeReverseSpinor(shell.l, j);
            partners_.Span()[offset + j] = {offset + partner.index,
                                            partner.phase};
          }
        }
      }
    }
    main_.values =
        GtoAllocate<T>(budget_.GetAllocator(), ArrayMultiply(count, 3));
    if (plan.Algorithm() == JKAlgorithm::kInCore && !InCoreS8()) {
      const auto eri = plan.IntegralView();
      const auto density = View(0).AsConst();
      const auto available = plan.Limit() - fixed_bytes;
      j_plan_.emplace(
          order == JKIntegralOrder::kNative ? "pqrs,srh->pqh" : "pqrs,qph->rsh",
          eri, density, View(1), execution, available);
      k_plan_.emplace(
          order == JKIntegralOrder::kNative ? "pqrs,qrh->psh" : "pqrs,sph->rqh",
          eri, density, View(2), execution, available);
      panels_ = GtoAllocate<T>(
          budget_.GetAllocator(),
          std::max(j_plan_->WorkspaceElements(), k_plan_->WorkspaceElements()));
    } else if (plan.Algorithm() == JKAlgorithm::kDirect || stream_s8_) {
      const auto inputs = std::array{plan.Molecule()};
      if (plan.Algorithm() == JKAlgorithm::kDirect) {
        main_.engine.emplace(plan.Integrals(), inputs, budget_.GetAllocator());
        main_.block = GtoAllocate<A>(budget_.GetAllocator(), block_count);
      } else if (block_count) {
        main_.block = GtoAllocate<A>(budget_.GetAllocator(), block_count);
      }
      if (worker_count > 1) {
        workers_.emplace(worker_count - 1, &resource_);
        for (auto& worker : *workers_) {
          worker.values =
              GtoAllocate<T>(budget_.GetAllocator(), ArrayMultiply(count, 3));
          if (plan.Algorithm() == JKAlgorithm::kDirect) {
            worker.block = GtoAllocate<A>(budget_.GetAllocator(), block_count);
            worker.engine.emplace(plan.Integrals(), inputs,
                                  budget_.GetAllocator());
          } else if (block_count) {
            worker.block = GtoAllocate<A>(budget_.GetAllocator(), block_count);
          }
        }
      }
    }
    if constexpr (std::same_as<A, std::complex<double>>) {
      PrepareScalarCoulomb();
    }
  }

  JKWorkspace(const JKWorkspace&) = delete;
  JKWorkspace& operator=(const JKWorkspace&) = delete;
  ~JKWorkspace() = default;
  // Explicit real-spherical ERI cache for the native spinor Coulomb bridge.
  // Returns payload bytes; all preparation and scratch also obey plan.Limit().
  std::size_t CacheCoulomb(std::size_t byte_limit = kMaxAllocation)
    requires std::same_as<A, std::complex<double>>;
  std::size_t ControlledBytes() const {
    return budget_.Stats().live_bytes;
  }
  std::size_t ExternalPayloadBytes() const {
    return external_bytes_;
  }
  std::size_t PreparedBytes() const {
    return ArraySizeAdd(
        ArraySizeAdd(plan_.MetadataBytes(), plan_.PayloadBytes()),
        ArraySizeAdd(sizeof(*this),
                     ArraySizeAdd(ControlledBytes(), ExternalPayloadBytes())));
  }
  static std::size_t ExternalPayloadBytes(const JKPlan<A>& plan,
                                          ExecutionContext* context = nullptr) {
    if (plan.Fitted()) {
      return 0;
    }
    const auto native = NativeExternalPayloadBytes(plan, context);
    return ScalarCoulombEligible(plan)
               ? ArraySizeAdd(native, ScalarCoulombExternalBytes(plan, context))
               : native;
  }

  // A scalar-Coulomb bridge has its own task domain. Collective callers must
  // agree on this representation and count before assigning disjoint ranges.
  const AOFrame& Frame() const {
    return plan_.Frame();
  }
  std::size_t OccupiedColumns() const {
    return fitted_ ? fitted_->OccupiedColumns() : 0;
  }
  std::size_t RightHandSides() const {
    return rhs_;
  }
  BasisDigest DirectTaskIdentity() const {
    BasisHash hash;
    hash.Text("autoqc-direct-jk-tasks-v1");
    for (auto byte : plan_.Integrals().Key()) {
      hash.Byte(byte);
    }
    hash.Word(as<std::uint64_t>(order_));
    hash.Word(as<std::uint64_t>(plan_.Algorithm()));
    hash.Word(stream_s8_);
    hash.Word(spinor_orbit_);
    for (const auto* node : {&j_plan_, &k_plan_}) {
      if (*node) {
        hash.Word((*node)->ReductionPanels());
        hash.Word((*node)->PanelShape()[2]);
      }
    }
    if constexpr (std::same_as<A, std::complex<double>>) {
      if (scalar_coulomb_) {
        for (auto byte : scalar_coulomb_->work.DirectTaskIdentity()) {
          hash.Byte(byte);
        }
      }
    }
    return hash.Finish();
  }
  std::size_t DirectTaskCount() const {
    ArrayRequire(plan_.Algorithm() == JKAlgorithm::kDirect,
                 ArrayErrorCode::kLayout);
    return TaskCount();
  }
  std::size_t TaskCount() const {
    if (fitted_) {
      return fitted_->Tasks();
    }
    if constexpr (std::same_as<A, std::complex<double>>) {
      if (scalar_coulomb_) {
        return scalar_coulomb_->work.TaskCount();
      }
    }
    if (InCoreS8()) {
      return PairCount(shape_[0], PairKind::kSymmetric);
    }
    if (plan_.Algorithm() == JKAlgorithm::kInCore) {
      return ArraySizeAdd(j_plan_->ReductionPanels(),
                          k_plan_->ReductionPanels());
    }
    return NativeTaskCount();
  }
  std::size_t TaskBatches(JKTaskRange range) const {
    (void)range.Count();
    ArrayRequire(range.end <= TaskCount(), ArrayErrorCode::kShape);
    if constexpr (std::same_as<A, std::complex<double>>) {
      if (scalar_coulomb_) {
        return scalar_coulomb_->work.TaskBatches(range);
      }
    }
    return plan_.Algorithm() == JKAlgorithm::kDirect ? range.Count() : 0;
  }
  AoRepresentation DirectTaskRepresentation() const {
    if constexpr (std::same_as<A, std::complex<double>>) {
      if (scalar_coulomb_) {
        return AoRepresentation::kSpherical;
      }
    }
    return plan_.Frame().representation;
  }

  JKReport Compute(std::span<const DensityView<T>> densities,
                   std::span<const JKOutput<T>> outputs, bool with_j = true,
                   bool with_k = true, GtoWrite write = GtoWrite::kAssign,
                   std::optional<JKTaskRange> tasks = std::nullopt) {
    const Timer<> timer;
    ArrayRequire(densities.size() == rhs_ && outputs.size() == rhs_ &&
                     write <= GtoWrite::kAccumulate,
                 ArrayErrorCode::kShape);
    if (tasks) {
      ArrayRequire(tasks->begin <= tasks->end && tasks->step > 0 &&
                       tasks->end <= TaskCount(),
                   ArrayErrorCode::kShape);
      if (plan_.Algorithm() == JKAlgorithm::kInCore && tasks->begin == 0 &&
          tasks->end == TaskCount() && tasks->step == 1) {
        tasks.reset();
      }
    }
    if (!with_j && !with_k) {
      return {};
    }
    ValidateCompute(densities, outputs, with_j, with_k, write);
    if (fitted_) {
      const auto range = tasks.value_or(JKTaskRange{0, TaskCount()});
      fitted_->Compute(densities, Values(1), Values(2), with_j, with_k, range);
      StoreOutputs(outputs, with_j, with_k, write);
      return {TaskBatches(range), 0, timer.Elapsed().wall};
    }
    PackDensities(densities);
    const auto n = shape_[0];
    JKReport report;
    if constexpr (std::same_as<A, std::complex<double>>) {
      if (scalar_coulomb_) {
        report = scalar_coulomb_->Compute(
            {Values(0), {n, n}}, {Values(1), {n, n}}, {Values(2), {n, n}},
            with_j, with_k,
            densities.front().symmetry == DensitySymmetry::kHermitian, tasks);
        report.shell_quartets = plan_.Fitted() ? 0 : plan_.Integrals().Size();
      }
    }
    const bool scalar_done = [&] {
      if constexpr (std::same_as<A, std::complex<double>>) {
        return bool(scalar_coulomb_);
      } else {
        return false;
      }
    }();
    if (scalar_done) {
      // Results already occupy the ordinary private J/K slots.
    } else if (InCoreS8()) {
      if (rhs_ == 1) {
        ContractS8<1>(with_j, with_k, densities.front().symmetry, tasks);
      } else if (rhs_ == 2) {
        const auto symmetry =
            std::ranges::all_of(densities,
                                [](const auto& d) {
                                  return d.symmetry ==
                                         DensitySymmetry::kHermitian;
                                })
                ? DensitySymmetry::kHermitian
                : DensitySymmetry::kGeneral;
        ContractS8<2>(with_j, with_k, symmetry, tasks);
      } else if (rhs_ == 3) {
        if constexpr (std::same_as<A, double> &&
                      std::same_as<T, std::complex<double>>) {
          if (workers_ && with_k &&
              densities[0].symmetry == DensitySymmetry::kHermitian &&
              densities[1].symmetry == DensitySymmetry::kHermitian) {
            ContractS8Rows<3, false, false, true>(with_j, with_k, tasks);
          } else {
            ContractS8<3>(with_j, with_k, DensitySymmetry::kGeneral, tasks);
          }
        } else {
          ContractS8<3>(with_j, with_k, DensitySymmetry::kGeneral, tasks);
        }
      } else {
        ContractS8<4>(with_j, with_k, DensitySymmetry::kGeneral, tasks);
      }
    } else if (plan_.Algorithm() == JKAlgorithm::kInCore) {
      const auto eri = plan_.IntegralView();
      const auto density = View(0).AsConst();
      const auto run = [&](const auto& node, std::size_t slot,
                           JKTaskRange group) {
        if (tasks) {
          const auto range = tasks->Intersect(group);
          node.ExecutePartial(eri, density, View(slot),
                              {range.begin, range.end, range.step},
                              panels_.Span());
        } else {
          node.Execute(eri, density, View(slot), panels_.Span());
        }
      };
      const auto nj = j_plan_->ReductionPanels();
      if (with_j) {
        run(*j_plan_, 1, {0, nj});
      }
      if (with_k) {
        run(*k_plan_, 2, {nj, ArraySizeAdd(nj, k_plan_->ReductionPanels())});
      }
    } else {
      if (with_j) {
        std::ranges::fill(Values(1), T{});
      }
      if (with_k) {
        std::ranges::fill(Values(2), T{});
      }
      report = DispatchRHS([&]<std::size_t count>() {
        if constexpr (std::same_as<A, double> && std::same_as<T, double> &&
                      (count == 1 || count == 2)) {
          if (plan_.RealCoulomb() && with_k &&
              std::ranges::all_of(densities, [](const auto& density) {
                return density.symmetry == DensitySymmetry::kHermitian;
              })) {
            return Direct<false, count, false, true>(with_j, with_k, nullptr,
                                                     tasks);
          }
        }
        return order_ == JKIntegralOrder::kNative
                   ? Direct<false, count>(with_j, with_k, nullptr, tasks)
                   : Direct<true, count>(with_j, with_k, nullptr, tasks);
      });
    }
    StoreOutputs(outputs, with_j, with_k, write);
    report.wall_seconds = timer.Elapsed().wall;
    return report;
  }

 private:
  // Direct, fitted and streamed S8 plans can reuse their RHS capacity.
  JKReport ComputePrefix(std::span<const DensityView<T>> densities,
                         std::span<const JKOutput<T>> outputs, bool with_j,
                         bool with_k,
                         std::optional<JKTaskRange> tasks = std::nullopt) {
    ArrayRequire(
        (plan_.Algorithm() == JKAlgorithm::kDirect || InCoreS8() || fitted_) &&
            !densities.empty() && densities.size() <= rhs_,
        ArrayErrorCode::kShape);
    struct Restore {
      JKWorkspace& work;
      std::size_t rhs;
      Restore(JKWorkspace& workspace, std::size_t size)
          : work(workspace), rhs(size) {}
      Restore(const Restore&) = delete;
      Restore& operator=(const Restore&) = delete;
      ~Restore() {
        work.rhs_ = rhs;
        work.shape_[2] = rhs;
      }
    } restore{*this, rhs_};
    rhs_ = shape_[2] = densities.size();
    return Compute(densities, outputs, with_j, with_k, GtoWrite::kAssign,
                   tasks);
  }
  void ValidateCompute(std::span<const DensityView<T>> densities,
                       std::span<const JKOutput<T>> outputs, bool with_j,
                       bool with_k, GtoWrite write) {
    if (workers_) {
      context_->CheckThread();
      for (const auto& worker : *workers_) {
        for (const auto& density : densities) {
          ArrayCheckScratch(worker.values.Span(), density.matrix);
          ArrayCheckScratch(worker.block.Span(), density.matrix);
        }
      }
    }
    CheckJKBindings(plan_.Frame(), rhs_, densities, outputs, with_j, with_k,
                    write);
    for (const auto& density : densities) {
      ArrayCheckScratch(partners_.Span(), density.matrix);
      ArrayCheckScratch(main_.values.Span(), density.matrix);
      ArrayCheckScratch(panels_.Span(), density.matrix);
      ArrayCheckScratch(main_.block.Span(), density.matrix);
    }
    const auto check = [&](auto output) {
      ArrayCheckScratch(main_.values.Span(), output);
      ArrayCheckScratch(panels_.Span(), output);
      ArrayCheckScratch(main_.block.Span(), output);
      ArrayCheckScratch(partners_.Span(), output);
      ArrayCheckScratch(std::span(this, 1), output);
      ArrayCheckScratch(std::span(&plan_, 1), output);
      if (workers_) {
        ArrayCheckScratch(std::span(workers_->data(), workers_->size()),
                          output);
        for (const auto& worker : *workers_) {
          ArrayCheckScratch(worker.values.Span(), output);
          ArrayCheckScratch(worker.block.Span(), output);
        }
      }
      if (!plan_.Fitted() && !plan_.SphericalCache() &&
          plan_.Algorithm() == JKAlgorithm::kInCore) {
        const auto eri = plan_.IntegralView();
        ArrayCheckOutput(output, eri.Payload());
      }
      CheckJKMoleculeOutput(plan_.Molecule(), output);
    };
    for (const auto& output : outputs) {
      if (with_j) {
        check(output.j);
      }
      if (with_k) {
        check(output.k);
      }
    }
    if constexpr (std::same_as<A, std::complex<double>>) {
      if (scalar_coulomb_) {
        scalar_coulomb_->Check(densities, outputs, with_j, with_k);
      }
    }
  }
  void PackDensities(std::span<const DensityView<T>> densities) {
    const auto n = shape_[0];
    auto packed = Values(0);
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        for (std::size_t h = 0; h < rhs_; ++h) {
          packed[(p * n + q) * rhs_ + h] = densities[h].matrix.At({p, q});
        }
      }
    }
  }
  void StoreOutputs(std::span<const JKOutput<T>> outputs, bool with_j,
                    bool with_k, GtoWrite write = GtoWrite::kAssign) {
    const auto n = shape_[0];
    for (std::size_t h = 0; h < rhs_; ++h) {
      for (std::size_t p = 0; p < n; ++p) {
        for (std::size_t q = 0; q < n; ++q) {
          const auto index = (p * n + q) * rhs_ + h;
          const auto store = [&](auto output, T value) {
            if (write == GtoWrite::kAccumulate) {
              output.At({p, q}) += value;
            } else {
              output.At({p, q}) = value;
            }
          };
          if (with_j) {
            // Real Coulomb is symmetric in the free pair even for general D.
            const auto pair =
                p >= q ? p * (p + 1) / 2 + q : q * (q + 1) / 2 + p;
            const auto j_index = PairJ() ? pair * rhs_ + h : index;
            store(outputs[h].j, Values(1)[j_index]);
          }
          if (with_k) {
            store(outputs[h].k, Values(2)[index]);
          }
        }
      }
    }
  }
  JKReport ComputeTogether(JKWorkspace& peer,
                           std::span<const DensityView<T>> first,
                           std::span<const DensityView<T>> second,
                           std::span<const JKOutput<T>> outputs, bool with_j,
                           bool with_k,
                           std::optional<JKTaskRange> tasks = std::nullopt) {
    const auto op = plan_.Integrals().Request().op;
    ArrayRequire(this != &peer && &plan_ == &peer.plan_ && rhs_ == peer.rhs_ &&
                     context_ == peer.context_ &&
                     plan_.Algorithm() == JKAlgorithm::kDirect &&
                     order_ == JKIntegralOrder::kNative &&
                     peer.order_ == JKIntegralOrder::kPairExchange &&
                     (op == GtoOperator::kCoulombSSLL ||
                      op == GtoOperator::kScalarCoulombSSLL) &&
                     bool(workers_) == bool(peer.workers_) &&
                     (!workers_ || workers_->size() == peer.workers_->size()),
                 ArrayErrorCode::kLayout);
    // RKB lane pairs need J from the even lane and K from the odd lane.
    ArrayRequire(rhs_ % 2 == 0, ArrayErrorCode::kShape);
    if (tasks) {
      ArrayRequire(tasks->begin <= tasks->end && tasks->step > 0 &&
                       tasks->end <= TaskCount(),
                   ArrayErrorCode::kShape);
    }
    if (fitted_) {
      const auto range = tasks.value_or(JKTaskRange{0, TaskCount()});
      ValidateCompute(first, outputs, with_j, with_k, GtoWrite::kAssign);
      peer.ValidateCompute(second, outputs, with_j, with_k, GtoWrite::kAssign);
      fitted_->Compute(first, Values(1), Values(2), with_j, with_k, range);
      peer.fitted_->Compute(second, peer.Values(1), peer.Values(2), with_j,
                            with_k, range);
      return {range.Count(), 0};
    }
    const auto logical = ArrayMultiply(2, plan_.Integrals().Size());
    // Cross-check both input sets against both private buffers before packing.
    for (auto* target : {this, &peer}) {
      target->ValidateCompute(first, outputs, with_j, with_k,
                              GtoWrite::kAssign);
      target->ValidateCompute(second, outputs, with_j, with_k,
                              GtoWrite::kAssign);
    }
    PackDensities(first);
    peer.PackDensities(second);
    for (auto* target : {this, &peer}) {
      if (with_j) {
        std::ranges::fill(target->Values(1), T{});
      }
      if (with_k) {
        std::ranges::fill(target->Values(2), T{});
      }
    }
    auto report = DispatchRHS([&]<std::size_t count>() {
      return Direct<false, count, true>(with_j, with_k, &peer, tasks);
    });
    report.shell_quartets = logical;
    return report;
  }
  void PrepareScalarCoulomb(EinsumExecutionPolicy execution = {});
  static bool ScalarCoulombEligible(const JKPlan<A>& plan) {
    if constexpr (!std::same_as<A, std::complex<double>>) {
      return false;
    } else {
      // Only use spatial factors from a spatial fit. A joint RKB fit has
      // its own LL/SS gauge and must retain the original spinor factors.
      const auto* factors = plan.Molecule().coulomb;
      const bool available =
          plan.Fitted() ? !factors->spatial.empty() &&
                              !factors->large.empty() && factors->small.empty()
                        : (plan.Algorithm() == JKAlgorithm::kDirect ||
                           plan.SphericalCache());
      return available && plan.SupportsSphericalCoulomb();
    }
  }
  static std::size_t IntegralBlockElements(const JKPlan<A>& plan) {
    const auto offsets =
        plan.Molecule()
            .layout.ao_loc[as<std::size_t>(plan.Frame().representation)];
    std::size_t extent = 0;
    for (std::size_t i = 1; i < offsets.size(); ++i) {
      extent = std::max(extent, offsets[i] - offsets[i - 1]);
    }
    const auto square = ArrayMultiply(extent, extent);
    return ArrayMultiply(square, square);
  }
  static std::size_t IntegralBatchBytes(const JKPlan<A>& plan) {
    // IntegralBlocks submits one quartet; MD's general 64-output bound is
    // larger.
    return plan.Integrals().Request().backend == GtoBackend::kMd
               ? ArrayMultiply(IntegralBlockElements(plan), sizeof(A))
               : plan.Integrals().ExternalMemory().batch_payload_bytes;
  }
  static std::size_t ScalarCoulombExternalBytes(const JKPlan<A>& plan,
                                                ExecutionContext* context) {
    if (plan.Fitted()) {
      return 0;
    }
    const auto external = plan.Integrals().ExternalMemory();
    if (plan.Integrals().Request().backend != GtoBackend::kMd) {
      return external.packing_payload_bytes;
    }
    // Full kappa=0 shrinks each axis by two; prepared columns add <=2x packing.
    return ArrayMultiply(
        WorkerCount(plan, context, plan.SphericalCache()),
        ArraySizeAdd(ArrayMultiply(3, external.packing_payload_bytes),
                     IntegralBatchBytes(plan) / 32));
  }
  static std::size_t NativeExternalPayloadBytes(
      const JKPlan<A>& plan, ExecutionContext* context = nullptr) {
    const auto external = plan.Integrals().ExternalMemory();
    if (plan.Algorithm() == JKAlgorithm::kDirect) {
      const auto workers = WorkerCount(plan, context);
      const auto packing = ArrayMultiply(
          plan.Integrals().Request().backend == GtoBackend::kLibcint ? 1
                                                                     : workers,
          external.packing_payload_bytes);
      return ArraySizeAdd(packing,
                          ArrayMultiply(workers, IntegralBatchBytes(plan)));
    }
    return plan.Integrals().Request().backend == GtoBackend::kLibcint
               ? external.packing_payload_bytes
               : 0;
  }
  static std::size_t WorkerCount(const JKPlan<A>& plan,
                                 ExecutionContext* context,
                                 bool incore_s8 = false) {
    if (!context || (plan.Algorithm() != JKAlgorithm::kDirect &&
                     (!incore_s8 || plan.Frame().dimension < 24))) {
      return 1;
    }
    context->CheckThread();
    ArrayRequire(context->Size() == 1, ArrayErrorCode::kThread);
    auto tasks = incore_s8
                     ? PairCount(plan.Frame().dimension, PairKind::kSymmetric)
                     : plan.Integrals().Size();
    if constexpr (std::same_as<A, std::complex<double>>) {
      const auto request = plan.Integrals().Request();
      if (request.backend == GtoBackend::kMd &&
          (request.op == GtoOperator::kCoulomb ||
           request.op == GtoOperator::kCoulombSSLL ||
           request.op == GtoOperator::kCoulombSSSS)) {
        // Native MD executes only these representatives of the whole S1 plan.
        const auto pairs = PairCount(plan.Molecule().layout.shells.size(),
                                     PairKind::kSymmetric);
        tasks = request.op == GtoOperator::kCoulombSSLL
                    ? ArrayMultiply(pairs, pairs)
                    : PairCount(pairs, PairKind::kSymmetric);
      }
    }
    return context->Policy().mode == ExecutionMode::kOuterParallel
               ? std::max(std::size_t{1},
                          std::min(tasks, as<std::size_t>(
                                              context->Policy().max_threads)))
               : 1;
  }

  std::span<T> Values(std::size_t part) {
    return Values(part, main_.values.Span());
  }
  std::span<T> Values(std::size_t part, std::span<T> storage) {
    const auto count = ArrayProduct(shape_);
    return storage.subspan(part * count, count);
  }
  SymmetryView<T> View(std::size_t part) {
    const auto space = plan_.Space();
    const std::array spaces{space, space, IndexSpace{2, 0, rhs_}};
    if (part == 1 && PairJ()) {
      const NDArray<T, 2> payload(
          Values(part), {PairCount(shape_[0], PairKind::kSymmetric), rhs_});
      return SymmetryView<T>::Trusted(payload, spaces,
                                      ArraySymmetry::kSymmetricPair,
                                      SymmetryLayout::kPairs);
    }
    const NDArray<T, 3> payload(Values(part), shape_);
    return SymmetryView<T>(payload, spaces);
  }
  bool PairJ() const {
    return std::is_arithmetic_v<T> && !fitted_ && !InCoreS8() &&
           plan_.Algorithm() == JKAlgorithm::kInCore && plan_.RealCoulomb();
  }
  bool InCoreS8() const {
    return stream_s8_;
  }
  template <class Function>
  auto DispatchRHS(Function&& function) {
    switch (rhs_) {
      case 1:
        return function.template operator()<1>();
      case 2:
        return function.template operator()<2>();
      case 3:
        return function.template operator()<3>();
      case 4:
        return function.template operator()<4>();
      default:
        return function.template operator()<0>();
    }
  }
  // Direct binds the private buffers once, with fixed or dynamic RHS count.
  // The stored-s8 loop stays fused to preserve its measured Clang fast path.
  template <std::size_t count, bool complete = false,
            bool channel_major = false, bool hermitian = false,
            bool mixed_hermitian = false>
  auto CoulombAccumulator(bool with_j, bool with_k, std::span<T> storage) {
    const auto d = Values(0, storage), j = Values(1, storage),
               k = Values(2, storage);
    const auto n = shape_[0], rhs = rhs_;
    return [=](std::size_t p, std::size_t q, std::size_t r, std::size_t s,
               A value) {
      const auto lanes = count ? count : rhs;
      const bool exchange = complete || p != r || q != s;
      const auto offset = [&](std::size_t a, std::size_t b) {
        return (a * n + b) * (channel_major ? 1 : lanes);
      };
      const auto channel_step = channel_major ? n * n : 1UZ;
      if (with_j) {
        for (std::size_t h = 0; h < lanes; ++h) {
          j[offset(p, q) + h * channel_step] +=
              value *
              (d[offset(s, r) + h * channel_step] +
               (complete || r != s ? d[offset(r, s) + h * channel_step] : T{}));
          if (exchange) {
            j[offset(r, s) + h * channel_step] +=
                value *
                (d[offset(q, p) + h * channel_step] +
                 (complete || p != q ? d[offset(p, q) + h * channel_step]
                                     : T{}));
          }
        }
      }
      if (with_k) {
        const auto add = [&](std::size_t a, std::size_t b, std::size_t c,
                             std::size_t e, bool adjoint_half = false) {
          if constexpr (hermitian) {
            if (!exchange && a < b) {
              return;
            }
          }
          for (std::size_t h = mixed_hermitian && adjoint_half ? 2 : 0;
               h < lanes; ++h) {
            const auto weight =
                mixed_hermitian && h < 2 && !exchange ? value * .5 : value;
            const auto contribution =
                weight * d[offset(c, e) + h * channel_step];
            k[offset(a, b) + h * channel_step] += contribution;
            if constexpr (hermitian) {
              if (exchange && a == b) {
                k[offset(a, b) + h * channel_step] += contribution;
              }
            }
          }
        };
        add(p, s, q, r);
        if (complete || p != q) {
          add(q, s, p, r);
        }
        if (complete || r != s) {
          add(p, r, q, s);
        }
        if (complete || (p != q && r != s)) {
          add(q, r, p, s);
        }
        if (exchange && !hermitian) {
          add(r, q, s, p, true);
          if (complete || r != s) {
            add(s, q, r, p, true);
          }
          if (complete || p != q) {
            add(r, p, s, q, true);
          }
          if (complete || (p != q && r != s)) {
            add(s, p, r, q, true);
          }
        }
      }
    };
  }
  // Small density batches stream each distinct real-Coulomb orbit once.
  // All public layouts are packed into the private buffers before entry.
  template <std::size_t count>
  void ContractS8(bool with_j, bool with_k,
                  DensitySymmetry symmetry = DensitySymmetry::kGeneral,
                  std::optional<JKTaskRange> tasks = std::nullopt) {
    if (tasks || workers_ || main_.block.Size() || plan_.HasBorrowedPairs()) {
      if constexpr (count == 2 && std::same_as<A, double> &&
                    std::same_as<T, double>) {
        if (main_.block.Size() != 0) {
          if (with_k && symmetry == DensitySymmetry::kHermitian) {
            ContractS8Rows<count, true, true>(with_j, with_k, tasks);
          } else {
            ContractS8Rows<count, false, true>(with_j, with_k, tasks);
          }
          return;
        }
      }
      if constexpr (count == 1 && std::same_as<A, double> &&
                    std::same_as<T, double>) {
        if (with_k && symmetry == DensitySymmetry::kHermitian) {
          ContractS8Rows<count, true>(with_j, with_k, tasks);
          return;
        }
      }
      ContractS8Rows<count>(with_j, with_k, tasks);
      return;
    }
    const auto d = Values(0), j = Values(1), k = Values(2);
    if (with_j) {
      std::ranges::fill(j, T{});
    }
    if (with_k) {
      std::ranges::fill(k, T{});
    }
    const auto view = plan_.IntegralView();
    const auto* eri = view.Payload().data();
    const auto n = shape_[0];
    std::size_t address = 0;
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q <= p; ++q) {
        for (std::size_t r = 0; r <= p; ++r) {
          for (std::size_t s = 0; s <= (r == p ? q : r); ++s) {
            const auto value = eri[address++];
            const bool exchange = p != r || q != s;
            const auto offset = [&](std::size_t a, std::size_t b) {
              return (a * n + b) * count;
            };
            if (with_j) {
              for (std::size_t h = 0; h < count; ++h) {
                j[offset(p, q) + h] +=
                    value * (d[offset(s, r) + h] +
                             (r != s ? d[offset(r, s) + h] : T{}));
                if (exchange) {
                  j[offset(r, s) + h] +=
                      value * (d[offset(q, p) + h] +
                               (p != q ? d[offset(p, q) + h] : T{}));
                }
              }
            }
            if (with_k) {
              const auto add = [&](std::size_t a, std::size_t b, std::size_t c,
                                   std::size_t e) {
                for (std::size_t h = 0; h < count; ++h) {
                  k[offset(a, b) + h] += value * d[offset(c, e) + h];
                }
              };
              add(p, s, q, r);
              if (p != q) {
                add(q, s, p, r);
              }
              if (r != s) {
                add(p, r, q, s);
              }
              if (p != q && r != s) {
                add(q, r, p, s);
              }
              if (exchange) {
                add(r, q, s, p);
                if (r != s) {
                  add(s, q, r, p);
                }
                if (p != q) {
                  add(r, p, s, q);
                }
                if (p != q && r != s) {
                  add(s, p, r, q);
                }
              }
            }
          }
        }
      }
    }
    // Mirror only after all later rows have added their pair-exchange terms.
    if (with_j) {
      for (std::size_t p = 0; p < n; ++p) {
        for (std::size_t q = 0; q < p; ++q) {
          for (std::size_t h = 0; h < count; ++h) {
            j[(q * n + p) * count + h] = j[(p * n + q) * count + h];
          }
        }
      }
    }
  }
  // Hermitian K is B + transpose(B); each channel keeps its summation order.
  // ERI vectors are shared across channels, while accumulators stay separate.
  template <std::size_t count, bool hermitian = false>
  static void ContractS8Row(const double* eri, std::size_t length,
                            std::size_t n, std::size_t p, std::size_t q,
                            std::size_t r, const double* d, const double* dt,
                            double* j, double* k, double* kt, bool with_j,
                            bool with_k) {
    const auto pn = p * n, qn = q * n, rn = r * n, square = n * n;
    std::array<double, count> dj{}, dqr{}, dpr{}, drp{}, drq{};
    for (std::size_t h = 0; h < count; ++h) {
      const auto b = h * square;
      dj[h] = with_j
                  ? (hermitian ? dt[b + pn + q] : d[b + qn + p] + d[b + pn + q])
                  : 0.;
      dqr[h] = with_k ? d[b + qn + r] : 0.;
      dpr[h] = with_k ? d[b + pn + r] : 0.;
      drp[h] = with_k && !hermitian ? d[b + rn + p] : 0.;
      drq[h] = with_k && !hermitian ? d[b + rn + q] : 0.;
    }
    std::array<double, count> jpq{}, kpr{}, kqr{}, krq{}, krp{};
    std::size_t s = 0;
#if !defined(XSIMD_NO_SUPPORTED_ARCHITECTURE)
    using V = SimdBatch<double>;
    std::array<V, count> vj, vpr, vqr, vrq, vrp;
    vj.fill(V(0));
    vpr.fill(V(0));
    vqr.fill(V(0));
    vrq.fill(V(0));
    vrp.fill(V(0));
    const auto update = [](double* target, V value) {
      (V::load_unaligned(target) + value).store_unaligned(target);
    };
    for (; length - s >= V::size; s += V::size) {
      const auto g = V::load_unaligned(eri + s);
      for (std::size_t h = 0; h < count; ++h) {
        const auto b = h * square;
        if (with_j) {
          auto density = V::load_unaligned(dt + b + rn + s);
          if constexpr (!hermitian) {
            density += V::load_unaligned(d + b + rn + s);
          }
          vj[h] += g * density;
          update(j + b + rn + s, g * V(dj[h]));
        }
        if (with_k) {
          vpr[h] += g * V::load_unaligned(d + b + qn + s);
          vqr[h] += g * V::load_unaligned(d + b + pn + s);
          if constexpr (!hermitian) {
            vrq[h] += g * V::load_unaligned(dt + b + pn + s);
            vrp[h] += g * V::load_unaligned(dt + b + qn + s);
          }
          update(k + b + pn + s, g * V(dqr[h]));
          update(k + b + qn + s, g * V(dpr[h]));
          if constexpr (!hermitian) {
            update(kt + b + qn + s, g * V(drp[h]));
            update(kt + b + pn + s, g * V(drq[h]));
          }
        }
      }
    }
    for (std::size_t h = 0; h < count; ++h) {
      jpq[h] = xsimd::reduce_add(vj[h]);
      kpr[h] = xsimd::reduce_add(vpr[h]);
      kqr[h] = xsimd::reduce_add(vqr[h]);
      if constexpr (!hermitian) {
        krq[h] = xsimd::reduce_add(vrq[h]);
        krp[h] = xsimd::reduce_add(vrp[h]);
      }
    }
#endif
    for (; s < length; ++s) {
      const auto g = eri[s];
      for (std::size_t h = 0; h < count; ++h) {
        const auto b = h * square;
        if (with_j) {
          jpq[h] +=
              g * (hermitian ? dt[b + rn + s] : dt[b + rn + s] + d[b + rn + s]);
          j[b + rn + s] += g * dj[h];
        }
        if (with_k) {
          kpr[h] += g * d[b + qn + s];
          kqr[h] += g * d[b + pn + s];
          if constexpr (!hermitian) {
            krq[h] += g * dt[b + pn + s];
            krp[h] += g * dt[b + qn + s];
          }
          k[b + pn + s] += g * dqr[h];
          k[b + qn + s] += g * dpr[h];
          if constexpr (!hermitian) {
            kt[b + qn + s] += g * drp[h];
            kt[b + pn + s] += g * drq[h];
          }
        }
      }
    }
    for (std::size_t h = 0; h < count; ++h) {
      const auto b = h * square;
      if (with_j) {
        j[b + pn + q] += jpq[h];
      }
      if (with_k) {
        k[b + pn + r] += kpr[h];
        k[b + qn + r] += kqr[h];
        if constexpr (!hermitian) {
          k[b + rn + q] += krq[h];
          k[b + rn + p] += krp[h];
        }
      }
    }
  }
  // Each canonical pair row is consumed once; only private J/K are scattered.
  template <std::size_t count, bool hermitian = false,
            bool channel_major = false, bool mixed_hermitian = false>
  void ContractS8Rows(bool with_j, bool with_k,
                      std::optional<JKTaskRange> tasks = std::nullopt) {
    const auto elements = ArrayProduct(shape_), n = shape_[0];
    const auto square = ArrayMultiply(n, n);
    const auto view = plan_.IntegralView();
    const auto* eri = view.Payload().data();
    const auto rows = PairCount(n, PairKind::kSymmetric);
    const bool pair_matrix = plan_.HasBorrowedPairs();
    const auto selected = tasks.value_or(JKTaskRange{0, rows});
    const auto owned = selected.Count();
    const bool partial =
        selected.begin != 0 || selected.end != rows || selected.step != 1;
    const auto workers = workers_ ? std::span(*workers_) : std::span<Worker>{};
    for (auto& worker : workers) {
      std::copy_n(main_.values.Span().begin(), elements,
                  worker.values.Span().begin());
    }
    const auto total = PairCount(rows, PairKind::kSymmetric);
    const auto parts = workers.size() + 1;
    const auto boundary = [&](std::size_t part) {
      if (part == parts) {
        return rows;
      }
      const auto offset = total / parts * part + std::min(total % parts, part);
      return PairCoordinates(offset, rows, PairKind::kSymmetric)[0];
    };
    const auto run = [&](std::size_t w) {
      auto& worker = w == 0 ? main_ : workers[w - 1];
      // Bind planes once: numerical stores cannot change their extents.
      const auto d = Values(0, worker.values.Span()),
                 j = Values(1, worker.values.Span()),
                 k = Values(2, worker.values.Span());
      std::fill(worker.values.Span().begin() + elements,
                worker.values.Span().end(), T{});
      if constexpr ((count == 1 || channel_major) && std::same_as<A, double> &&
                    std::same_as<T, double>) {
        if (worker.block.Size()) {
          auto scratch = worker.block.Span();
          std::ranges::fill(scratch.subspan(elements), 0.);
          if constexpr (count > 1) {
            // All worker densities were copied before any private conversion.
            for (std::size_t i = 0; i < square; ++i) {
              for (std::size_t h = 0; h < count; ++h) {
                scratch[h * square + i] = d[i * count + h];
              }
            }
            std::copy_n(scratch.data(), elements, d.data());
          }
          // Hermitian K uses D directly; reuse DT for strict-lower J sums.
          if (!hermitian || with_j) {
            for (std::size_t h = 0; h < count; ++h) {
              const auto base = h * square;
              for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t j = 0; j < (hermitian ? i : n); ++j) {
                  scratch[base + i * n + j] =
                      hermitian ? d[base + j * n + i] + d[base + i * n + j]
                                : d[base + j * n + i];
                }
              }
            }
          }
        }
      }
      const auto add = CoulombAccumulator<count, false, channel_major, false,
                                          mixed_hermitian>(
          with_j, with_k, worker.values.Span());
      const auto full = CoulombAccumulator<count, true, channel_major, false,
                                           mixed_hermitian>(
          with_j, with_k, worker.values.Span());
      // Equal packed-integral ranges balance work without changing row owners.
      {
        const auto begin = partial ? std::min(w, owned) : boundary(w);
        const auto end = partial ? owned : boundary(w + 1);
        const auto step = partial ? parts : 1;
        const auto count_rows = JKTaskRange{begin, end, step}.Count();
        auto [p, q] =
            PairCoordinates(partial ? 0 : begin, n, PairKind::kSymmetric);
        auto address = PairCount(begin, PairKind::kSymmetric);
        for (std::size_t index = 0; index < count_rows; ++index) {
          const auto row =
              partial ? selected.begin + (begin + index * step) * selected.step
                      : begin + index;
          if (partial) {
            const auto coordinates =
                PairCoordinates(row, n, PairKind::kSymmetric);
            p = coordinates[0];
            q = coordinates[1];
            address = PairCount(row, PairKind::kSymmetric);
          }
          if (pair_matrix) {
            address = row * rows;
          }
          for (std::size_t r = 0; r <= p; ++r) {
            const auto last = r == p ? q : r;
            if (p != q) {
              if constexpr ((count == 1 || channel_major) &&
                            std::same_as<A, double> &&
                            std::same_as<T, double>) {
                if (worker.block.Size()) {
                  if (last) {
                    // General K needs more accumulators; keep one channel live.
                    constexpr auto width = hermitian ? count : 1UZ;
                    for (std::size_t h = 0; h < count; h += width) {
                      const auto base = h * square;
                      ContractS8Row<width, hermitian>(
                          eri + address, last, n, p, q, r, d.data() + base,
                          worker.block.Span().data() + base, j.data() + base,
                          hermitian
                              ? worker.block.Span().data() + elements + base
                              : k.data() + base,
                          worker.block.Span().data() + elements + base, with_j,
                          with_k);
                    }
                  }
                  address += last;
                } else {
                  for (std::size_t s = 0; s < last; ++s) {
#if defined(__clang__)
                    [[clang::always_inline]]
#endif
                    full(p, q, r, s, eri[address++]);
                  }
                }
              } else {
                for (std::size_t s = 0; s < last; ++s) {
#if defined(__clang__)
                  [[clang::always_inline]]
#endif
                  full(p, q, r, s, eri[address++]);
                }
              }
              add(p, q, r, last, eri[address++]);
            } else {
              for (std::size_t s = 0; s <= last; ++s) {
                add(p, q, r, s, eri[address++]);
              }
            }
          }
          if (++q > p) {
            ++p;
            q = 0;
          }
        }
      }
      if constexpr ((count == 1 || channel_major) && std::same_as<A, double> &&
                    std::same_as<T, double>) {
        if (with_k && worker.block.Size()) {
          const auto kt = worker.block.Span().subspan(elements);
          for (std::size_t h = 0; h < count; ++h) {
            const auto base = h * square;
            for (std::size_t i = 0; i < n; ++i) {
              for (std::size_t j = 0; j < n; ++j) {
                if constexpr (hermitian) {
                  k[base + i * n + j] +=
                      kt[base + i * n + j] + kt[base + j * n + i];
                } else {
                  k[base + i * n + j] += kt[base + j * n + i];
                }
              }
            }
          }
        }
      }
      if constexpr (mixed_hermitian) {
        // Distinct pair orbits supply B; self-exchanged orbits supply B/2.
        for (std::size_t i = 0; i < n; ++i) {
          for (std::size_t j = 0; j <= i; ++j) {
            for (std::size_t h = 0; h < 2; ++h) {
              const auto ij = (i * n + j) * count + h;
              const auto ji = (j * n + i) * count + h;
              const auto value = k[ij] + std::conj(k[ji]);
              k[ij] = value;
              k[ji] = std::conj(value);
            }
          }
        }
      }
      if constexpr (channel_major && count > 1) {
        for (std::size_t part = 1; part < 3; ++part) {
          if ((part == 1 && !with_j) || (part == 2 && !with_k)) {
            continue;
          }
          const auto plane = Values(part, worker.values.Span());
          const auto scratch = worker.block.Span();
          for (std::size_t i = 0; i < square; ++i) {
            for (std::size_t h = 0; h < count; ++h) {
              scratch[i * count + h] = plane[h * square + i];
            }
          }
          std::copy_n(scratch.data(), elements, plane.data());
        }
      }
    };
    if (workers_) {
      context_->ForEach(workers.size() + 1,
                        [&](std::size_t w, WorkerContext&) { run(w); });
    } else {
      run(0);
    }
    for (const auto& worker : workers) {
      for (std::size_t part = 1; part < 3; ++part) {
        if ((part == 1 && !with_j) || (part == 2 && !with_k)) {
          continue;
        }
        const auto from =
            worker.values.Span().subspan(part * elements, elements);
        const auto to = Values(part);
        for (std::size_t i = 0; i < elements; ++i) {
          to[i] += from[i];
        }
      }
    }
    if (with_j) {
      MirrorJ<count>();
    }
  }
  template <bool pair_exchange, std::size_t count, bool split_jk = false>
  auto Accumulator(bool with_j, bool with_k, std::span<T> storage) {
    const auto n = shape_[0], lanes = count ? count : rhs_;
    const auto d = Values(0, storage), j = Values(1, storage),
               k = Values(2, storage);
    return [=](std::array<std::size_t, 4> index, A integral) {
      if constexpr (pair_exchange) {
        index = {index[2], index[3], index[0], index[1]};
      }
      const auto [p, q, r, s] = index;
      for (std::size_t h = 0; h < lanes; h += split_jk ? 2 : 1) {
        if (with_j) {
          j[(p * n + q) * lanes + h] += integral * d[(s * n + r) * lanes + h];
        }
        if (with_k) {
          const auto k_lane = h + (split_jk ? 1 : 0);
          k[(p * n + s) * lanes + k_lane] +=
              integral * d[(q * n + r) * lanes + k_lane];
        }
      }
    };
  }

 public:
  // The callback must not retain views or reenter this binding. Shell storage
  // keeps the plan's symmetry convention; this visitor does not expand real s8.
  template <class Consumer>
  JKReport ForEachIntegralBlock(Consumer&& consume,
                                JKTaskRange tasks = {0, kMaxAllocation},
                                JKShellBlockCache<A>* cache = nullptr) {
    return IntegralBlocks(tasks.Intersect({0, plan_.Integrals().Size()}), main_,
                          std::forward<Consumer>(consume), cache);
  }

  // For identical density operators, one raw shell block serves both
  // orientations of distinct shell pairs. The consumer applies the order.
  template <class Consumer>
  JKReport ForEachSpinorMOPairBlock(Consumer&& consume,
                                    JKTaskRange tasks = {0, kMaxAllocation}) {
    return ForEachSpinorMOPairOrbit(
        [&](const auto& first, const auto& shells, auto block, bool paired) {
          consume(first, shells, block, JKIntegralOrder::kNative);
          if (paired) {
            consume(first, shells, block, JKIntegralOrder::kPairExchange);
          }
        },
        tasks);
  }

  // For a self-exchanged shell quartet the complete block is already present.
  template <class Consumer>
  JKReport ForEachSpinorMOPairOrbit(Consumer&& consume,
                                    JKTaskRange tasks = {0, kMaxAllocation},
                                    JKShellBlockCache<A>* cache = nullptr) {
    if constexpr (std::same_as<A, std::complex<double>>) {
      const auto request = plan_.Integrals().Request();
      const auto op = request.op;
      if (request.representation == AoRepresentation::kSpinor &&
          (spinor_orbit_ == 8 || op == GtoOperator::kGauntLSLS ||
           op == GtoOperator::kGauntSLSL || op == GtoOperator::kBreitLSLS ||
           op == GtoOperator::kBreitSLSL)) {
        const auto n = plan_.Molecule().layout.shells.size();
        const auto pairs = ArrayMultiply(n, n);
        ArrayRequire(plan_.Integrals().Size() == ArrayMultiply(pairs, pairs),
                     ArrayErrorCode::kLayout);
        return IntegralBlocks<IntegralVisit::kPairExchange>(
            tasks.Intersect({0, PairCount(pairs, PairKind::kSymmetric)}), main_,
            [&](const auto& first, const auto& shells, auto block) {
              consume(first, shells, block,
                      shells[0] != shells[2] || shells[1] != shells[3]);
            },
            cache);
      }
    }
    return ForEachIntegralBlock(
        [&](const auto& first, const auto& shells, auto block) {
          consume(first, shells, block, false);
        },
        tasks, cache);
  }

 private:
  enum class IntegralVisit : std::uint8_t { kNative, kKramers, kPairExchange };
  static auto SpinorOrbit(std::array<std::size_t, 4> index) {
    const auto [p, q, r, s] = index;
    return std::array{index,
                      std::array{q, p, r, s},
                      std::array{p, q, s, r},
                      std::array{q, p, s, r},
                      std::array{r, s, p, q},
                      std::array{r, s, q, p},
                      std::array{s, r, p, q},
                      std::array{s, r, q, p}};
  }
  template <IntegralVisit visit>
  std::size_t IntegralTaskIndex(std::size_t task) const {
    const auto molecule = plan_.Molecule();
    auto source_task = task;
    if constexpr (visit == IntegralVisit::kPairExchange) {
      const auto n = molecule.layout.shells.size();
      const auto pairs = n * n;
      const auto pq = PairCoordinates(task, pairs, PairKind::kSymmetric);
      return pq[0] * pairs + pq[1];
    } else if constexpr (visit == IntegralVisit::kKramers &&
                         std::same_as<A, std::complex<double>>) {
      if (spinor_orbit_ > 1) {
        const auto n = molecule.layout.shells.size();
        const auto pairs = PairCount(n, PairKind::kSymmetric);
        const auto pq = spinor_orbit_ == 8
                            ? PairCoordinates(task, pairs, PairKind::kSymmetric)
                            : std::array{task / pairs, task % pairs};
        const auto bra = PairCoordinates(pq[0], n, PairKind::kSymmetric);
        const auto ket = PairCoordinates(pq[1], n, PairKind::kSymmetric);
        auto first = bra[1] * n + bra[0], second = ket[1] * n + ket[0];
        // Canonical shells use lexicographic, not triangular-pair, order.
        if (spinor_orbit_ == 8 && first > second) {
          std::swap(first, second);
        }
        source_task = first * n * n + second;
      }
    }
    return source_task;
  }
  template <IntegralVisit visit = IntegralVisit::kNative, class Consumer>
  JKReport IntegralBlocks(JKTaskRange range, Worker& worker, Consumer&& consume,
                          JKShellBlockCache<A>* cache = nullptr) {
    ArrayRequire(plan_.Algorithm() == JKAlgorithm::kDirect,
                 ArrayErrorCode::kLayout);
    const auto& integrals = plan_.Integrals();
    const auto molecule = plan_.Molecule();
    const std::array inputs{molecule};
    const auto offsets =
        molecule.layout.ao_loc[as<std::size_t>(plan_.Frame().representation)];
    std::size_t batches = 0;
    const auto count = range.Count();
    for (std::size_t ordinal = 0; ordinal < count; ++ordinal) {
      const auto task = range.begin + ordinal * range.step;
      const auto source_task = IntegralTaskIndex<visit>(task);
      const auto quartet = integrals.ShellTask(source_task);
      std::array<std::size_t, 4> shape{}, first{}, shells{};
      for (std::size_t axis = 0; axis < 4; ++axis) {
        shells[axis] = quartet.axes[axis].shell;
        first[axis] = offsets[shells[axis]];
        shape[axis] = offsets[shells[axis] + 1] - first[axis];
      }
      const auto cached =
          cache ? cache->Next(ArrayProduct(shape)) : std::span<A>{};
      const NDArray<A, 4> block(cached.empty() ? worker.block.Span() : cached,
                                shape);
      if (cached.empty() || !cache->Ready()) {
        const std::array outputs{block.AsDynamic()};
        worker.engine->ComputeBatch(inputs, source_task, outputs);
        ++batches;
      }
      consume(first, shells, block.AsConst());
    }
    return {batches, count};
  }

  template <std::size_t count>
  void MirrorJ() {
    const auto j = Values(1);
    const auto n = shape_[0], lanes = count ? count : rhs_;
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < p; ++q) {
        for (std::size_t h = 0; h < lanes; ++h) {
          j[(q * n + p) * lanes + h] = j[(p * n + q) * lanes + h];
        }
      }
    }
  }
  // Kramers phases factor into density/output pairs. Scratch is either the
  // coupled peer block or unused capacity beyond the current integral block.
  template <bool coupled, bool pair_exchange = false>
  void ContractSpinorBlock(Worker& worker, std::span<A> scratch,
                           const std::array<std::size_t, 4>& first,
                           std::span<const std::size_t> shape,
                           const std::array<bool, 8>& extra, bool with_j,
                           bool with_k, Worker* peer = nullptr) {
    const BlasThreadScope threads(1);
    const auto n = shape_[0];
    constexpr auto lanes = coupled ? 2UZ : 1UZ;
    T* packed;
    T* result;
    if constexpr (coupled) {
      // RKB consumes even J / odd K; the other lanes are private scratch.
      packed = Values(1, worker.values.Span()).data() + 1;
      result = Values(2, worker.values.Span()).data();
    } else {
      const auto extent = *std::ranges::max_element(shape);
      packed = scratch.data() + ArrayProduct(shape);
      result = packed + extent * extent;
    }
    const auto orbit = SpinorOrbit({0, 1, 2, 3});
    const auto pair = [&](std::array<std::size_t, 2> axes, std::size_t i,
                          std::size_t j, unsigned mask, bool swap) {
      auto a = first[axes[0]] + i, b = first[axes[1]] + j;
      int phase = 1;
      if (mask & (1U << axes[0])) {
        const auto partner = partners_.Span()[a];
        a = partner.index;
        phase *= partner.phase;
      }
      if (mask & (1U << axes[1])) {
        const auto partner = partners_.Span()[b];
        b = partner.index;
        phase *= partner.phase;
      }
      return std::pair{swap ? b * n + a : a * n + b, phase};
    };
    const auto contract = [&](const A* matrix, std::array<std::size_t, 2> rows,
                              std::array<std::size_t, 2> cols,
                              std::array<std::size_t, 2> free,
                              std::array<std::size_t, 2> sum, unsigned mask,
                              Worker& target, bool exchange) {
      const auto lane = coupled && exchange ? 1UZ : 0UZ;
      const auto density = Values(0, target.values.Span());
      auto output = Values(exchange ? 2 : 1, target.values.Span());
      ContractPairPanelInto<lanes>(
          matrix, shape, rows, cols, free, sum, packed, result,
          [&](auto axes, auto i, auto j, bool swap) {
            const auto [index, phase] = pair(axes, i, j, mask, swap);
            return double(phase) * density[lanes * index + lane];
          },
          [&](auto axes, auto i, auto j, bool swap, T value) {
            const auto [index, phase] = pair(axes, i, j, mask, swap);
            output[lanes * index + lane] += double(phase) * value;
          });
    };
    const auto apply = [&](const A* matrix, std::array<std::size_t, 2> rows,
                           std::array<std::size_t, 2> cols, std::size_t t,
                           bool exchange) {
      auto index = orbit[t];
      if constexpr (pair_exchange) {
        index = {index[2], index[3], index[0], index[1]};
      }
      const auto [a, b, c, d] = index;
      const auto mask = (t & 1 ? 3U : 0U) | (t & 2 ? 12U : 0U);
      contract(matrix, rows, cols, {a, exchange ? d : b}, {exchange ? b : d, c},
               mask, worker, exchange);
      if constexpr (coupled) {
        contract(matrix, rows, cols, {c, exchange ? b : d},
                 {exchange ? d : b, a}, mask, *peer, exchange);
      }
    };
    if (with_j) {
      for (std::size_t t = 0; t < spinor_orbit_; ++t) {
        if (t == 0 || extra[t]) {
          apply(worker.block.Data(), {0, 1}, {2, 3}, t, false);
        }
      }
    }
    if (with_k) {
      for (std::size_t family = 0; family < 2; ++family) {
        const std::array rows{0UZ, family ? 2UZ : 3UZ},
            cols{1UZ, family ? 3UZ : 2UZ};
        PermutePairPanelInto(worker.block.Data(), shape, family,
                             scratch.data());
        for (std::size_t t = 0; t < spinor_orbit_; ++t) {
          if ((t == 0 || extra[t]) &&
              (((t & 3) == 1 || (t & 3) == 2) == (family == 1))) {
            apply(scratch.data(), rows, cols, t, true);
          }
        }
      }
    }
  }
  template <bool pair_exchange, std::size_t count, bool coupled = false,
            bool hermitian = false>
  JKReport DirectRange(Worker& worker, JKTaskRange range, bool with_j,
                       bool with_k, Worker* peer = nullptr) {
    const auto accumulate = [&] {
      const auto first = Accumulator<pair_exchange, count, coupled>(
          with_j, with_k, worker.values.Span());
      if constexpr (coupled) {
        const auto second = Accumulator<!pair_exchange, count, coupled>(
            with_j, with_k, peer->values.Span());
        return
            [first, second](const std::array<std::size_t, 4>& index, A value) {
              first(index, value);
              second(index, value);
            };
      } else {
        return first;
      }
    }();
    const bool coulomb = plan_.RealCoulomb();
    const auto report = IntegralBlocks<IntegralVisit::kKramers>(
        range, worker,
        [&](const auto& first, const auto& shells, NDArray<const A, 4> block) {
          // A fixed shell block already contains its internal AO permutations.
          std::array<bool, 8> extra{};
          if constexpr (std::same_as<A, std::complex<double>>) {
            const auto orbit = SpinorOrbit(shells);
            for (std::size_t t = 1; t < spinor_orbit_; ++t) {
              extra[t] = true;
              for (std::size_t u = 0; u < t; ++u) {
                extra[t] = extra[t] && orbit[t] != orbit[u];
              }
            }
          }
          const auto shape = block.shape();
          if constexpr (std::same_as<A, std::complex<double>> &&
                        ConfiguredBlasCapabilities().backend ==
                            BlasBackend::kMkl) {
            if (block.Size() >= 4096 &&
                block.Size() <= BlasCapabilities::kIntegerLimit) {
              if constexpr (coupled && count == 2) {
                ContractSpinorBlock<true>(worker, peer->block.Span(), first,
                                          shape, extra, with_j, with_k, peer);
                return;
              } else if constexpr (!coupled && count == 1) {
                const auto extent = *std::ranges::max_element(shape);
                const auto available = worker.block.Size() - block.Size();
                if (spinor_orbit_ == 8 && block.Size() <= available &&
                    extent * extent <= (available - block.Size()) / 2) {
                  ContractSpinorBlock<false, pair_exchange>(
                      worker, worker.block.Span().subspan(block.Size()), first,
                      shape, extra, with_j, with_k);
                  return;
                }
              }
            }
          }
          const auto run = [&]<bool complete>() {
            const auto add =
                CoulombAccumulator<count, complete, false, hermitian>(
                    with_j, with_k, worker.values.Span());
            std::size_t linear = 0;
            for (std::size_t i = 0; i < shape[0]; ++i) {
              for (std::size_t j = 0; j < shape[1]; ++j) {
                for (std::size_t k = 0; k < shape[2]; ++k) {
                  for (std::size_t l = 0; l < shape[3]; ++l, ++linear) {
                    const auto p = first[0] + i, q = first[1] + j,
                               r = first[2] + k, s = first[3] + l;
                    if constexpr (!complete) {
                      if (!coulomb) {
                        const auto value = worker.block.Span()[linear];
                        if constexpr (std::same_as<A, std::complex<double>>) {
                          if (value == A{}) {
                            continue;
                          }
                        }
                        accumulate({p, q, r, s}, value);
                        if constexpr (std::same_as<A, std::complex<double>>) {
                          if (spinor_orbit_ > 1) {
                            // Signed Kramers reversal acts on the basis, never
                            // on D.
                            const auto bp = partners_.Span()[p],
                                       bq = partners_.Span()[q],
                                       br = partners_.Span()[r],
                                       bs = partners_.Span()[s];
                            const auto bra =
                                           value * double(bp.phase * bq.phase),
                                       ket =
                                           value * double(br.phase * bs.phase),
                                       both = bra * double(br.phase * bs.phase);
                            if (extra[1]) {
                              accumulate({bq.index, bp.index, r, s}, bra);
                            }
                            if (extra[2]) {
                              accumulate({p, q, bs.index, br.index}, ket);
                            }
                            if (extra[3]) {
                              accumulate(
                                  {bq.index, bp.index, bs.index, br.index},
                                  both);
                            }
                            if (extra[4]) {
                              accumulate({r, s, p, q}, value);
                            }
                            if (extra[5]) {
                              accumulate({r, s, bq.index, bp.index}, bra);
                            }
                            if (extra[6]) {
                              accumulate({bs.index, br.index, p, q}, ket);
                            }
                            if (extra[7]) {
                              accumulate(
                                  {bs.index, br.index, bq.index, bp.index},
                                  both);
                            }
                          }
                        }
                        continue;
                      }
                      if ((shells[0] == shells[1] && p < q) ||
                          (shells[2] == shells[3] && r < s) ||
                          (shells[0] == shells[2] && shells[1] == shells[3] &&
                           (p < r || (p == r && q < s)))) {
                        continue;
                      }
                    }
                    add(p, q, r, s, worker.block.Span()[linear]);
                  }
                }
              }
            }
          };
          if constexpr (std::same_as<A, double>) {
            if (coulomb && shells[0] != shells[1] && shells[2] != shells[3] &&
                (shells[0] != shells[2] || shells[1] != shells[3])) {
              run.template operator()<true>();
            } else {
              run.template operator()<false>();
            }
          } else {
            run.template operator()<false>();
          }
        });
    return report;
  }
  std::size_t NativeTaskCount() const {
    auto tasks = plan_.Integrals().Size();
    if constexpr (std::same_as<A, std::complex<double>>) {
      if (spinor_orbit_ > 1) {
        const auto pairs = PairCount(plan_.Molecule().layout.shells.size(),
                                     PairKind::kSymmetric);
        tasks = spinor_orbit_ == 8 ? PairCount(pairs, PairKind::kSymmetric)
                                   : ArrayMultiply(pairs, pairs);
      }
    }
    return tasks;
  }
  template <bool pair_exchange, std::size_t count, bool coupled = false,
            bool hermitian = false>
  JKReport Direct(bool with_j, bool with_k, JKWorkspace* peer = nullptr,
                  std::optional<JKTaskRange> subset = std::nullopt) {
    const auto range = subset.value_or(JKTaskRange{0, NativeTaskCount()});
    const auto tasks = range.Count();
    main_.batches = 0;
    if (workers_) {
      const auto elements = ArrayProduct(shape_);
      const auto initialize = [&](JKWorkspace& target) {
        for (auto& worker : *target.workers_) {
          worker.batches = 0;
          std::copy_n(target.main_.values.Span().begin(), elements,
                      worker.values.Span().begin());
          std::fill(worker.values.Span().begin() + elements,
                    worker.values.Span().end(), T{});
        }
      };
      initialize(*this);
      if constexpr (coupled) {
        initialize(*peer);
      }
      const auto chunk_size =
          std::same_as<A, std::complex<double>> && spinor_orbit_ > 1 &&
                  (plan_.Integrals().Request().op != GtoOperator::kCoulomb ||
                   plan_.Integrals().Request().backend == GtoBackend::kMd)
              ? 1UZ
              : 8UZ;
      std::atomic<std::size_t> next{0};
      context_->ForEach(workers_->size() + 1, [&](std::size_t w,
                                                  WorkerContext&) {
        auto& worker = w == 0 ? main_ : (*workers_)[w - 1];
        for (;;) {
          const auto chunk = next.fetch_add(1, std::memory_order_relaxed);
          const auto chunks = tasks / chunk_size + (tasks % chunk_size != 0);
          if (chunk >= chunks) {
            break;
          }
          const auto begin = chunk * chunk_size;
          const auto end = begin + std::min(tasks - begin, chunk_size);
          const JKTaskRange selected{
              range.begin + begin * range.step,
              end == tasks ? range.end : range.begin + end * range.step,
              range.step};
          Worker* other = nullptr;
          if constexpr (coupled) {
            other = w == 0 ? &peer->main_ : &(*peer->workers_)[w - 1];
          }
          worker.batches +=
              DirectRange<pair_exchange, count, coupled, hermitian>(
                  worker, selected, with_j, with_k, other)
                  .integral_batches;
        }
      });
      const auto reduce = [&](JKWorkspace& target) {
        for (auto& worker : *target.workers_) {
          target.main_.batches += worker.batches;
          for (std::size_t part = 1; part < 3; ++part) {
            if ((part == 1 && !with_j) || (part == 2 && !with_k)) {
              continue;
            }
            const auto source = target.Values(part, worker.values.Span()),
                       destination = target.Values(part);
            for (std::size_t i = 0; i < elements; ++i) {
              destination[i] += source[i];
            }
          }
        }
      };
      reduce(*this);
      if constexpr (coupled) {
        reduce(*peer);
      }
    } else {
      main_.batches = DirectRange<pair_exchange, count, coupled, hermitian>(
                          main_, range, with_j, with_k,
                          [&]() -> Worker* {
                            if constexpr (coupled) {
                              return &peer->main_;
                            } else {
                              return nullptr;
                            }
                          }())
                          .integral_batches;
    }
    if (plan_.RealCoulomb() && with_j) {
      MirrorJ<count>();
    }
    if constexpr (hermitian) {
      // Pair-exchanged K terms are transposes; diagonals were counted in place.
      auto k = Values(2);
      for (std::size_t p = 0; p < shape_[0]; ++p) {
        for (std::size_t q = 0; q < p; ++q) {
          for (std::size_t h = 0; h < count; ++h) {
            auto& lower = k[(p * shape_[0] + q) * count + h];
            auto& upper = k[(q * shape_[0] + p) * count + h];
            lower += upper;
            upper = lower;
          }
        }
      }
    }
    return {main_.batches, plan_.Integrals().Size()};
  }
  const JKPlan<A>& plan_;
  std::size_t rhs_, external_bytes_ = 0;
  JKIntegralOrder order_;
  bool stream_s8_ = false;
  std::size_t spinor_orbit_ = 1;
  std::array<std::size_t, 3> shape_{};
  BudgetAllocator<true> budget_;
  PmrResource resource_;
  ExecutionContext* context_;
  Worker main_;
  std::shared_ptr<FittedJK<A, T>> fitted_;
  Buffer<SpinorPartner> partners_;
  Buffer<T> panels_;
  std::optional<std::pmr::vector<Worker>> workers_;
  std::optional<SymmetryEinsumPlan<T, A, T>> j_plan_, k_plan_;
  [[no_unique_address]] std::conditional_t<
      std::same_as<A, std::complex<double>>,
      std::optional<BudgetAllocator<true>>, NoScalarCoulomb> scalar_budget_;
  [[no_unique_address]] std::conditional_t<
      std::same_as<A, std::complex<double>>, std::shared_ptr<ScalarCoulomb>,
      NoScalarCoulomb> scalar_coulomb_;
};

// Full kappa=0 basis change, not a Hermitian/Kramers projection. Four spin
// blocks use the existing real-spherical Coulomb engine and fixed RHS loop.
template <class A, class T>
struct JKWorkspace<A, T>::ScalarCoulomb {
  using C = std::complex<double>;
  BudgetAllocator<true> budget;
  JKPlan<double> plan;
  JKWorkspace<double, C> work;
  Buffer<C> values;
  std::size_t n;
  GtoSpinorTransform angular;

  explicit ScalarCoulomb(JKWorkspace& parent, JKAlgorithm algorithm,
                         EinsumExecutionPolicy execution = {})
      : budget(parent.scalar_budget_->GetAllocator(), Remaining(parent)),
        plan(parent.plan_.Molecule(), Request(parent), algorithm,
             GtoSymmetry::kS8, budget.GetAllocator(), *parent.context_,
             budget.Limit()),
        work(plan, 4, budget.GetAllocator(), execution,
             JKIntegralOrder::kNative, parent.context_),
        values(GtoAllocate<C>(
            budget.GetAllocator(),
            ArrayMultiply(6,
                          ArrayMultiply(parent.shape_[0], parent.shape_[0])))),
        n(plan.Frame().dimension),
        angular(parent.plan_.Molecule(), budget.GetAllocator()) {
    ArrayRequire(parent.shape_[0] == ArrayMultiply(2, n),
                 ArrayErrorCode::kLayout);
  }
  static std::size_t Remaining(const JKWorkspace& parent) {
    const auto used = ArraySizeAdd(
        parent.PreparedBytes(),
        ArraySizeAdd(
            ScalarCoulombExternalBytes(parent.plan_, parent.context_),
            ArrayMultiply(ArrayProduct(parent.shape_), 3 * sizeof(T))));
    ArrayRequire(used < parent.plan_.Limit(), ArrayErrorCode::kWorkspace);
    return parent.plan_.Limit() - used;
  }
  static GtoRequest Request(const JKWorkspace& parent) {
    auto request = parent.plan_.Integrals().Request();
    request.representation = AoRepresentation::kSpherical;
    return request;
  }
  NDArray<C, 2> Matrix(std::size_t part) {
    const auto count = ArrayMultiply(4, ArrayMultiply(n, n));
    return {values.Span().subspan(part * count, count), {2 * n, 2 * n}};
  }
  void Check(std::span<const DensityView<T>> densities,
             std::span<const JKOutput<T>> outputs, bool with_j,
             bool with_k) const {
    for (const auto& density : densities) {
      ArrayCheckScratch(values.Span(), density.matrix);
    }
    for (const auto& output : outputs) {
      if (with_j) {
        ArrayCheckScratch(values.Span(), output.j);
        ArrayCheckScratch(std::span(this, 1), output.j);
      }
      if (with_k) {
        ArrayCheckScratch(values.Span(), output.k);
        ArrayCheckScratch(std::span(this, 1), output.k);
      }
    }
  }
  JKReport Compute(NDArray<const C, 2> density, NDArray<C, 2> result_j,
                   NDArray<C, 2> result_k, bool with_j, bool with_k,
                   bool hermitian,
                   std::optional<JKTaskRange> tasks = std::nullopt) {
    const BlasThreadScope threads(1);
    using Product = GtoSpinorTransform::Product;
    const auto temp = Matrix(0), uncoupled = Matrix(1), j = Matrix(2),
               k = Matrix(3);
    angular.ApplyInto(density, temp);
    angular.ApplyInto<Product::kRightAdjoint>(temp.AsConst(), uncoupled);
    std::array<DensityView<C>, 4> inputs;
    std::array<JKOutput<C>, 4> outputs;
    const auto small = ArrayMultiply(n, n), offset = ArrayMultiply(16, small);
    const auto channels = hermitian ? 3UZ : 4UZ;
    const auto block = [&](std::size_t h) {
      return hermitian ? std::array{0UZ, 3UZ, 1UZ}[h] : h;
    };
    for (std::size_t h = 0; h < channels; ++h) {
      inputs[h] = {plan.Frame(),
                   SpinorBlock(uncoupled.AsConst(), block(h) / 2, block(h) % 2),
                   hermitian && h < 2 ? DensitySymmetry::kHermitian
                                      : DensitySymmetry::kGeneral};
      outputs[h] = {
          {values.Span().subspan(offset + 2 * h * small, small), {n, n}},
          {values.Span().subspan(offset + (2 * h + 1) * small, small), {n, n}}};
    }
    const NDArray<C, 2> charge(values.Span().subspan(offset + 6 * small, small),
                               {n, n});
    const NDArray<C, 2> charge_j(
        values.Span().subspan(offset + 7 * small, small), {n, n});
    bool charge_only =
        hermitian && with_j && plan.Algorithm() == JKAlgorithm::kInCore;
    if (charge_only) {
      CopyInto(inputs[0].matrix, charge);
      CopyInto(inputs[1].matrix, charge, C{1}, C{1});
      charge_only = std::ranges::all_of(charge.Storage(), [](C value) {
        return std::isfinite(value.real()) && std::isfinite(value.imag());
      });
    }
    auto report = work.ComputePrefix(std::span(inputs).first(channels),
                                     std::span(outputs).first(channels),
                                     with_j && !charge_only, with_k, tasks);
    if (with_j) {
      if (charge_only) {
        const std::array charge_input{DensityView<C>{
            plan.Frame(), charge.AsConst(), DensitySymmetry::kHermitian}};
        const std::array charge_output{JKOutput<C>{charge_j, {}}};
        const auto charge_report =
            work.ComputePrefix(charge_input, charge_output, true, false, tasks);
        report.integral_batches += charge_report.integral_batches;
        report.shell_quartets += charge_report.shell_quartets;
        CopyInto(charge_j.AsConst(), outputs[0].j);
      } else {
        CopyInto(outputs[hermitian ? 1 : 3].j.AsConst(), outputs[0].j, C{1},
                 C{1});
      }
      FillInto(j, C{});
      for (std::size_t spin = 0; spin < 2; ++spin) {
        CopyInto(outputs[0].j.AsConst(), SpinorBlock(j, spin, spin));
      }
      angular.ApplyInto<Product::kLeftAdjoint>(j.AsConst(), temp);
      angular.ApplyInto<Product::kRight>(temp.AsConst(), result_j);
    }
    if (with_k) {
      for (std::size_t h = 0; h < channels; ++h) {
        CopyInto(outputs[h].k.AsConst(),
                 SpinorBlock(k, block(h) / 2, block(h) % 2));
      }
      if (hermitian) {
        CopyInto(outputs[2].k.AsConst().Adjoint(), SpinorBlock(k, 1, 0));
      }
      angular.ApplyInto<Product::kLeftAdjoint>(k.AsConst(), temp);
      angular.ApplyInto<Product::kRight>(temp.AsConst(), result_k);
    }
    return report;
  }
};

template <class A, class T>
std::size_t JKWorkspace<A, T>::CacheCoulomb(std::size_t byte_limit)
  requires std::same_as<A, std::complex<double>>
{
  ArrayRequire(bool(scalar_coulomb_) && !plan_.Fitted(),
               ArrayErrorCode::kLayout);
  context_->CheckThread();
  const auto pairs = PairCount(scalar_coulomb_->n, PairKind::kSymmetric);
  const auto bytes =
      ArrayMultiply(PairCount(pairs, PairKind::kSymmetric), sizeof(double));
  ArrayRequire(bytes <= byte_limit, ArrayErrorCode::kWorkspace);
  if (scalar_coulomb_->plan.Algorithm() == JKAlgorithm::kInCore) {
    return bytes;
  }
  // Keep the old binding valid on failure and charge both during preparation.
  auto candidate = std::allocate_shared<ScalarCoulomb>(
      ResourceAllocator<ScalarCoulomb>(scalar_budget_->GetAllocator()), *this,
      JKAlgorithm::kInCore);
  const auto external = candidate->work.ExternalPayloadBytes();
  const auto caller = ArrayMultiply(ArrayProduct(shape_), 3 * sizeof(T));
  ArrayRequire(ArraySizeAdd(ArraySizeAdd(PreparedBytes(), caller), external) <=
                   plan_.Limit(),
               ArrayErrorCode::kWorkspace);
  external_bytes_ = ArraySizeAdd(
      external_bytes_ - scalar_coulomb_->work.ExternalPayloadBytes(), external);
  scalar_coulomb_ = std::move(candidate);
  return bytes;
}

template <class A, class T>
void JKWorkspace<A, T>::PrepareScalarCoulomb(EinsumExecutionPolicy execution) {
  if (!ScalarCoulombEligible(plan_) || rhs_ != 1 ||
      order_ != JKIntegralOrder::kNative || !context_ ||
      (!plan_.Fitted() && shape_[0] / 2 < WorkerCount(plan_, context_))) {
    return;
  }
  const auto caller_bytes = ArrayMultiply(ArrayProduct(shape_), 3 * sizeof(T));
  const auto used = ArraySizeAdd(PreparedBytes(), caller_bytes);
  const auto external = ScalarCoulombExternalBytes(plan_, context_);
  if (ArraySizeAdd(used, external) >= plan_.Limit()) {
    return;
  }
  // Keep control-block and transient preparation allocations within admission.
  scalar_budget_.emplace(budget_.GetAllocator(),
                         plan_.Limit() - used - external);
  try {
    auto candidate = std::allocate_shared<ScalarCoulomb>(
        ResourceAllocator<ScalarCoulomb>(scalar_budget_->GetAllocator()), *this,
        plan_.Algorithm(), execution);
    const auto actual_external = candidate->work.ExternalPayloadBytes();
    ArrayRequire(actual_external <= external &&
                     ArraySizeAdd(ArraySizeAdd(PreparedBytes(), caller_bytes),
                                  actual_external) <= plan_.Limit(),
                 ArrayErrorCode::kWorkspace);
    scalar_coulomb_ = std::move(candidate);
    external_bytes_ = ArraySizeAdd(external_bytes_, actual_external);
  } catch (const std::bad_alloc&) {
    scalar_budget_.reset();
  } catch (const ArrayError& error) {
    scalar_budget_.reset();
    if (error.Code() != ArrayErrorCode::kWorkspace) {
      throw;
    }
  }
}

template <class A, class T>
JKReport GetJKInto(
    JKWorkspace<A, T>& workspace,
    std::type_identity_t<std::span<const DensityView<T>>> densities,
    std::type_identity_t<std::span<const JKOutput<T>>> outputs,
    bool with_j = true, bool with_k = true,
    GtoWrite write = GtoWrite::kAssign) {
  return workspace.Compute(densities, outputs, with_j, with_k, write);
}

// Direct and small-RHS s8 own their OMP workers; general InCore uses einsum.
inline EinsumExecutionPolicy JKContractionPolicy(
    JKAlgorithm algorithm, GtoSymmetry storage, std::size_t rhs,
    const ExecutionPolicy& execution) {
  (void)ThreadingFor(execution);
  ArrayRequire(rhs > 0 && algorithm <= JKAlgorithm::kDirect &&
                   storage <= GtoSymmetry::kS8,
               ArrayErrorCode::kLayout);
  if (algorithm == JKAlgorithm::kDirect ||
      (storage == GtoSymmetry::kS8 && rhs <= 4)) {
    return {1, EinsumThreading::kAuto, execution.blas};
  }
  return {execution.mode == ExecutionMode::kSerial ? 1 : execution.max_threads,
          execution.mode == ExecutionMode::kSerial ? EinsumThreading::kSerial
          : execution.mode == ExecutionMode::kOuterParallel
              ? EinsumThreading::kBatch
              : EinsumThreading::kGemm,
          execution.blas};
}

// Synchronous SDK scope: frame/workspace are borrowed only for consume.
// Direct JK owns outer workers; the in-core contraction keeps its own policy.
inline ExecutionPolicy JKLocalExecution(JKAlgorithm algorithm,
                                        EinsumExecutionPolicy execution) {
  ArrayRequire(execution.max_threads > 0 &&
                   execution.threading <= EinsumThreading::kGemm,
               ArrayErrorCode::kThread);
  ExecutionPolicy policy;
  if (algorithm == JKAlgorithm::kDirect) {
    ArrayRequire(execution.max_threads == 1 ||
                     execution.threading <= EinsumThreading::kBatch,
                 ArrayErrorCode::kThread);
    policy.blas = execution.blas;
    policy.max_threads = execution.threading == EinsumThreading::kSerial
                             ? 1
                             : execution.max_threads;
    policy.mode = policy.max_threads > 1 ? ExecutionMode::kOuterParallel
                                         : ExecutionMode::kSerial;
  }
  return policy;
}

// Repeated GetJKInto calls reuse the same preparation and caller-owned output.
template <class A = double, class T = A, class Consume>
void WithJK(const Mole& molecule, GtoRequest request, JKAlgorithm algorithm,
            GtoSymmetry storage, std::size_t rhs, Consume&& consume,
            EinsumExecutionPolicy execution = {},
            std::size_t byte_limit = kMaxAllocation) {
  const auto limit = std::min(byte_limit, molecule.MaxMemoryBytes());
  constexpr auto fixed = sizeof(Runtime) + sizeof(ExecutionContext);
  ArrayRequire(rhs > 0, ArrayErrorCode::kShape);
  ArrayRequire(fixed <= limit, ArrayErrorCode::kWorkspace);
  const auto policy = JKLocalExecution(algorithm, execution);
  auto contraction = execution;
  if (algorithm == JKAlgorithm::kDirect) {
    contraction.max_threads = 1;
  }
  Runtime runtime;
  ExecutionContext context(runtime, policy);
  {
    const JKPlan<A> plan(molecule.View(), request, algorithm, storage,
                         molecule.GetAllocator(), context, limit - fixed);
    JKWorkspace<A, T> workspace(
        plan, rhs, molecule.GetAllocator(), contraction,
        JKIntegralOrder::kNative,
        algorithm == JKAlgorithm::kDirect || plan.Fitted() ? &context
                                                           : nullptr);
    std::forward<Consume>(consume)(plan.Frame(), workspace);
  }
  context.Close();
  runtime.Shutdown();
}

// A rank-four integral contracted with a matrix, without inferred symmetry.
class JKContraction {
 public:
  constexpr explicit JKContraction(std::string_view script) {
    ArrayRequire(script.size() == 11 && script[4] == ',' && script[7] == '-' &&
                     script[8] == '>',
                 ArrayErrorCode::kLayout);
    for (std::size_t i = 0; i < 4; ++i) {
      ArrayRequire((script[i] >= 'a' && script[i] <= 'z') ||
                       (script[i] >= 'A' && script[i] <= 'Z'),
                   ArrayErrorCode::kLayout);
      for (std::size_t j = 0; j < i; ++j) {
        ArrayRequire(script[i] != script[j], ArrayErrorCode::kLayout);
      }
    }
    std::array<bool, 4> used{};
    for (std::size_t i = 0; i < 4; ++i) {
      const auto label = script[i < 2 ? 5 + i : 7 + i];
      std::size_t axis = 0;
      while (axis < 4 && script[axis] != label) {
        ++axis;
      }
      ArrayRequire(axis < 4 && !used[axis], ArrayErrorCode::kLayout);
      used[axis] = true;
      axes_[i] = axis;
    }
  }
  constexpr const std::array<std::size_t, 4>& Axes() const {
    return axes_;
  }

 private:
  std::array<std::size_t, 4> axes_{};
};

// Bounded direct contraction. The plan retains shell pairs, never a full ERI.
// Outputs always have shape [components,nao,nao], including scalar operators.
template <class A = double, class T = A>
class JKContractionWorkspace {
 public:
  JKContractionWorkspace(MoleView molecule, GtoRequest request,
                         std::span<const JKContraction> scripts,
                         Allocator allocator,
                         std::size_t byte_limit = kMaxAllocation)
      : molecule_(molecule),
        frame_(MakeAOFrame(molecule, request.representation)),
        components_(request.components),
        limit_(std::min(byte_limit, MoleMemoryBytes(molecule.max_memory))),
        budget_(allocator, Remaining(limit_)),
        plan_(request, molecule, GtoSymmetry::kS1, budget_.GetAllocator(),
              Remaining(limit_)),
        engine_(plan_, std::span(&molecule_, 1), budget_.GetAllocator()) {
    static_assert((std::is_same_v<A, double> ||
                   std::is_same_v<A, std::complex<double>>) &&
                  (std::is_same_v<T, double> ||
                   std::is_same_v<T, std::complex<double>>) &&
                  std::is_convertible_v<A, T>);
    ArrayRequire(GtoRank(request.op) == 4 && !scripts.empty() &&
                     (request.representation == AoRepresentation::kSpinor) ==
                         std::is_same_v<A, std::complex<double>>,
                 ArrayErrorCode::kLayout);
    const auto n = frame_.dimension, square = ArrayMultiply(n, n);
    const auto offsets =
        molecule.layout.ao_loc[as<std::size_t>(request.representation)];
    std::size_t extent = 0;
    for (std::size_t i = 1; i < offsets.size(); ++i) {
      extent = std::max(extent, offsets[i] - offsets[i - 1]);
    }
    const auto pair = ArrayMultiply(extent, extent);
    const auto block_count =
        ArrayMultiply(components_, ArrayMultiply(pair, pair));
    const auto density_count = ArrayMultiply(scripts.size(), square);
    const auto result_count = ArrayMultiply(components_, density_count);
    const auto caller =
        ArrayMultiply(ArraySizeAdd(density_count, result_count), sizeof(T));
    const auto external = plan_.ExternalMemory();
    external_bytes_ = ArraySizeAdd(external.packing_payload_bytes,
                                   external.batch_payload_bytes);
    const auto extra = ArraySizeAdd(
        ArrayMultiply(block_count, sizeof(A)),
        ArraySizeAdd(
            caller,
            ArrayMultiply(scripts.size(), sizeof(std::array<std::size_t, 4>))));
    ArrayRequire(
        ArraySizeAdd(
            budget_.Stats().live_bytes,
            ArraySizeAdd(extra, ArraySizeAdd(caller, external_bytes_))) <=
            Remaining(limit_),
        ArrayErrorCode::kWorkspace);
    scripts_ = GtoAllocate<std::array<std::size_t, 4>>(budget_.GetAllocator(),
                                                       scripts.size());
    for (std::size_t i = 0; i < scripts.size(); ++i) {
      scripts_.Span()[i] = scripts[i].Axes();
    }
    block_ = GtoAllocate<A>(budget_.GetAllocator(), block_count);
    values_ = GtoAllocate<T>(budget_.GetAllocator(),
                             ArraySizeAdd(density_count, result_count));
  }
  const AOFrame& Frame() const {
    return frame_;
  }
  std::size_t PreparedBytes() const {
    return ArraySizeAdd(sizeof(*this), ArraySizeAdd(budget_.Stats().live_bytes,
                                                    external_bytes_));
  }
  JKReport Compute(std::span<const DensityView<T>> densities,
                   std::span<const NDArray<T, 3>> outputs,
                   GtoWrite write = GtoWrite::kAssign) {
    const Timer<> timer;
    const auto n = frame_.dimension, square = ArrayMultiply(n, n),
               rhs = scripts_.Size();
    ArrayRequire(densities.size() == rhs && outputs.size() == rhs &&
                     write <= GtoWrite::kAccumulate,
                 ArrayErrorCode::kShape);
    for (const auto& d : densities) {
      ArrayRequire(d.frame == frame_ &&
                       std::ranges::equal(d.matrix.shape(), std::array{n, n}) &&
                       d.symmetry <= DensitySymmetry::kHermitian,
                   ArrayErrorCode::kLayout);
      for (std::size_t i = 0; i < d.matrix.Size(); ++i) {
        const auto value = d.matrix.Read(d.matrix.LinearOffset(i));
        ArrayRequire(
            std::isfinite(std::real(value)) && std::isfinite(std::imag(value)),
            ArrayErrorCode::kNumeric);
      }
    }
    for (std::size_t i = 0; i < rhs; ++i) {
      const auto& out = outputs[i];
      ArrayRequire(
          !out.IsConjugated() &&
              std::ranges::equal(out.shape(), std::array{components_, n, n}),
          ArrayErrorCode::kLayout);
      ArrayCheckOutput(out);
      CheckJKMoleculeOutput(molecule_, out);
      ArrayCheckScratch(std::span(this, 1), out);
      ArrayCheckScratch(values_.Span(), out);
      ArrayCheckScratch(block_.Span(), out);
      ArrayCheckScratch(scripts_.Span(), out);
      ArrayCheckScratch(densities, out);
      ArrayCheckScratch(outputs, out);
      for (const auto& d : densities) {
        ArrayCheckOutput(out, d.matrix);
      }
      for (std::size_t j = 0; j < i; ++j) {
        ArrayCheckOutput(out, outputs[j]);
      }
    }
    for (std::size_t h = 0; h < rhs; ++h) {
      CopyInto(
          densities[h].matrix,
          NDArray<T, 2>(values_.Span().subspan(h * square, square), {n, n}));
    }
    auto result = values_.Span().subspan(rhs * square);
    std::ranges::fill(result, T{});
    const auto add = [&](const std::array<std::size_t, 4>& index,
                         std::size_t component, A value) {
      for (std::size_t h = 0; h < rhs; ++h) {
        const auto& axes = scripts_.Span()[h];
        result[(h * components_ + component) * square + index[axes[2]] * n +
               index[axes[3]]] +=
            value *
            values_.Span()[h * square + index[axes[0]] * n + index[axes[1]]];
      }
    };
    const auto offsets =
        molecule_.layout.ao_loc[as<std::size_t>(frame_.representation)];
    const bool coulomb = plan_.Request().op == GtoOperator::kCoulomb &&
                         frame_.representation != AoRepresentation::kSpinor;
    for (std::size_t task = 0; task < plan_.Size(); ++task) {
      const auto quartet = plan_.ShellTask(task);
      std::array<std::size_t, 5> shape{components_, 0, 0, 0, 0};
      std::array<std::size_t, 4> first{}, shells{};
      for (std::size_t a = 0; a < 4; ++a) {
        shells[a] = quartet.axes[a].shell;
        first[a] = offsets[shells[a]];
        shape[a + 1] = offsets[shells[a] + 1] - first[a];
      }
      const NDArray<A, 5> block(block_.Span(), shape);
      const auto skip = components_ > 1 ? 0U : 1U;
      const std::array target{
          NDArray<A>(block.Storage(), std::span(shape).subspan(skip),
                     std::span(block.strides()).subspan(skip))};
      engine_.ComputeBatch(std::span(&molecule_, 1), task, target);
      std::size_t linear = 0;
      for (std::size_t c = 0; c < components_; ++c) {
        for (std::size_t i = 0; i < shape[1]; ++i) {
          for (std::size_t j = 0; j < shape[2]; ++j) {
            for (std::size_t k = 0; k < shape[3]; ++k) {
              for (std::size_t l = 0; l < shape[4]; ++l, ++linear) {
                const auto p = first[0] + i, q = first[1] + j, r = first[2] + k,
                           s = first[3] + l;
                const auto value = block_.Span()[linear];
                if (!coulomb) {
                  add({p, q, r, s}, c, value);
                  continue;
                }
                if ((shells[0] == shells[1] && p < q) ||
                    (shells[2] == shells[3] && r < s) ||
                    (shells[0] == shells[2] && shells[1] == shells[3] &&
                     (p < r || (p == r && q < s)))) {
                  continue;
                }
                const std::array orbit{
                    std::array{p, q, r, s}, std::array{q, p, r, s},
                    std::array{p, q, s, r}, std::array{q, p, s, r},
                    std::array{r, s, p, q}, std::array{s, r, p, q},
                    std::array{r, s, q, p}, std::array{s, r, q, p}};
                for (std::size_t a = 0; a < orbit.size(); ++a) {
                  bool unique = true;
                  for (std::size_t b = 0; b < a; ++b) {
                    unique &= orbit[a] != orbit[b];
                  }
                  if (unique) {
                    add(orbit[a], c, value);
                  }
                }
              }
            }
          }
        }
      }
    }
    for (const auto value : result) {
      ArrayRequire(
          std::isfinite(std::real(value)) && std::isfinite(std::imag(value)),
          ArrayErrorCode::kNumeric);
    }
    for (std::size_t h = 0; h < rhs; ++h) {
      const NDArray<const T, 3> source(
          result.subspan(h * components_ * square, components_ * square),
          {components_, n, n});
      CopyInto(source, outputs[h], T{1},
               write == GtoWrite::kAssign ? T{} : T{1});
    }
    return {plan_.Size(), plan_.Size(), timer.Elapsed().wall};
  }

 private:
  static std::size_t Remaining(std::size_t limit) {
    ArrayRequire(sizeof(JKContractionWorkspace) <= limit,
                 ArrayErrorCode::kWorkspace);
    return limit - sizeof(JKContractionWorkspace);
  }
  MoleView molecule_;
  AOFrame frame_;
  std::size_t components_, limit_, external_bytes_ = 0;
  BudgetAllocator<true> budget_;
  GtoPlan plan_;
  GtoEngine engine_;
  Buffer<std::array<std::size_t, 4>> scripts_;
  Buffer<A> block_;
  Buffer<T> values_;
};

template <class A, class T>
JKReport GetJKInto(
    JKContractionWorkspace<A, T>& workspace,
    std::type_identity_t<std::span<const DensityView<T>>> densities,
    std::type_identity_t<std::span<const NDArray<T, 3>>> outputs,
    GtoWrite write = GtoWrite::kAssign) {
  return workspace.Compute(densities, outputs, write);
}

template <class A = double, class T = A, class Consume>
void WithJK(const Mole& molecule, GtoRequest request,
            std::span<const JKContraction> scripts, Consume&& consume,
            std::size_t byte_limit = kMaxAllocation) {
  JKContractionWorkspace<A, T> workspace(molecule.View(), request, scripts,
                                         molecule.GetAllocator(), byte_limit);
  std::forward<Consume>(consume)(workspace.Frame(), workspace);
}

}  // namespace autoqc
#endif  // AUTOQC_SCF_JK_HPP
