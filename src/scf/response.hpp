#ifndef AUTOQC_SCF_RESPONSE_HPP
#define AUTOQC_SCF_RESPONSE_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <optional>
#include <span>
#include <utility>

#include "mol/basis.hpp"
#include "mol/mole.hpp"
#include "scf/iteration.hpp"
#include "scf/mean_field.hpp"
#include "scf/soscf.hpp"
#include "utils/allocator.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/solver.hpp"

namespace autoqc {

enum class SCFOrbitalDomain : std::uint8_t {
  kReference,
  kFrozenElectronic,
  kDiracStationarity
};

enum class SCFStationarityClass : std::uint8_t {
  kCallerDefined,
  kEnergyMinimum,
  kDiracMinimax
};

template <class Chart>
inline constexpr bool kSCFTimeReversalCoordinates = [] {
  if constexpr (requires { Chart::kTimeReversal; }) {
    return Chart::kTimeReversal;
  } else {
    return std::same_as<Chart, SCFKramersOrbitalChart>;
  }
}();

// Frozen physical base point. The response callback supplies dF[dD] for the
// same Hamiltonian, including all spin channels, without hcore or damping.
// One workspace is exclusive to one call; no borrowed SCFResult survives here.
template <LapackScalar T, class CoordinateChart = SCFOrbitalChart>
class SCFResponseWorkspace {
 public:
  using Scalar = T;
  using OrbitalChart = CoordinateChart;
  // Exclusive synchronous borrow of the existing C/F/chart point. The workspace
  // and callback must outlive the scope; neither owns a second numerical copy.
  template <class Response>
  class Linearization {
   public:
    Linearization(const Linearization&) = delete;
    Linearization& operator=(const Linearization&) = delete;
    Linearization(Linearization&& other) noexcept
        : point_(std::exchange(other.point_, nullptr)),
          response_(other.response_),
          generation_(other.generation_),
          kind_(other.kind_) {}
    Linearization& operator=(Linearization&&) = delete;
    ~Linearization() {
      if (point_) {
        point_->linearized_ = false;
      }
    }
    void operator()(NDArray<const T, 1> direction, NDArray<T, 1> output) const {
      ArrayRequire(point_ && point_->generation_ == generation_,
                   ArrayErrorCode::kLayout);
      ArrayRequire(SCFResponseKindOf(*response_) == kind_,
                   ArrayErrorCode::kLayout);
      point_->ApplyIntoImpl(direction, output, *response_);
    }

    SCFResponseKind ResponseKind() const {
      return kind_;
    }
    SCFOrbitalDomain OrbitalDomain() const {
      ArrayRequire(point_ && point_->generation_ == generation_,
                   ArrayErrorCode::kLayout);
      return point_->OrbitalDomain();
    }

   private:
    friend class SCFResponseWorkspace;
    Linearization(SCFResponseWorkspace& point, Response& response)
        : point_(&point),
          response_(&response),
          generation_(point.generation_),
          kind_(SCFResponseKindOf(response)) {
      ArrayRequire(point.ready_ && !point.busy_ && !point.linearized_,
                   ArrayErrorCode::kLayout);
      const BusyScope scope(point.busy_);
      point.CheckResponse(response);
      point.linearized_ = true;
    }
    SCFResponseWorkspace* point_;
    Response* response_;
    std::uint64_t generation_;
    SCFResponseKind kind_;
  };
  template <class Response>
  auto Linearize(Response& response) & {
    return Linearization<Response>(*this, response);
  }
  template <class Orbitals>
  SCFResponseWorkspace(const SCFResult<T>& reference, const Orbitals& orbitals,
                       Allocator allocator, std::size_t limit = kMaxAllocation)
      : SCFResponseWorkspace(reference, orbitals, SCFOrbitalDomain::kReference,
                             allocator, limit) {}
  template <class Orbitals>
  SCFResponseWorkspace(const SCFResult<T>& reference, const Orbitals& orbitals,
                       SCFOrbitalDomain domain, Allocator allocator,
                       std::size_t limit = kMaxAllocation)
      : SCFResponseWorkspace(
            reference.Frame(), reference.Identity(), reference.Report().rank,
            reference.Channels(),
            [&](std::size_t h, std::size_t i) {
              return i < reference.Report().rank ? reference.Occupations(h)[i]
                                                 : 0.;
            },
            orbitals, domain, allocator,
            std::min(limit, reference.Molecule().MaxMemoryBytes())) {
    Rebase(reference);
  }
  // Metadata-only preparation. Numerical operations require a successful
  // Rebase.
  template <class Occupation, class Orbitals>
  SCFResponseWorkspace(const AOFrame& frame, const BasisDigest& identity,
                       std::size_t rank, std::size_t channels,
                       Occupation&& occupation, const Orbitals& orbitals,
                       Allocator allocator, std::size_t limit = kMaxAllocation)
      : SCFResponseWorkspace(frame, identity, rank, channels,
                             std::forward<Occupation>(occupation), orbitals,
                             SCFOrbitalDomain::kReference, allocator, limit) {}
  template <class Occupation, class Orbitals>
  SCFResponseWorkspace(const AOFrame& frame, const BasisDigest& identity,
                       std::size_t rank, std::size_t channels,
                       Occupation&& occupation, const Orbitals& orbitals,
                       SCFOrbitalDomain domain, Allocator allocator,
                       std::size_t limit = kMaxAllocation)
      : frame_(frame),
        identity_(identity),
        rank_(rank),
        n_(frame.dimension),
        channels_(channels),
        groups_(ArraySizeAdd(orbitals.OrbitalGroup(channels ? channels - 1 : 0),
                             1)),
        domain_(domain) {
    static_assert(std::same_as<CoordinateChart, SCFOrbitalChartFor<Orbitals>>,
                  "Response chart must match the orbital policy");
    ArrayRequire(n_ > 0 && rank <= n_ && channels_ > 0 && channels_ <= 2 &&
                     (groups_ == 1 || groups_ == channels_),
                 ArrayErrorCode::kShape);
    ArrayRequire(domain_ <= SCFOrbitalDomain::kDiracStationarity &&
                     (domain_ == SCFOrbitalDomain::kReference ||
                      (std::same_as<T, std::complex<double>> &&
                       channels_ == 1 && frame_.layout == AOFrameLayout::kRkb &&
                       frame_.representation == AoRepresentation::kSpinor &&
                       rank_ == n_ && rank_ % 4 == 0)),
                 ArrayErrorCode::kLayout);
    const auto square = ArrayMultiply(n_, n_),
               count = ArrayMultiply(channels_, square);
    for (std::size_t h = 0; h < channels_; ++h) {
      ArrayRequire(orbitals.OrbitalGroup(h) == (groups_ == 1 ? 0 : h),
                   ArrayErrorCode::kLayout);
    }

    // Occupation preparation scratch dies before allocating numerical backing.
    {
      const auto temp_bytes = ArraySizeAdd(
          n_, ArrayMultiply(ArrayMultiply(channels_, n_), sizeof(double)));
      ArrayRequire(ArraySizeAdd(sizeof(*this), temp_bytes) <= limit,
                   ArrayErrorCode::kWorkspace);
      auto active = AllocateSolverBuffer<std::uint8_t>(allocator, n_);
      auto occupations =
          AllocateSolverBuffer<double>(allocator, channels_ * n_);
      std::ranges::fill(occupations.Span(), 0.);
      std::size_t electronic = 0;
      for (std::size_t i = 0; i < n_; ++i) {
        const bool enabled = orbitals.SOSCFActive(rank, i);
        electronic += enabled;
        active.Span()[i] = domain_ == SCFOrbitalDomain::kDiracStationarity
                               ? i < rank_
                               : enabled;
      }
      if (frame_.layout == AOFrameLayout::kRkb) {
        if (domain_ == SCFOrbitalDomain::kReference &&
            electronic == rank_ / 2) {
          domain_ = SCFOrbitalDomain::kFrozenElectronic;
        }
        ArrayRequire(
            domain_ == SCFOrbitalDomain::kReference || electronic == rank_ / 2,
            ArrayErrorCode::kLayout);
      }
      for (std::size_t h = 0; h < channels_; ++h) {
        for (std::size_t i = 0; i < n_; ++i) {
          const double value = occupation(h, i);
          ArrayRequire(std::isfinite(value) && value >= 0 &&
                           (i < rank || value == 0) &&
                           (domain_ == SCFOrbitalDomain::kReference ||
                            orbitals.SOSCFActive(rank, i) || value == 0),
                       ArrayErrorCode::kNumeric);
          occupations.Span()[h * n_ + i] = value;
        }
      }
      for (std::size_t g = 0; g < groups_; ++g) {
        const auto rows = GroupChannels();
        const NDArray<const double, 2> filling(
            occupations.Span().subspan(g * n_, rows * n_), {rows, n_});
        const auto select = [&](std::size_t p, std::size_t q) {
          if constexpr (requires { orbitals.SOSCFPair(g, p, q); }) {
            return orbitals.SOSCFPair(g, p, q);
          } else {
            return true;
          }
        };
        const auto remaining = limit - sizeof(*this) - temp_bytes - metadata_;
        if constexpr (std::same_as<CoordinateChart, SCFKramersOrbitalChart>) {
          static_assert(std::same_as<T, std::complex<double>>);
          ArrayRequire(channels_ == 1 && rank_ % 2 == 0 &&
                           frame_.representation == AoRepresentation::kSpinor,
                       ArrayErrorCode::kLayout);
          charts_[g].emplace(
              filling, orbitals.KramersOrder(), allocator, active.Span(),
              ArraySizeAdd(remaining, sizeof(CoordinateChart)), select);
        } else if constexpr (requires { orbitals.SymmetryLabels(g); }) {
          charts_[g].emplace(
              filling, orbitals.SymmetryLabels(g), allocator, active.Span(),
              ArraySizeAdd(remaining, sizeof(CoordinateChart)), select);
        } else {
          charts_[g].emplace(filling, allocator, active.Span(), remaining,
                             select);
        }
        metadata_ = ArraySizeAdd(metadata_, charts_[g]->MetadataBytes());
        offsets_[g + 1] = ArraySizeAdd(offsets_[g], charts_[g]->Coordinates());
      }
      if (domain_ == SCFOrbitalDomain::kDiracStationarity) {
        for (std::size_t i = 0; i < n_; ++i) {
          active.Span()[i] = orbitals.SOSCFActive(rank, i);
        }
      }
      active_ = std::move(active);
    }
    metadata_ = ArraySizeAdd(metadata_, n_);
    for (std::size_t i = 0; i < 4; ++i) {
      plan_.Add(std::array{count});
    }
    plan_.Add(std::array{square});
    std::size_t chart_scratch = 0;
    for (std::size_t g = 0; g < groups_; ++g) {
      chart_scratch =
          std::max(chart_scratch, charts_[g]->HessianWorkspaceElements());
    }
    plan_.Add(std::array{chart_scratch});
    plan_.Add(std::array{Coordinates()});
    plan_.Add(std::array{Coordinates()});
    ArrayRequire(Bytes() <= limit, ArrayErrorCode::kWorkspace);
    auto memory = plan_.Allocate(allocator);
    if (!memory) {
      throw std::bad_alloc();
    }
    storage_ = std::move(memory.Value());
    std::ranges::fill(Part(7), T{});
  }
  // Rank, occupations and allowed pairs are fixed by preparation. Rebase only
  // changes the physical point; failed validation leaves the old point usable.
  template <class Reference>
  void Rebase(const Reference& reference) {
    ArrayRequire(!linearized_ && !busy_, ArrayErrorCode::kLayout);
    Rebase(
        reference.Frame(), reference.Identity(), reference.Report().rank,
        [&](std::size_t h) { return reference.Coefficients(h); },
        [&](std::size_t h) { return reference.Density(h); },
        [&](std::size_t h) { return reference.Fock(h); },
        [&](std::size_t h, std::size_t i) {
          return i < rank_ ? reference.Occupations(h)[i] : 0.;
        });
  }
  template <class Coefficients, class Density, class Fock, class Occupation>
  void Rebase(const AOFrame& frame, const BasisDigest& identity,
              std::size_t rank, Coefficients&& coefficients, Density&& density,
              Fock&& fock, Occupation&& occupation) {
    ArrayRequire(!linearized_ && !busy_, ArrayErrorCode::kLayout);
    ArrayRequire(generation_ != std::numeric_limits<std::uint64_t>::max(),
                 ArrayErrorCode::kOverflow);
    const BusyScope scope(busy_);
    ArrayRequire(frame == frame_ && identity == identity_ && rank == rank_,
                 ArrayErrorCode::kLayout);
    // Read callbacks must be stable, non-mutating borrowed views throughout
    // this call.
    for (std::size_t h = 0; h < channels_; ++h) {
      const auto c = coefficients(h), d = density(h), f = fock(h);
      for (auto x : {c, d, f}) {
        ArrayRequire(!x.IsDistributed() &&
                         std::ranges::equal(x.shape(), std::array{n_, n_}),
                     ArrayErrorCode::kShape);
        ValidateStorage(x);
      }
      SCFCheckHermitian(f);
      const auto group = groups_ == 1 ? 0 : h, row = groups_ == 1 ? h : 0;
      if constexpr (requires { charts_[group]->ValidateBase(c); }) {
        charts_[group]->ValidateBase(c);
      }
      for (std::size_t j = 0; j < n_; ++j) {
        ArrayRequire(occupation(h, j) == charts_[group]->Occupation(row, j),
                     ArrayErrorCode::kLayout);
        for (std::size_t i = 0; i < n_; ++i) {
          const auto value = c.At({i, j});
          ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
          if (groups_ == 1 && h) {
            ArrayRequire(std::abs(value - coefficients(0).At({i, j})) <= 1e-12,
                         ArrayErrorCode::kLayout);
          }
          Matrix(4, 0).At({i, j}) = value * occupation(h, j);
        }
      }
      MatmulInto(Matrix(4, 0).AsConst(), c.Adjoint(), Matrix(2, h));
      for (std::size_t i = 0; i < n_; ++i) {
        for (std::size_t j = 0; j < n_; ++j) {
          const auto expected = Matrix(2, h).At({i, j}), value = d.At({i, j});
          ArrayRequire(SolverFinite(expected) && SolverFinite(value) &&
                           std::abs(expected - value) <=
                               1e-10 * std::max({1., std::abs(expected),
                                                 std::abs(value)}),
                       ArrayErrorCode::kNumeric);
        }
      }
      MatmulInto(c.Adjoint(), f, Matrix(4, 0));
      MatmulInto(Matrix(4, 0).AsConst(), c, Matrix(3, h));
      SCFCheckHermitian(Matrix(3, h).AsConst());
    }
    for (std::size_t h = 0; h < channels_; ++h) {
      CopyInto(coefficients(h), Matrix(0, h));
      CopyInto(Matrix(3, h), Matrix(1, h));
    }
    if (frame_.layout == AOFrameLayout::kRkb) {
      BasisHash hash;
      hash.Text("autoqc-rkb-response-electronic-frame-v1");
      for (auto byte : identity_) {
        hash.Byte(byte);
      }
      hash.Word(rank_);
      for (std::size_t j = 0; j < rank_; ++j) {
        if (!active_.Span()[j]) {
          continue;
        }
        hash.Word(j);
        for (std::size_t i = 0; i < n_; ++i) {
          const auto value = Matrix(0, 0).At({i, j});
          hash.Word(std::bit_cast<std::uint64_t>(double(std::real(value))));
          hash.Word(std::bit_cast<std::uint64_t>(double(std::imag(value))));
        }
      }
      electronic_frame_ = hash.Finish();
    }
    ready_ = true;
    ++generation_;
  }
  // Includes full hidden chart maps when available,not only representative
  // pairs.
  template <class... Arrays>
  void ValidateStorage(const Arrays&... arrays) const {
    ArrayCheckScratch(storage_.Span(), arrays...);
    ArrayCheckScratch(active_.Span(), arrays...);
    ArrayCheckScratch(std::span(this, 1), arrays...);
    for (std::size_t g = 0; g < groups_; ++g) {
      if constexpr (requires { charts_[g]->Storage(); }) {
        for (auto region : charts_[g]->Storage()) {
          ArrayCheckScratch(region, arrays...);
        }
      } else {
        ArrayCheckScratch(charts_[g]->Pairs(), arrays...);
      }
    }
  }
  // Check caller-owned vectors before a numerical backend touches its buffers.
  template <class U>
  void ValidateVectorOutput(NDArray<U, 1> output) const {
    CheckOutput(output);
  }
  void ValidateRotation(NDArray<const T, 1> step,
                        NDArray<T, 3> coefficients) const {
    ArrayRequire(ready_ && !busy_, ArrayErrorCode::kLayout);
    ArrayRequire(step.Size() == Coordinates() && !step.IsDistributed() &&
                     !coefficients.IsDistributed() &&
                     std::ranges::equal(coefficients.shape(),
                                        std::array{channels_, n_, n_}),
                 ArrayErrorCode::kShape);
    ArrayRequire(
        !coefficients.IsConjugated() && coefficients.IsNonOverlapping(),
        ArrayErrorCode::kLayout);
    ValidateStorage(step, coefficients);
    ArrayCheckOutput(coefficients, step);
    for (std::size_t i = 0; i < Coordinates(); ++i) {
      ArrayRequire(
          SolverFinite(step.At({i})) && std::isfinite(std::abs(step.At({i}))),
          ArrayErrorCode::kNumeric);
    }
  }
  void RotateInto(NDArray<const T, 1> step, NDArray<T, 3> coefficients) {
    ValidateRotation(step, coefficients);
    for (std::size_t h = 0; h < channels_; ++h) {
      const auto g = groups_ == 1 ? 0 : h;
      const auto slab =
          coefficients.SliceAxis(0, NDArraySlice::Range(h, h + 1));
      charts_[g]->RotateInto(
          Matrix(0, h).AsConst(),
          step.SliceAxis(0, NDArraySlice::Range(offsets_[g], offsets_[g + 1])),
          NDArray<T, 2>(coefficients.Storage(), {n_, n_},
                        {coefficients.strides()[1], coefficients.strides()[2]},
                        slab.Origin()));
    }
  }

  ~SCFResponseWorkspace() = default;
  SCFResponseWorkspace(const SCFResponseWorkspace&) = delete;
  SCFResponseWorkspace& operator=(const SCFResponseWorkspace&) = delete;
  std::size_t Rank() const {
    return rank_;
  }
  bool Active(std::size_t column) const {
    ArrayRequire(column < n_, ArrayErrorCode::kBounds);
    return domain_ == SCFOrbitalDomain::kDiracStationarity
               ? column < rank_
               : active_.Span()[column] != 0;
  }
  SCFOrbitalDomain OrbitalDomain() const {
    return domain_;
  }
  const BasisDigest& ElectronicFrameIdentity() const {
    return electronic_frame_;
  }
  SCFStationarityClass StationarityClass() const {
    if (domain_ == SCFOrbitalDomain::kDiracStationarity) {
      return SCFStationarityClass::kDiracMinimax;
    }
    return frame_.layout != AOFrameLayout::kRkb ||
                   domain_ == SCFOrbitalDomain::kFrozenElectronic
               ? SCFStationarityClass::kEnergyMinimum
               : SCFStationarityClass::kCallerDefined;
  }
  bool AllowsMinimumSearch() const {
    return domain_ != SCFOrbitalDomain::kDiracStationarity &&
           (frame_.layout != AOFrameLayout::kRkb ||
            domain_ == SCFOrbitalDomain::kFrozenElectronic);
  }
  // Real-coordinate norm fraction involving an electronic/sea pair. Multiplet
  // and Kramers members have the same branch membership by preparation.
  double DiracSeaWeight(NDArray<const T, 1> direction) const {
    ArrayRequire(domain_ == SCFOrbitalDomain::kDiracStationarity &&
                     !direction.IsDistributed() &&
                     direction.Size() == Coordinates(),
                 ArrayErrorCode::kLayout);
    double total = 0, sea = 0;
    for (std::size_t g = 0; g < groups_; ++g) {
      std::size_t k = offsets_[g];
      for (const auto& pair : charts_[g]->Pairs()) {
        const auto value = std::norm(direction.At({k++}));
        ArrayRequire(std::isfinite(value), ArrayErrorCode::kNumeric);
        total += value;
        if (active_.Span()[pair[0]] != active_.Span()[pair[1]]) {
          sea += value;
        }
      }
    }
    ArrayRequire(std::isfinite(total) && std::isfinite(sea),
                 ArrayErrorCode::kNumeric);
    return total > 0 ? sea / total : 0.;
  }
  std::size_t Coordinates() const {
    return offsets_[groups_];
  }
  std::size_t OrbitalGroups() const {
    return groups_;
  }
  std::size_t CoordinateOffset(std::size_t group) const {
    ArrayRequire(group <= groups_, ArrayErrorCode::kBounds);
    return offsets_[group];
  }
  const CoordinateChart& Chart(std::size_t group) const& {
    ArrayRequire(group < groups_, ArrayErrorCode::kBounds);
    return *charts_[group];
  }
  const CoordinateChart& Chart(std::size_t) const&& = delete;
  const AOFrame& Frame() const {
    return frame_;
  }
  const BasisDigest& Identity() const {
    return identity_;
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(sizeof(*this), ArraySizeAdd(metadata_, plan_.Bytes()));
  }

  // Diagonal of the independent-particle orbital curvature in this chart.
  // Omits dF[dD]; signed values are a preconditioner, not a stability test.
  void OrbitalDiagonalInto(NDArray<double, 1> output) {
    CheckOutput(output);
    for (std::size_t g = 0; g < groups_; ++g) {
      std::size_t k = offsets_[g];
      for (const auto& pair : charts_[g]->Pairs()) {
        double value = 0;
        for (std::size_t h = 0; h < GroupChannels(); ++h) {
          const auto weight = charts_[g]->Occupation(h, pair[0]) -
                              charts_[g]->Occupation(h, pair[1]);
          if (weight != 0) {
            const auto f = Matrix(1, g + h);
            value += 2 * weight *
                     (std::real(f.At({pair[1], pair[1]})) -
                      std::real(f.At({pair[0], pair[0]})));
          }
        }
        if constexpr (std::same_as<CoordinateChart, SCFKramersOrbitalChart>) {
          const auto other = charts_[g]->RotationPair(k - offsets_[g], 1);
          const auto f = Matrix(1, g);
          value += 2 *
                   (charts_[g]->Occupation(0, other[0]) -
                    charts_[g]->Occupation(0, other[1])) *
                   (std::real(f.At({other[1], other[1]})) -
                    std::real(f.At({other[0], other[0]})));
        }
        if constexpr (requires {
                        charts_[g]->OrbitalCurvature(Group(1, g).AsConst(),
                                                     k - offsets_[g]);
                      }) {
          value = charts_[g]->OrbitalCurvature(Group(1, g).AsConst(),
                                               k - offsets_[g]);
        }
        ArrayRequire(std::isfinite(value), ArrayErrorCode::kNumeric);
        Part(6)[k++] = T(value);
      }
    }
    for (std::size_t k = 0; k < Coordinates(); ++k) {
      output.At({k}) = std::real(Part(6)[k]);
    }
  }
  void GradientInto(NDArray<T, 1> output) {
    CheckOutput(output);
    for (std::size_t g = 0; g < groups_; ++g) {
      const auto size = charts_[g]->Coordinates();
      charts_[g]->GradientInto(
          Group(1, g).AsConst(),
          NDArray<const T, 1>(Part(7).subspan(offsets_[g], size), {size}),
          NDArray<T, 1>(Part(6).subspan(offsets_[g], size), {size}), Part(5));
    }
    CopyInto(NDArray<const T, 1>(Part(6), {Coordinates()}), output);
  }
  // Exact keyframe gradient in the original product-rotation coordinates.
  // The supplied Fock must be physical F[C(x)] for this Hamiltonian; neither
  // the reference coefficients nor its Hessian base are changed.
  void GradientAtInto(const AOFrame& frame, NDArray<const T, 1> coordinates,
                      NDArray<const T, 3> physical_fock, NDArray<T, 1> output) {
    CheckOutput(output);
    ArrayRequire(frame == frame_, ArrayErrorCode::kLayout);
    ArrayRequire(!coordinates.IsDistributed() &&
                     coordinates.Size() == Coordinates() &&
                     !physical_fock.IsDistributed() &&
                     std::ranges::equal(physical_fock.shape(),
                                        std::array{channels_, n_, n_}),
                 ArrayErrorCode::kShape);
    ArrayCheckOutput(output, coordinates, physical_fock);
    ValidateStorage(coordinates, physical_fock);
    const auto fock = [&](std::size_t h) {
      const auto slab =
          physical_fock.SliceAxis(0, NDArraySlice::Range(h, h + 1));
      return NDArray<const T, 2>(slab.Storage(), {n_, n_},
                                 {slab.strides()[1], slab.strides()[2]},
                                 slab.Origin(), slab.IsConjugated());
    };
    for (std::size_t h = 0; h < channels_; ++h) {
      SCFCheckHermitian(fock(h));
      const auto group = groups_ == 1 ? 0 : h;
      const auto x = coordinates.SliceAxis(
          0, NDArraySlice::Range(offsets_[group], offsets_[group + 1]));
      const auto c = Matrix(2, h);
      charts_[group]->RotateInto(Matrix(0, h).AsConst(), x, c);
      CopyInto(fock(h), Matrix(3, h));
      MatmulInto(c.Adjoint(), Matrix(3, h), Matrix(4, 0));
      MatmulInto(Matrix(4, 0), c, Matrix(3, h));
    }
    for (std::size_t g = 0; g < groups_; ++g) {
      const auto size = charts_[g]->Coordinates();
      charts_[g]->GradientInto(
          Group(3, g).AsConst(),
          coordinates.SliceAxis(
              0, NDArraySlice::Range(offsets_[g], offsets_[g + 1])),
          NDArray<T, 1>(Part(6).subspan(offsets_[g], size), {size}), Part(5));
    }
    CopyInto(NDArray<const T, 1>(Part(6), {Coordinates()}), output);
  }

  // callback(frame, all_densities, all_responses) must overwrite all responses.
  // No readonly callback or plan is promised: prepared JK scratch is mutable.
  template <class Response>
  void ApplyInto(NDArray<const T, 1> direction, NDArray<T, 1> output,
                 Response&& response) {
    ArrayRequire(!linearized_, ArrayErrorCode::kLayout);
    ApplyIntoImpl(direction, output, response);
  }

 private:
  class BusyScope {
   public:
    explicit BusyScope(bool& busy) : busy_(busy) {
      ArrayRequire(!busy_, ArrayErrorCode::kLayout);
      busy_ = true;
    }
    ~BusyScope() {
      busy_ = false;
    }
    BusyScope(const BusyScope&) = delete;
    BusyScope& operator=(const BusyScope&) = delete;

   private:
    bool& busy_;
  };
  template <class Response>
  void CheckResponse(Response& response) const {
    if constexpr (requires {
                    { response.Identity() } -> std::convertible_to<BasisDigest>;
                  }) {
      ArrayRequire(response.Identity() == identity_, ArrayErrorCode::kLayout);
    }
  }
  template <class Response>
  void ApplyIntoImpl(NDArray<const T, 1> direction, NDArray<T, 1> output,
                     Response& response) {
    CheckOutput(output);
    const BusyScope scope(busy_);
    CheckResponse(response);
    ArrayRequire(
        !direction.IsDistributed() && direction.Size() == Coordinates(),
        ArrayErrorCode::kShape);
    ArrayCheckOutput(output, direction);
    ValidateStorage(direction);
    for (std::size_t i = 0; i < Coordinates(); ++i) {
      ArrayRequire(SolverFinite(direction.At({i})), ArrayErrorCode::kNumeric);
    }
    if (Coordinates() == 0) {
      return;
    }
    for (std::size_t g = 0; g < groups_; ++g) {
      const auto v = direction.SliceAxis(
          0, NDArraySlice::Range(offsets_[g], offsets_[g + 1]));
      charts_[g]->DensityResponseAtOriginInto(v, Group(3, g));
    }
    for (std::size_t h = 0; h < channels_; ++h) {
      MatmulInto(Matrix(0, h).AsConst(), Matrix(3, h).AsConst(), Matrix(4, 0));
      MatmulInto(Matrix(4, 0).AsConst(), Matrix(0, h).AsConst().Adjoint(),
                 Matrix(2, h));
    }
    std::ranges::fill(Part(3), T(std::numeric_limits<double>::quiet_NaN()));
    response(frame_, NDArray<const T, 3>(Part(2), {channels_, n_, n_}),
             NDArray<T, 3>(Part(3), {channels_, n_, n_}));
    CheckResponse(response);
    // The callback borrow ended; overwrite dD_AO with the MO Fock response.
    for (std::size_t h = 0; h < channels_; ++h) {
      SCFCheckHermitian(Matrix(3, h).AsConst());
      MatmulInto(Matrix(0, h).AsConst().Adjoint(), Matrix(3, h).AsConst(),
                 Matrix(4, 0));
      MatmulInto(Matrix(4, 0).AsConst(), Matrix(0, h).AsConst(), Matrix(2, h));
    }
    for (std::size_t g = 0; g < groups_; ++g) {
      const auto size = charts_[g]->Coordinates();
      const auto v = direction.SliceAxis(
          0, NDArraySlice::Range(offsets_[g], offsets_[g + 1]));
      charts_[g]->HessianAtOriginInto(
          Group(1, g).AsConst(), Group(2, g).AsConst(), v,
          NDArray<T, 1>(Part(6).subspan(offsets_[g], size), {size}), Part(5));
    }
    CopyInto(NDArray<const T, 1>(Part(6), {Coordinates()}), output);
  }

  std::size_t GroupChannels() const {
    return groups_ == 1 ? channels_ : 1;
  }
  std::span<T> Part(std::size_t part) {
    return plan_.Bind(storage_.Span(), part);
  }
  NDArray<T, 2> Matrix(std::size_t part, std::size_t h) {
    return {Part(part).subspan(h * n_ * n_, n_ * n_), {n_, n_}};
  }
  NDArray<T, 3> Group(std::size_t part, std::size_t g) {
    return {Part(part).subspan(g * n_ * n_, GroupChannels() * n_ * n_),
            {GroupChannels(), n_, n_}};
  }
  template <LapackScalar U>
  void CheckOutput(NDArray<U, 1> output) const {
    ArrayRequire(ready_ && !busy_, ArrayErrorCode::kLayout);
    ArrayRequire(!output.IsDistributed() && output.Size() == Coordinates(),
                 ArrayErrorCode::kShape);
    ArrayRequire(!output.IsConjugated() && output.IsNonOverlapping(),
                 ArrayErrorCode::kLayout);
    ValidateStorage(output);
  }
  AOFrame frame_;
  BasisDigest identity_, electronic_frame_{};
  std::size_t rank_, n_, channels_, groups_, metadata_ = 0;
  std::array<std::size_t, 3> offsets_{};
  std::array<std::optional<CoordinateChart>, 2> charts_;
  TensorMemoryPlan<T, 8> plan_;
  Buffer<T> storage_;
  Buffer<std::uint8_t> active_;
  std::uint64_t generation_ = 0;
  bool ready_ = false, linearized_ = false, busy_ = false;
  SCFOrbitalDomain domain_ = SCFOrbitalDomain::kReference;
};

}  // namespace autoqc
#endif  // AUTOQC_SCF_RESPONSE_HPP
