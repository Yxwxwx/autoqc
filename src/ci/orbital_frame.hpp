#ifndef AUTOQC_CI_ORBITAL_FRAME_HPP
#define AUTOQC_CI_ORBITAL_FRAME_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>

#include "scf/dirac.hpp"
#include "scf/iteration.hpp"
#include "scf/symmetry_state.hpp"
#include "utils/allocator.hpp"
#include "utils/ndarray.hpp"
#include "utils/solver.hpp"

namespace autoqc {

// Owns a trial common-orbital frame. Its columns retain the symmetry, gauge
// and, for 4C, the electronic projector of the reference.
template <LapackScalar T>
class CITrialOrbitals {
 public:
  CITrialOrbitals(const SCFResult<T>& reference, NDArray<const T, 2> rotation,
                  std::size_t memory_limit, double light_speed = 0.)
      : reference_(reference), light_speed_(light_speed) {
    const auto n = reference.Frame().dimension;
    const auto rank = reference.Report().rank;
    constexpr double kTolerance = 1e-10;
    ArrayRequire(rank <= n && std::ranges::equal(rotation.shape(),
                                                 std::array{rank, rank}),
                 ArrayErrorCode::kShape);
    const auto group = reference.PointGroupState();
    const auto& molecule = reference.Molecule();
    const auto allocator = molecule.GetAllocator();
    const auto square = ArrayMultiply(rank, rank);
    const auto size = ArrayMultiply(n, rank);
    const auto dirac = reference.Frame().layout == AOFrameLayout::kRkb;
    const auto count = dirac ? rank / 2 : 0;
    const auto reference_bytes = reference.Bytes();
    auto limit = std::min(memory_limit, molecule.MaxMemoryBytes());
    ArrayRequire(reference_bytes <= limit, ArrayErrorCode::kWorkspace);
    limit = std::min(limit - reference_bytes,
                     molecule.ResourceOwner()->AvailableBytes());
    const auto c =
        reference.Coefficients().SliceAxis(1, NDArraySlice::Range(0, rank));
    const auto packing = [](auto matrix) {
      return DescribeMatrix(matrix).leading ? 0UZ : matrix.Size();
    };
    const auto scratch =
        ArraySizeAdd(packing(rotation),
                     std::max(ArraySizeAdd(square, packing(rotation.Adjoint())),
                              packing(c)));
    const auto bytes =
        ArraySizeAdd(ArrayMultiply(ArraySizeAdd(size, scratch), sizeof(T)),
                     ArrayMultiply(count, sizeof(std::size_t)));
    ArrayRequire(bytes <= limit, ArrayErrorCode::kWorkspace);
    auto electronic = AllocateSolverBuffer<std::size_t>(allocator, count);
    if (dirac) {
      RkbSCFOrbitals::ElectronicColumnsInto(reference.Energies(), light_speed,
                                            electronic.Span());
    }
    const auto is_electronic = [&](std::size_t i) {
      return !dirac || std::ranges::binary_search(electronic.Span(), i);
    };
    const auto check = [&](T a, T b) {
      ArrayRequire(std::abs(a - b) <= kTolerance, ArrayErrorCode::kLayout);
    };
    for (auto i = 0UZ; i < rank; ++i) {
      for (auto j = 0UZ; j < rank; ++j) {
        const auto value = rotation.At({i, j});
        if (!is_electronic(i) || !is_electronic(j)) {
          check(value, T(i == j));
        }
        if (group.IsDoubleGroup()) {
          const auto p = group.Label(i), q = group.Label(j);
          if (p.irrep != q.irrep || p.row != q.row) {
            check(value, T{});
          } else {
            check(value, rotation.At({i - p.row, j - q.row}));
          }
          if (group.RequiresTimeReversal()) {
            const auto [ip, si] = group.KramersPartner(i);
            const auto [jp, sj] = group.KramersPartner(j);
            check(rotation.At({ip, jp}), T(si * sj) * ArrayConjugate(value));
          }
        } else if (!group.Empty()) {
          for (auto spin = 0UZ; spin < reference.Channels(); ++spin) {
            const auto labels = group.Irreps(spin);
            if (labels[i] != labels[j]) {
              check(value, T{});
            }
          }
        }
      }
    }
    auto work = AllocateSolverBuffer<T>(allocator, scratch);
    const NDArray<T, 2> gram(work.Span().first(square), {rank, rank});
    MatmulInto(rotation.Adjoint(), rotation, gram, work.Span().subspan(square));
    for (auto i = 0UZ; i < rank; ++i) {
      for (auto j = 0UZ; j < rank; ++j) {
        check(gram.At({i, j}), T(i == j));
      }
    }
    coefficients_ = AllocateSolverBuffer<T>(allocator, size);
    MatmulInto(c, rotation, NDArray<T, 2>(coefficients_.Span(), {n, rank}),
               work.Span());
  }

  NDArray<const T, 2> Coefficients(const SCFResult<T>& reference) const& {
    ArrayRequire(reference.Coefficients().Storage().data() ==
                     reference_.Coefficients().Storage().data(),
                 ArrayErrorCode::kLayout);
    return {coefficients_.Span(),
            {reference.Frame().dimension, reference.Report().rank}};
  }
  NDArray<const T, 2> Coefficients(const SCFResult<T>&) const&& = delete;
  double LightSpeed() const {
    return light_speed_;
  }
  std::size_t Bytes() const {
    return coefficients_.Bytes();
  }

 private:
  SCFResult<T> reference_;
  double light_speed_;
  Buffer<T> coefficients_;
};

}  // namespace autoqc
#endif  // AUTOQC_CI_ORBITAL_FRAME_HPP
