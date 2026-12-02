#ifndef AUTOQC_UTILS_EIGENSOLVER_STORAGE_HPP
#define AUTOQC_UTILS_EIGENSOLVER_STORAGE_HPP

#include <algorithm>
#include <cstddef>
#include <span>

#include "utils/allocator.hpp"
#include "utils/eigensolver.hpp"
#include "utils/ndarray.hpp"
#include "utils/orthogonalization.hpp"
#include "utils/solver.hpp"

namespace autoqc {

// V and H*V occupy separate rows in the caller's exact vector store. The
// ordinary Davidson iteration retains its Ritz, verification and restart rules.
template <class Space, class Action, class Bank>
class StoredDavidsonAction {
 public:
  using T = typename Space::Scalar;
  using Vector = typename Space::Vector;
  using Block = typename Space::Block;
  StoredDavidsonAction(const Space& space, Action& action, Bank& rows,
                       std::size_t capacity, std::span<T> scratch)
      : space_(space),
        action_(action),
        rows_(rows),
        capacity_(capacity),
        left_(scratch.first(scratch.size() / 2)),
        right_(scratch.subspan(left_.size(), left_.size())) {
    ArrayRequire(!space.StorageElements(1) || !left_.empty(),
                 ArrayErrorCode::kWorkspace);
  }
  void operator()(typename Space::ConstVector in, Vector out) {
    action_(in, out);
  }
  static constexpr bool UsesBoundedTrials() {
    return true;
  }
  static constexpr bool UsesBoundedImages() {
    return true;
  }
  static std::size_t TrialBankVectors(const EigenSolverOptions& options,
                                      std::size_t initial) {
    return std::min(options.max_subspace, std::max({initial, options.block_size,
                                                    options.restart_keep}));
  }
  static std::size_t ImageBankVectors(const EigenSolverOptions& options,
                                      std::size_t initial) {
    return TrialBankVectors(options, initial);
  }
  Block TrialStaging(Block bank, std::size_t columns) const {
    return space_.Slice(bank, 0, columns);
  }
  Block ImageStaging(Block bank, std::size_t columns) const {
    return TrialStaging(bank, columns);
  }
  bool StoreTrials(std::size_t first, Block, Block source, bool) {
    Store(first, source);
    return true;
  }
  bool StoreImages(std::size_t first, Block, Block source, bool) {
    CaptureImages(first, source);
    return true;
  }
  void CaptureImages(std::size_t first, Block source) {
    Store(capacity_ + first, source);
    images_ = first + source.shape()[1];
  }
  void DiscardImages() {
    images_ = 0;
  }
  void ImagesDense(Block output) {
    SolverLocalPhase(space_, [&] {
      for (std::size_t i = 0; i < output.shape()[1]; ++i) {
        const auto v = space_.Column(output, i);
        rows_.Read(capacity_ + i, 0, std::span<T>(v.data(), v.Size()));
      }
    });
  }

  void CombineTrials(Block, NDArray<const T, 2> coeff, Block output) {
    Combine(0, coeff, output);
  }
  void CombineImages(Block, NDArray<const T, 2> coeff, Block output) {
    Combine(capacity_, coeff, output);
  }
  void ProjectImageBorderInto(Block basis, Block av, std::size_t previous,
                              std::span<T> gram) {
    ProjectTrialBorderInto(basis, av, images_, previous, gram);
  }
  void ProjectTrialBorderInto(Block, Block, std::size_t active,
                              std::size_t previous, std::span<T> gram) {
    const auto [right, lower] = ArrayGramBorder(gram, active, previous);
    std::ranges::fill(gram, T{});
    SolverLocalPhase(space_, [&] {
      Slabs([&](std::size_t offset, auto v, auto w) {
        const NDArraySpace<T> local(v.size());
        for (std::size_t j = 0; j < active; ++j) {
          rows_.Read(capacity_ + j, offset, w);
          for (std::size_t i = j < previous ? previous : 0; i < active; ++i) {
            rows_.Read(i, offset, v);
            auto& target = j < previous ? lower.At({i - previous, j})
                                        : right.At({i, j - previous});
            target += local.Dotc(NDArray<const T, 1>(v, {v.size()}),
                                 NDArray<const T, 1>(w, {w.size()}));
          }
        }
      });
    });
    Reduce(gram);
  }
  OrthogonalizationReport OrthogonalizeTrialInto(
      std::size_t n, Vector w, std::span<T> h, std::span<T> tmp,
      OrthogonalizationOptions options, SolverWorkCounts* counts) {
    auto project = [&](std::size_t start, std::span<T> out) {
      std::ranges::fill(out, T{});
      SolverLocalPhase(space_, [&] {
        Slabs([&](std::size_t offset, auto row, auto) {
          const NDArraySpace<T> local(row.size());
          const NDArray<const T, 1> v(std::span(w.data() + offset, row.size()),
                                      {row.size()});
          for (std::size_t j = 0; j < out.size(); ++j) {
            rows_.Read(start + j, offset, row);
            out[j] += local.Dotc(NDArray<const T, 1>(row, {row.size()}), v);
          }
        });
      });
      Reduce(out);
    };
    return OrthogonalizeProjectionsInto(
        space_, w, h, tmp, n, options, counts,
        [&](std::span<T> out) {
          project(0, out);
          return true;
        },
        [&](std::size_t j) {
          T dot{};
          project(j, {&dot, 1});
          return dot;
        },
        [&](std::size_t j, T alpha) {
          SolverLocalPhase(space_, [&] {
            Slabs([&](std::size_t offset, auto row, auto) {
              rows_.Read(j, offset, row);
              for (std::size_t i = 0; i < row.size(); ++i) {
                w.data()[offset + i] -= alpha * row[i];
              }
            });
          });
        });
  }

 private:
  template <class F>
  void Slabs(F&& fn) {
    const auto n = space_.StorageElements(1);
    for (std::size_t offset = 0; offset < n;) {
      const auto length = std::min(left_.size(), n - offset);
      fn(offset, left_.first(length), right_.first(length));
      offset += length;
    }
  }
  void Reduce(std::span<T> values) const {
    if constexpr (requires { space_.Context(); }) {
      if (space_.Context().Size() > 1) {
        space_.Context().Sum(values);
      }
    }
  }
  void Store(std::size_t first, Block source) {
    SolverLocalPhase(space_, [&] {
      for (std::size_t j = 0; j < source.shape()[1]; ++j) {
        const auto v = space_.Column(source, j);
        rows_.Write(first + j, 0, std::span<const T>(v.data(), v.Size()));
      }
    });
  }
  void Combine(std::size_t bank, NDArray<const T, 2> c, Block output) {
    SolverLocalPhase(space_, [&] {
      FillInto(output, T{});
      Slabs([&](std::size_t offset, auto row, auto) {
        for (std::size_t i = 0; i < c.shape()[0]; ++i) {
          rows_.Read(bank + i, offset, row);
          for (std::size_t j = 0; j < c.shape()[1]; ++j) {
            const auto factor = c.At({i, j});
            auto* dst = space_.Column(output, j).data() + offset;
            for (std::size_t k = 0; k < row.size(); ++k) {
              dst[k] += factor * row[k];
            }
          }
        }
      });
    });
  }
  const Space& space_;
  Action& action_;
  Bank& rows_;
  std::size_t capacity_, images_ = 0;
  std::span<T> left_, right_;
};

}  // namespace autoqc
#endif  // AUTOQC_UTILS_EIGENSOLVER_STORAGE_HPP
