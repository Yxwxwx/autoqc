#ifndef AUTOQC_TEST_CI_SPARSE_INPUT_CHECK_HPP
#define AUTOQC_TEST_CI_SPARSE_INPUT_CHECK_HPP

#include <cstddef>
#include <span>

#include "ci/stp_sigma.hpp"
#include "utils/allocator.hpp"
#include "utils/ndarray.hpp"
#include "utils/solver.hpp"

namespace autoqc {

template <class Operator, LapackScalar T, class Output>
void ApplySparseFixtureBlock(Operator& op, NDArray<const T, 2> input,
                             Output output, Allocator allocator) {
  auto offsets = AllocateSolverBuffer<std::size_t>(
      allocator, ArraySizeAdd(input.shape()[1], 1));
  auto rows = AllocateSolverBuffer<std::size_t>(allocator, input.Size());
  auto values = AllocateSolverBuffer<T>(allocator, input.Size());
  std::size_t next = 0;
  offsets.Data()[0] = 0;
  for (std::size_t j = 0; j < input.shape()[1]; ++j) {
    for (std::size_t i = 0; i < input.shape()[0]; ++i) {
      const auto value = input.At({i, j});
      if (value != T{}) {
        rows.Data()[next] = i;
        values.Data()[next++] = value;
      }
    }
    offsets.Data()[j + 1] = next;
  }
  const CISparseBlockView<T> block{offsets.Span(), rows.Span().first(next),
                                   values.Span().first(next)};
  auto scratch = AllocateSolverBuffer<typename Operator::SparseEntry>(
      allocator, op.SparseWorkspaceEntries(block));
  op.ApplySparseBlock(block, output, scratch.Span());
}

}  // namespace autoqc

#endif  // AUTOQC_TEST_CI_SPARSE_INPUT_CHECK_HPP
