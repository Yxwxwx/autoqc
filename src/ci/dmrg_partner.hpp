#ifndef AUTOQC_CI_DMRG_PARTNER_HPP
#define AUTOQC_CI_DMRG_PARTNER_HPP

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2

#include <algorithm>
#include <block2.hpp>  // IWYU pragma: keep
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <memory_resource>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include <core/matrix.hpp>
#include <core/state_info.hpp>
#include <dmrg/mps.hpp>
#include <dmrg/mps_unfused.hpp>

#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/group_action.hpp"
#include "utils/ndarray.hpp"
#include "utils/solver.hpp"

namespace autoqc {

// Apply an adjacent-pair monomial action to a right-canonical SGF chain.
// Each refactorization is an economy SVD with every singular value retained.
template <class S>
auto DMRGTransformAdjacentPairs(
    const std::shared_ptr<block2::MPS<S, std::complex<double>>>& input,
    std::span<const std::uint8_t> phases, std::string_view tag,
    Allocator allocator, PmrResource& persistent, std::size_t memory_limit) {
  using T = std::complex<double>;
  using Unfused = block2::UnfusedMPS<S, T>;
  using Tensor = block2::SparseTensor<S, T>;
  using Matrix = block2::GTensor<T>;
  const auto n = input->n_sites;
  ArrayRequire(n > 0 && n % 2 == 0 && input->center == 0 && input->dot == 1 &&
                   phases.size() == as<std::size_t>(n),
               ArrayErrorCode::kLayout);
  auto& old = *input->info;
  const auto character =
      old.basis[0]->quanta[1].pg() ^ old.basis[1]->quanta[1].pg();
  for (int i = 0; i < n; i += 2) {
    for (int j = i; j < i + 2; ++j) {
      const auto& s = *old.basis[j];
      ArrayRequire(s.n == 2 && s.quanta[0].n() == 0 && s.quanta[1].n() == 1 &&
                       s.n_states[0] == 1 && s.n_states[1] == 1,
                   ArrayErrorCode::kLayout);
    }
    ArrayRequire((old.basis[i]->quanta[1].pg() ^
                  old.basis[i + 1]->quanta[1].pg()) == character,
                 ArrayErrorCode::kLayout);
  }
  const auto transformed = [&](S q) {
    if (q.n() % 2) {
      q.set_pg(q.pg() ^ character);
    }
    return q;
  };
  const auto target = transformed(old.target);
  const auto maximum = old.get_max_bond_dimension();
  const auto guess =
      ArrayMultiply(sizeof(T), ArrayMultiply(16UZ * as<std::size_t>(n),
                                             ArrayMultiply(maximum, maximum)));
  BudgetAllocator budget(allocator, memory_limit);
  auto outside = budget.ReserveBytes(guess);
  ArrayRequire(bool(outside), ArrayErrorCode::kWorkspace);
  const auto work = budget.GetAllocator();
  PmrResource project(work);
  const auto make = [&]<class Native>(auto&&... args) {
    return std::allocate_shared<Native>(
        std::pmr::polymorphic_allocator<Native>(&project),
        std::forward<decltype(args)>(args)...);
  };
  Unfused result;
  // The returned MPS retains its native info and must outlive this workspace.
  result.info = std::allocate_shared<block2::MPSInfo<S>>(
      std::pmr::polymorphic_allocator<block2::MPSInfo<S>>(&persistent), n,
      old.vacuum, target, old.basis);
  result.info->tag.assign(tag);
  result.info->bond_dim = 1;
  result.center = 0;
  result.dot = 1;
  result.n_sites = n;
  result.canonical_form.assign(n, 'R');
  result.canonical_form.front() = 'S';
  result.tensors.resize(n);
  // Populate every native dimension file, including the left boundary.
  auto& info = *result.info;
  info.set_bond_dimension(1);
  const auto save_dimension = [&](int i, const auto& widths) {
    auto& dim = *info.right_dims[i];
    dim.allocate(as<int>(widths.size()));
    std::size_t length = 0, j = 0;
    for (const auto& [quantum, width] : widths) {
      ArrayRequire(width <= std::numeric_limits<block2::ubond_t>::max(),
                   ArrayErrorCode::kOverflow);
      dim.quanta[j] = quantum;
      dim.n_states[j++] = as<block2::ubond_t>(width);
      length = ArraySizeAdd(length, width);
    }
    ArrayRequire(length <= std::numeric_limits<block2::ubond_t>::max(),
                 ArrayErrorCode::kOverflow);
    dim.n_states_total = as<block2::ubond_t>(length);
    info.bond_dim = std::max(info.bond_dim, as<block2::ubond_t>(length));
    info.save_right_dims(i);
  };
  const auto dims_of = [&](int cut) {
    std::pmr::map<S, std::size_t> widths(&project);
    if (cut == 0) {
      widths.emplace(target, 1);
      return widths;
    }
    auto& dims = *old.right_dims[cut];
    old.load_right_dims(cut);
    for (int i = 0; i < dims.n; ++i) {
      // The suffix transforms by the same character as the prefix.
      widths.emplace(transformed(dims.quanta[i]), dims.n_states[i]);
    }
    dims.deallocate();
    return widths;
  };
  for (int site = 0; site <= n; site += 2) {
    save_dimension(site, dims_of(site));
  }

  struct Axis {
    S prefix;
    std::size_t occupation, width, offset = 0;
  };
  for (int site = 0; site < n; site += 2) {
    const auto a = Unfused::forward_mps_tensor(site, input);
    const auto b = Unfused::forward_mps_tensor(site + 1, input);
    auto a_new = make.template operator()<Tensor>(),
         b_new = make.template operator()<Tensor>();
    a_new->data.resize(2);
    b_new->data.resize(2);
    auto both = std::pmr::map<S, std::size_t>(&project);
    const auto left_dims = dims_of(site), right_dims = dims_of(site + 2);
    const auto& middle_left = *old.basis[site];
    const auto& middle_right = *old.basis[site + 1];
    for (const auto& [q_right, width] : right_dims) {
      for (std::size_t p = 0; p < 2; ++p) {
        const S middle = q_right + middle_right.quanta[p];
        if (info.right_dims_fci[site + 1]->find_state(middle) >= 0) {
          both.try_emplace(middle, 0);
        }
      }
    }
    for (auto& [middle, bond] : both) {
      const S prefix = target - middle;
      std::pmr::vector<Axis> left(&project), right(&project);
      std::size_t nl = 0, nr = 0;
      for (std::size_t q = 0; q < 2; ++q) {
        const S edge = prefix - middle_left.quanta[q];
        if (const auto it = left_dims.find(target - edge);
            it != left_dims.end()) {
          left.push_back({edge, q, it->second, nl});
          nl = ArraySizeAdd(nl, it->second);
        }
      }
      for (std::size_t p = 0; p < 2; ++p) {
        if (const auto it = right_dims.find(middle - middle_right.quanta[p]);
            it != right_dims.end()) {
          right.push_back({target - it->first, p, it->second, nr});
          nr = ArraySizeAdd(nr, it->second);
        }
      }
      if (nl == 0 || nr == 0) {
        continue;
      }
      const auto r = std::min(nl, nr);
      auto payload = AllocateSolverBuffer<T>(work, ArrayMultiply(nl, nr));
      std::ranges::fill(payload.Span(), T{});
      const NDArray<T, 2> m(payload.Span(), {nl, nr});
      for (const auto& l : left) {
        for (const auto& rr : right) {
          const auto p = rr.occupation, q = l.occupation;
          const auto phase = as<unsigned>(
              (p * phases[site] + q * phases[site + 1] + 2 * p * q) & 3);
          const T factor = MonomialQuarterTurn(phase, T{1});
          const auto tile =
              m.SliceAxis(0, NDArraySlice::Range(l.offset, l.offset + l.width))
                  .SliceAxis(
                      1, NDArraySlice::Range(rr.offset, rr.offset + rr.width));
          const S x = transformed(l.prefix), y = transformed(rr.prefix);
          for (const auto& [qa, aa] : a->data[p]) {
            if (qa.first != x) {
              continue;
            }
            for (const auto& [qb, bb] : b->data[q]) {
              if (qb.first != qa.second || qb.second != y) {
                continue;
              }
              const NDArray<const T, 2> a_block(
                  *aa->data, {l.width, as<std::size_t>(aa->shape[2])});
              const NDArray<const T, 2> b_block(
                  *bb->data, {as<std::size_t>(aa->shape[2]), rr.width});
              auto scratch = AllocateSolverBuffer<T>(
                  work, MatmulWorkspace(a_block.Conjugate(),
                                        b_block.Conjugate(), tile));
              MatmulInto(a_block.Conjugate(), b_block.Conjugate(), tile,
                         scratch.Span(), factor, T{1});
            }
          }
        }
      }
      auto uu = AllocateSolverBuffer<T>(work, ArrayMultiply(nl, r));
      auto vv = AllocateSolverBuffer<T>(work, ArrayMultiply(r, nr));
      auto ss = AllocateSolverBuffer<double>(work, r);
      const NDArray<T, 2> u(uu.Span(), {nl, r}), v(vv.Span(), {r, nr});
      const NDArraySpace<T> space(0);
      const auto plan = SolverWorkspacePlan<NDArraySpace<T>>::Prepare(
          space, 0, 0, 0, 0, SvdWorkspace<T>(nl, nr));
      auto memory = plan.Allocate(work);
      ArrayRequire(as<bool>(memory), ArrayErrorCode::kWorkspace);
      SolverWorkspace workspace(plan, space, memory.Value().Span());
      ArrayRequire(SvdInto(m.AsConst(), NDArray<double, 1>(ss.Span(), {r}), u,
                           v, workspace.Lapack()) == 0,
                   ArrayErrorCode::kNumeric);
      for (const auto& axis : left) {
        auto part = make.template operator()<Matrix>(axis.width, 1, r);
        for (std::size_t i = 0; i < axis.width; ++i) {
          for (std::size_t k = 0; k < r; ++k) {
            part->data->at(i * r + k) =
                u.At({axis.offset + i, k}) * ss.Data()[k];
          }
        }
        a_new->data[axis.occupation].emplace_back(
            std::pair(axis.prefix, prefix), std::move(part));
      }
      for (const auto& axis : right) {
        auto part = make.template operator()<Matrix>(r, 1, axis.width);
        for (std::size_t k = 0; k < r; ++k) {
          for (std::size_t j = 0; j < axis.width; ++j) {
            part->data->at(k * axis.width + j) = v.At({k, axis.offset + j});
          }
        }
        b_new->data[axis.occupation].emplace_back(
            std::pair(prefix, axis.prefix), std::move(part));
      }
      bond = r;
    }
    std::erase_if(both, [](const auto& entry) { return entry.second == 0; });
    save_dimension(site + 1, both);
    result.tensors[site] = std::move(a_new);
    result.tensors[site + 1] = std::move(b_new);
  }
  info.save_mutable();
  return result.finalize();
}

}  // namespace autoqc
#endif
#endif  // AUTOQC_CI_DMRG_PARTNER_HPP
