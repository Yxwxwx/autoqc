#ifndef AUTOQC_CI_DMRG_MPS_NORM_HPP
#define AUTOQC_CI_DMRG_MPS_NORM_HPP

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2

#include <algorithm>
#include <block2.hpp>
#include <cmath>
#include <cstddef>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/solver.hpp"

namespace autoqc {

template <class S>
using DMRGResidualSymmetry =
    std::conditional_t<std::same_as<S, block2::SU2>, block2::SZ, S>;

// An identity branch also carries the scalar constant from an MPO. Operator
// branches use unsimplified Abelian MPOs and omit their separate constants.
template <class S, LapackScalar T>
struct DMRGNormTerm {
  block2::MPO<DMRGResidualSymmetry<S>, T>* op = nullptr;
  std::shared_ptr<block2::MPS<S, T>> ket;
  T coefficient{};
};

// Stream the norm of a sum of MPO-MPS products through right-to-left QR.
// Only one local factor and the next QR matrix are live. This measures small
// residuals in vector space without subtracting order-one squared norms.
// The private input states are one-site, fully left-canonical (K at the last
// site). For SU2, expand just the current tensor using the highest-weight
// spin projection. No determinant-space objects are formed.
template <class S, LapackScalar T>
double DMRGProductNormInto(
    std::span<const DMRGNormTerm<S, T>> terms,
    const std::vector<
        std::shared_ptr<block2::StateInfo<DMRGResidualSymmetry<S>>>>& basis,
    const std::shared_ptr<block2::CG<S>>& cg, Allocator allocator) {
  using A = DMRGResidualSymmetry<S>;
  using Op = block2::OpElement<A, T>;
  using Product = block2::OpProduct<A, T>;
  using Sum = block2::OpSum<A, T>;
  constexpr bool kSpin = std::same_as<S, block2::SU2>;
  const auto n = basis.size();
  ArrayRequire(n > 0 && !terms.empty(), ArrayErrorCode::kShape);
  auto offset_l =
      AllocateSolverBuffer<std::size_t>(allocator, terms.size() + 1);
  auto offset_r =
      AllocateSolverBuffer<std::size_t>(allocator, terms.size() + 1);
  auto right = AllocateSolverBuffer<T>(allocator, terms.size());
  for (auto b = 0UZ; b < terms.size(); ++b) {
    ArrayRequire(
        terms[b].ket && as<std::size_t>(terms[b].ket->n_sites) == n &&
            terms[b].ket->dot == 1 &&
            (!terms[b].op || as<std::size_t>(terms[b].op->n_sites) == n),
        ArrayErrorCode::kLayout);
    right.Data()[b] = T{1};
    offset_r.Data()[b] = b;
  }
  offset_r.Data()[terms.size()] = terms.size();
  auto rank = 1UZ;
  for (auto site = n; site-- > 0;) {
    const auto& local = *basis[site];
    auto physical_offset = AllocateSolverBuffer<std::size_t>(
        allocator, ArraySizeAdd(as<std::size_t>(local.n), 1));
    physical_offset.Data()[0] = 0;
    for (int p = 0; p < local.n; ++p) {
      physical_offset.Data()[p + 1] =
          ArraySizeAdd(physical_offset.Data()[p], local.n_states[p]);
    }
    struct Cut {
      block2::StateInfo<S> states;
      Buffer<std::size_t> offset;
      int boundary_spin = 0;
      bool boundary = false;
      std::size_t Size() const {
        return offset.Span().back();
      }
    };
    const auto cut = [&](const block2::MPS<S, T>& ket, std::size_t at) {
      Cut out;
      out.boundary = at == 0 || at == n;
      out.boundary_spin = at == n ? ket.info->target.twos() : 0;
      if (out.boundary) {
        out.states =
            block2::StateInfo<S>(at == 0 ? ket.info->vacuum : ket.info->target);
      } else {
        out.states.load_data(ket.info->get_filename(true, as<int>(at)));
      }
      out.offset = AllocateSolverBuffer<std::size_t>(
          allocator, ArraySizeAdd(as<std::size_t>(out.states.n), 1));
      out.offset.Data()[0] = 0;
      for (int j = 0; j < out.states.n; ++j) {
        const auto multiplicity =
            kSpin && !out.boundary ? out.states.quanta[j].multiplicity() : 1;
        out.offset.Data()[j + 1] = ArraySizeAdd(
            out.offset.Data()[j], ArrayMultiply(out.states.n_states[j],
                                                as<std::size_t>(multiplicity)));
      }
      return out;
    };
    const auto op_width = [&](auto* op, std::size_t at) -> std::size_t {
      if (!op || at == 0 || at == n) {
        return 1;
      }
      op->load_left_operators(as<int>(at - 1));
      const auto width = as<std::size_t>(op->left_operator_names[at - 1]->n);
      op->unload_left_operators(as<int>(at - 1));
      return width;
    };
    offset_l.Data()[0] = 0;
    for (auto b = 0UZ; b < terms.size(); ++b) {
      const auto width = ArrayMultiply(cut(*terms[b].ket, site).Size(),
                                       op_width(terms[b].op, site));
      offset_l.Data()[b + 1] = ArraySizeAdd(offset_l.Data()[b], width);
    }
    const auto rows = ArrayMultiply(physical_offset.Span().back(), rank);
    const auto cols = site == 0 ? 1UZ : offset_l.Span().back();
    auto panel = AllocateSolverBuffer<T>(allocator, ArrayMultiply(rows, cols));
    std::ranges::fill(panel.Span(), T{});
    for (auto b = 0UZ; b < terms.size(); ++b) {
      const auto& term = terms[b];
      const auto& ket = term.ket;
      const auto left_cut = cut(*ket, site);
      const auto right_cut = cut(*ket, site + 1);
      const auto left_width = left_cut.Size(), right_width = right_cut.Size();
      const auto left_offset = site == 0 ? 0UZ : offset_l.Data()[b];
      const auto right_offset = offset_r.Data()[b];
      const T scale = site == 0 ? term.coefficient : T{1};
      const auto tensor =
          block2::UnfusedMPS<S, T>::forward_mps_tensor(as<int>(site), ket);
      const auto& mps_basis = *ket->info->basis[site];
      const auto accumulate = [&](std::size_t l, std::size_t r, int p, int q,
                                  std::size_t p_slot, std::size_t q_slot,
                                  T value) {
        if (value == T{}) {
          return;
        }
        const auto qin = local.quanta[q];
        S physical_label{};
        if constexpr (kSpin) {
          physical_label = S(qin.n(), qin.n() % 2, qin.pg());
        } else {
          physical_label = qin;
        }
        const auto input = mps_basis.find_state(physical_label);
        if (input < 0) {
          return;
        }
        ArrayRequire(mps_basis.n_states[input] == local.n_states[q],
                     ArrayErrorCode::kLayout);
        const auto out_physical = physical_offset.Data()[p] + p_slot;
        for (const auto& [labels, data] : tensor->data[input]) {
          const auto [ql, qr] = labels;
          const auto il = left_cut.states.find_state(ql);
          const auto ir = right_cut.states.find_state(qr);
          ArrayRequire(il >= 0 && ir >= 0, ArrayErrorCode::kLayout);
          const auto nl = as<std::size_t>(data->shape[0]);
          const auto nr = as<std::size_t>(data->shape[2]);
          const auto np = as<std::size_t>(data->shape[1]);
          ArrayRequire(nl == left_cut.states.n_states[il] &&
                           nr == right_cut.states.n_states[ir] &&
                           np == local.n_states[q],
                       ArrayErrorCode::kLayout);
          const auto sign =
              ((local.quanta[p].n() - qin.n()) & 1) && ql.is_fermion() ? T{-1}
                                                                       : T{1};
          const int jl = kSpin ? ql.twos() : 0;
          const int jr = kSpin ? qr.twos() : 0;
          for (int ml = -jl; ml <= jl; ml += 2) {
            const int mr = ml + (kSpin ? qin.twos() : 0);
            if (std::abs(mr) > jr ||
                (left_cut.boundary && ml != left_cut.boundary_spin) ||
                (right_cut.boundary && mr != right_cut.boundary_spin)) {
              continue;
            }
            const auto offset = [](const Cut& bond, int i, int j, int m,
                                   std::size_t width) {
              return bond.offset.Data()[i] +
                     (bond.boundary ? 0UZ
                                    : as<std::size_t>((j + m) / 2) * width);
            };
            const auto ld =
                left_offset + l * left_width + offset(left_cut, il, jl, ml, nl);
            const auto rd = right_offset + r * right_width +
                            offset(right_cut, ir, jr, mr, nr);
            ArrayRequire(ld + nl <= cols && rd + nr <= offset_r.Data()[b + 1],
                         ArrayErrorCode::kBounds);
            T weight = scale * sign * value;
            if constexpr (kSpin) {
              weight *= as<T>(
                  cg->cg(jl, physical_label.twos(), jr, ml, qin.twos(), mr));
            }
            for (auto i = 0UZ; i < nl; ++i) {
              auto* out = panel.Data() + (ld + i) * rows + out_physical * rank;
              for (auto j = 0UZ; j < nr; ++j) {
                const auto coefficient =
                    weight * (*data->data)[(i * np + q_slot) * nr + j];
                const auto* in = right.Data() + (rd + j) * rank;
                for (auto x = 0UZ; x < rank; ++x) {
                  out[x] += coefficient * in[x];
                }
              }
            }
          }
        }
      };
      if (!term.op) {
        for (int p = 0; p < local.n; ++p) {
          for (auto i = 0UZ; i < local.n_states[p]; ++i) {
            accumulate(0, 0, p, p, i, i, T{1});
          }
        }
        continue;
      }
      term.op->load_tensor(as<int>(site));
      const auto& opt = *term.op->tensors[site];
      const auto& matrix = *opt.lmat;
      for (auto e = 0UZ; e < matrix.data.size(); ++e) {
        const auto& entry = matrix.data[e];
        if (entry->get_type() == block2::OpTypes::Zero) {
          continue;
        }
        const auto [l, r] = [&] {
          if (site == 0) {
            return std::pair{0UZ, e};
          }
          if (site == n - 1) {
            return std::pair{e, 0UZ};
          }
          const auto loc =
              static_cast<const block2::SymbolicMatrix<A>&>(matrix).indices[e];
          return std::pair{as<std::size_t>(loc.first),
                           as<std::size_t>(loc.second)};
        }();
        const auto apply = [&](const auto& op, T factor) {
          const auto& primitive = *opt.ops.at(op->abs_expr());
          if (primitive.factor == T{}) {
            return;
          }
          for (int z = 0; z < primitive.info->n; ++z) {
            const auto x = primitive.info->quanta[z];
            const auto p =
                local.find_state(x.get_bra(primitive.info->delta_quantum));
            const auto q = local.find_state(x.get_ket());
            ArrayRequire(p >= 0 && q >= 0, ArrayErrorCode::kBackend);
            const auto cell = primitive[z];
            for (auto i = 0UZ; i < local.n_states[p]; ++i) {
              for (auto j = 0UZ; j < local.n_states[q]; ++j) {
                accumulate(
                    l, r, p, q, i, j,
                    factor * primitive.factor *
                        cell(as<decltype(cell.m)>(i), as<decltype(cell.n)>(j)));
              }
            }
          }
        };
        if (entry->get_type() == block2::OpTypes::Elem) {
          apply(entry, static_cast<const Op&>(*entry).factor);
        } else {
          ArrayRequire(entry->get_type() == block2::OpTypes::Sum,
                       ArrayErrorCode::kBackend);
          for (const auto& item : static_cast<const Sum&>(*entry).strings) {
            const Product& p = *item;
            ArrayRequire(p.a && !p.b && !p.conj, ArrayErrorCode::kBackend);
            apply(p.a, p.factor);
          }
        }
      }
      term.op->unload_tensor(as<int>(site));
    }
    if (site == 0) {
      double norm = 0.;
      for (const auto value : panel.Span()) {
        norm = std::hypot(norm, std::abs(value));
      }
      return norm;
    }
    const auto length = LapackQrWorkspace<T>(rows, cols, false);
    ArrayRequire(!length.info, ArrayErrorCode::kWorkspace);
    rank = std::min(rows, cols);
    auto tau = AllocateSolverBuffer<T>(allocator, rank);
    auto workspace = AllocateSolverBuffer<T>(allocator, length.scalar);
    ArrayRequire(
        LapackQr(as<int>(rows), as<int>(cols), panel.Data(), tau.Data(),
                 workspace.Data(), as<int>(workspace.Size())) == 0,
        ArrayErrorCode::kBackend);
    right = AllocateSolverBuffer<T>(allocator, ArrayMultiply(cols, rank));
    for (auto c = 0UZ; c < cols; ++c) {
      const auto used = std::min(c + 1, rank);
      std::ranges::copy_n(panel.Data() + c * rows, used,
                          right.Data() + c * rank);
      std::fill_n(right.Data() + c * rank + used, rank - used, T{});
    }
    std::swap(offset_l, offset_r);
  }
  return 0.;
}

}  // namespace autoqc
#endif
#endif  // AUTOQC_CI_DMRG_MPS_NORM_HPP
