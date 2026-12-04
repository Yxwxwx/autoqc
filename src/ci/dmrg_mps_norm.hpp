#ifndef AUTOQC_CI_DMRG_MPS_NORM_HPP
#define AUTOQC_CI_DMRG_MPS_NORM_HPP

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2

#include <algorithm>
#include <array>
#include <block2.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <memory_resource>
#include <new>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "ci/dmrg_occupation.hpp"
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
  bool cas_input = false;
};

template <LapackScalar T>
void DMRGFactorPanel(T* panel, std::size_t rows, std::size_t cols,
                     Allocator allocator) {
  const auto length = LapackQrWorkspace<T>(rows, cols, false);
  ArrayRequire(!length.info, ArrayErrorCode::kWorkspace);
  auto tau = AllocateSolverBuffer<T>(allocator, std::min(rows, cols));
  auto work = AllocateSolverBuffer<T>(allocator, length.scalar);
  ArrayRequire(LapackQr(as<int>(rows), as<int>(cols), panel, tau.Data(),
                        work.Data(), as<int>(work.Size())) == 0,
               ArrayErrorCode::kBackend);
}

// Connected nonzero rows form independent QR blocks. A blockwise isometry
// preserves the full Gram matrix and drops only exact zero rows and columns.
template <LapackScalar T>
std::optional<std::size_t> DMRGFactorSparsePanel(std::span<const T> panel,
                                                 std::size_t rows,
                                                 std::size_t cols,
                                                 Buffer<T>& factor,
                                                 Allocator allocator) {
  auto parent = AllocateSolverBuffer<std::size_t>(allocator, rows);
  auto column = AllocateSolverBuffer<std::size_t>(allocator, cols);
  std::ranges::fill(parent.Span(), rows);
  const auto find = [&](std::size_t row) {
    while (parent.Data()[row] != row) {
      const auto next = parent.Data()[row];
      row = parent.Data()[row] = parent.Data()[next];
    }
    return row;
  };
  for (auto c = 0UZ; c < cols; ++c) {
    auto leader = rows;
    for (auto r = 0UZ; r < rows; ++r) {
      if (panel[c * rows + r] == T{}) {
        continue;
      }
      auto& link = parent.Data()[r];
      if (link == rows) {
        link = leader == rows ? r : leader;
      }
      if (link != leader) {
        const auto other = find(r);
        if (leader != rows && other != leader) {
          parent.Data()[std::max(leader, other)] = std::min(leader, other);
        }
        leader = std::min(leader, other);
        link = leader;
      }
    }
    column.Data()[c] = leader;
  }
  using Index = std::array<std::size_t, 2>;
  auto row_order = AllocateSolverBuffer<Index>(allocator, rows);
  auto col_order = AllocateSolverBuffer<Index>(allocator, cols);
  auto nr = 0UZ, nc = 0UZ;
  for (auto r = 0UZ; r < rows; ++r) {
    if (parent.Data()[r] != rows) {
      row_order.Data()[nr++] = {find(r), r};
    }
  }
  if (!nr) {
    return 0UZ;
  }
  for (auto c = 0UZ; c < cols; ++c) {
    if (column.Data()[c] != rows) {
      col_order.Data()[nc++] = {find(column.Data()[c]), c};
    }
  }
  const auto ro = row_order.Span().first(nr);
  const auto co = col_order.Span().first(nc);
  std::ranges::sort(ro);
  std::ranges::sort(co);
  if (nr == rows && nc == cols && ro.front()[0] == ro.back()[0]) {
    return std::nullopt;
  }

  PmrResource resource(allocator);
  std::pmr::vector<std::array<std::size_t, 4>> groups(&resource);
  auto rank = 0UZ;
  for (auto rb = 0UZ, cb = 0UZ; rb < nr;) {
    const auto group = ro[rb][0];
    auto re = rb + 1, ce = cb + 1;
    while (re < nr && ro[re][0] == group) {
      ++re;
    }
    while (ce < nc && co[ce][0] == group) {
      ++ce;
    }
    groups.push_back({rb, re, cb, ce});
    rank += std::min(re - rb, ce - cb);
    rb = re;
    cb = ce;
  }
  auto result = AllocateSolverBuffer<T>(allocator, ArrayMultiply(cols, rank));
  std::ranges::fill(result.Span(), T{});
  auto offset = 0UZ;
  for (const auto [rb, re, cb, ce] : groups) {
    const auto m = re - rb, n = ce - cb;
    const auto kept = std::min(m, n);
    auto block = AllocateSolverBuffer<T>(allocator, ArrayMultiply(m, n));
    for (auto c = 0UZ; c < n; ++c) {
      const auto* input = panel.data() + co[cb + c][1] * rows;
      for (auto r = 0UZ; r < m; ++r) {
        block.Data()[c * m + r] = input[ro[rb + r][1]];
      }
    }
    DMRGFactorPanel(block.Data(), m, n, allocator);
    for (auto c = 0UZ; c < n; ++c) {
      const auto used = std::min(c + 1, kept);
      auto* output = result.Data() + co[cb + c][1] * rank + offset;
      std::ranges::copy_n(block.Data() + c * m, used, output);
    }
    offset += kept;
  }
  factor = std::move(result);
  return rank;
}

// Track output charge only while traversing an endpoint. Exact projectors
// use one sector; the SD union imposes independent bounds at the two ends.
class DMRGNormProjection {
 public:
  // The two rejected components are disjoint and span the complement.
  enum class Part : std::uint8_t {
    kInside,
    kRejectedInactive,
    kRejectedExternal,
  };

  DMRGNormProjection(DMRGOccupation occupation, std::size_t inactive_sites,
                     std::size_t external_sites,
                     std::optional<DMRGChargeDefects> exact = {},
                     Part part = Part::kInside)
      : occupation_(occupation),
        inactive_sites_(inactive_sites),
        external_begin_(ArraySizeAdd(inactive_sites, occupation.active)),
        sites_(ArraySizeAdd(external_begin_, external_sites)),
        exact_(exact),
        part_(part) {
    occupation_.Validate();
    ArrayRequire(!exact_ || (exact_->holes <= DMRGOccupation::kMaxDefects &&
                             exact_->particles <= DMRGOccupation::kMaxDefects),
                 ArrayErrorCode::kLayout);
    ArrayRequire((inactive_sites == occupation.inactive ||
                  (inactive_sites == 1 && occupation.inactive > 1)) &&
                     (external_sites == occupation.external ||
                      (external_sites == 1 && occupation.external > 1)),
                 ArrayErrorCode::kShape);
  }

  bool Supports(std::size_t n) const {
    ArrayRequire(n == sites_, ArrayErrorCode::kShape);
    return (
        (part_ != Part::kInside || !exact_ || occupation_.Allows(*exact_)) &&
        (inactive_sites_ || Keep(true, 0)) &&
        (external_begin_ != sites_ || Ignore(false) || Keep(false, 0)));
  }

  std::size_t Width(std::size_t cut) const noexcept {
    if (cut && cut < inactive_sites_) {
      return Limit(true) + 1 + as<std::size_t>(Reject(true));
    }
    if (cut > external_begin_ && cut < sites_ && !Ignore(false)) {
      return Limit(false) + 1 + as<std::size_t>(Reject(false));
    }
    return 1;
  }

  bool KeepsCASInput(std::size_t site, int electrons) const {
    ArrayRequire(electrons >= 0, ArrayErrorCode::kLayout);
    if (site < inactive_sites_) {
      const auto orbitals = inactive_sites_ == 1 ? occupation_.inactive : 1UZ;
      return as<std::size_t>(electrons) == orbitals * occupation_.capacity;
    }
    return site < external_begin_ || electrons == 0;
  }

  bool Advance(std::size_t site, int electrons, std::size_t right,
               std::size_t& left) const {
    const bool inactive = site < inactive_sites_;
    if (!inactive && (site < external_begin_ || Ignore(false))) {
      left = 0;
      return true;
    }
    ArrayRequire(electrons >= 0, ArrayErrorCode::kLayout);
    const auto occupied = as<std::size_t>(electrons);
    auto defects = occupied;
    if (inactive) {
      const auto orbitals = inactive_sites_ == 1 ? occupation_.inactive : 1UZ;
      const auto full = orbitals * occupation_.capacity;
      ArrayRequire(occupied <= full, ArrayErrorCode::kLayout);
      defects = full - occupied;
    }
    const auto total = ArraySizeAdd(right, defects);
    const auto limit = Limit(inactive);
    const bool closes = site == (inactive ? 0 : external_begin_);
    const bool reject = Reject(inactive);
    // One overflow bucket is enough for a failed upper bound.
    left = closes ? 0 : std::min(total, limit + as<std::size_t>(reject));
    return closes ? Keep(inactive, total) : (reject || total <= limit);
  }

 private:
  bool Ignore(bool inactive) const noexcept {
    return !inactive && part_ == Part::kRejectedInactive;
  }
  bool Reject(bool inactive) const noexcept {
    return part_ ==
           (inactive ? Part::kRejectedInactive : Part::kRejectedExternal);
  }
  bool Keep(bool inactive, std::size_t count) const noexcept {
    const auto limit = Limit(inactive);
    return (exact_ ? count == limit : count <= limit) != Reject(inactive);
  }
  std::size_t Limit(bool inactive) const noexcept {
    return exact_ ? (inactive ? exact_->holes : exact_->particles)
                  : DMRGOccupation::kMaxDefects;
  }

  DMRGOccupation occupation_;
  std::size_t inactive_sites_;
  std::size_t external_begin_;
  std::size_t sites_;
  std::optional<DMRGChargeDefects> exact_;
  Part part_;
};

// Stream the norm of a sum of MPO-MPS products through right-to-left QR.
// Only one local factor and the next QR matrix are live. This measures small
// residuals in vector space without subtracting order-one squared norms.
// The private input states are one-site, fully left-canonical (K at the last
// site). For SU2, expand just the current tensor using the highest-weight
// spin projection. No determinant-space objects are formed.
template <class S, LapackScalar T, bool projected = false,
          class SpinRows = std::nullptr_t>
double DMRGProductNormInto(
    std::span<const DMRGNormTerm<S, T>> terms,
    const std::vector<
        std::shared_ptr<block2::StateInfo<DMRGResidualSymmetry<S>>>>& basis,
    const std::shared_ptr<block2::CG<S>>& cg, Allocator allocator,
    const DMRGNormProjection* projection = nullptr, NDArray<T, 2> gram = {},
    SpinRows spin_rows = nullptr) {
  using A = DMRGResidualSymmetry<S>;
  using Op = block2::OpElement<A, T>;
  using Product = block2::OpProduct<A, T>;
  using Sum = block2::OpSum<A, T>;
  constexpr bool kSpin = std::same_as<S, block2::SU2>;
  const auto n = basis.size();
  ArrayRequire(n > 0 && !terms.empty(), ArrayErrorCode::kShape);
  const bool compute_gram = gram.Size() != 0;
  ArrayRequire(!compute_gram || (gram.shape()[0] == terms.size() &&
                                 gram.shape()[1] == terms.size()),
               ArrayErrorCode::kShape);
  if (compute_gram) {
    FillInto(gram, T{});
  }
  if constexpr (projected) {
    ArrayRequire(projection != nullptr, ArrayErrorCode::kLayout);
    if (!projection->Supports(n)) {
      return 0.;
    }
  }
  auto offset_l =
      AllocateSolverBuffer<std::size_t>(allocator, terms.size() + 1);
  auto offset_r =
      AllocateSolverBuffer<std::size_t>(allocator, terms.size() + 1);
  auto right = AllocateSolverBuffer<T>(allocator, terms.size());
  for (auto b = 0UZ; b < terms.size(); ++b) {
    ArrayRequire(
        terms[b].ket && as<std::size_t>(terms[b].ket->n_sites) == n &&
            terms[b].ket->dot == 1 && (!terms[b].cas_input || projected) &&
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
    auto width_l = 1UZ, width_r = 1UZ;
    if constexpr (projected) {
      width_l = projection->Width(site);
      width_r = projection->Width(site + 1);
    }
    offset_l.Data()[0] = 0;
    for (auto b = 0UZ; b < terms.size(); ++b) {
      const auto width = ArrayMultiply(cut(*terms[b].ket, site).Size(),
                                       op_width(terms[b].op, site));
      offset_l.Data()[b + 1] =
          ArraySizeAdd(offset_l.Data()[b], ArrayMultiply(width, width_l));
    }
    const auto rows = ArrayMultiply(physical_offset.Span().back(), rank);
    const auto cols = site == 0 ? (compute_gram ? terms.size() : 1UZ)
                                : offset_l.Span().back();
    auto panel = AllocateSolverBuffer<T>(allocator, ArrayMultiply(rows, cols));
    std::ranges::fill(panel.Span(), T{});
    for (auto b = 0UZ; b < terms.size(); ++b) {
      const auto& term = terms[b];
      const auto& ket = term.ket;
      const auto left_cut = cut(*ket, site);
      const auto right_cut = cut(*ket, site + 1);
      const auto left_width = left_cut.Size(), right_width = right_cut.Size();
      const auto left_offset =
          site == 0 ? (compute_gram ? b : 0UZ) : offset_l.Data()[b];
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
        if constexpr (projected) {
          if (term.cas_input && !projection->KeepsCASInput(site, qin.n())) {
            return;
          }
        }
        const auto apply_component = [&](int input, std::size_t slot,
                                         double spin_coefficient) {
          if (input < 0) {
            return;
          }
          ArrayRequire(input < mps_basis.n, ArrayErrorCode::kLayout);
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
                             np == mps_basis.n_states[input] && slot < np,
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
              T weight = scale * sign * value;
              if constexpr (kSpin) {
                weight *= as<T>(spin_coefficient *
                                cg->cg(jl, mps_basis.quanta[input].twos(), jr,
                                       ml, qin.twos(), mr));
              }
              const auto emit = [&](std::size_t lv, std::size_t rv) {
                const auto ld = left_offset + lv * left_width +
                                offset(left_cut, il, jl, ml, nl);
                const auto rd = right_offset + rv * right_width +
                                offset(right_cut, ir, jr, mr, nr);
                ArrayRequire(
                    ld + nl <= cols && rd + nr <= offset_r.Data()[b + 1],
                    ArrayErrorCode::kBounds);
                for (auto i = 0UZ; i < nl; ++i) {
                  auto* out =
                      panel.Data() + (ld + i) * rows + out_physical * rank;
                  for (auto j = 0UZ; j < nr; ++j) {
                    const auto coefficient =
                        weight * (*data->data)[(i * np + slot) * nr + j];
                    const auto* in = right.Data() + (rd + j) * rank;
                    for (auto x = 0UZ; x < rank; ++x) {
                      out[x] += coefficient * in[x];
                    }
                  }
                }
              };
              if constexpr (projected) {
                for (auto pr = 0UZ; pr < width_r; ++pr) {
                  auto pl = 0UZ;
                  if (projection->Advance(site, local.quanta[p].n(), pr, pl)) {
                    emit(l * width_l + pl, r * width_r + pr);
                  }
                }
              } else {
                emit(l, r);
              }
            }
          }
        };
        if constexpr (kSpin && !std::same_as<SpinRows, std::nullptr_t>) {
          const auto rows = spin_rows(site);
          if (!rows.empty()) {
            ArrayRequire(rows.size() == physical_offset.Span().back(),
                         ArrayErrorCode::kLayout);
            for (const auto& component :
                 rows[physical_offset.Data()[q] + q_slot].Terms()) {
              apply_component(component.sector, component.slot,
                              component.coefficient);
            }
            return;
          }
        }
        S label{};
        if constexpr (kSpin) {
          label = S(qin.n(), qin.n() % 2, qin.pg());
        } else {
          label = qin;
        }
        const auto input = mps_basis.find_state(label);
        ArrayRequire(
            input < 0 || mps_basis.n_states[input] == local.n_states[q],
            ArrayErrorCode::kLayout);
        apply_component(input, q_slot, 1.);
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
      if (compute_gram) {
        for (auto row = 0UZ; row < rows; ++row) {
          T total{};
          for (auto i = 0UZ; i < cols; ++i) {
            const T value = panel.Data()[i * rows + row];
            total += value;
            for (auto j = 0UZ; j < cols; ++j) {
              gram.At({i, j}) +=
                  ArrayConjugate(value) * panel.Data()[j * rows + row];
            }
          }
          norm = std::hypot(norm, std::abs(total));
        }
      } else {
        for (const auto value : panel.Span()) {
          norm = std::hypot(norm, std::abs(value));
        }
      }
      return norm;
    }
    if constexpr (projected) {
      if (panel.Size() >= 65536UZ) {
        std::optional<std::size_t> reduced;
        try {
          reduced = DMRGFactorSparsePanel(std::as_const(panel).Span(), rows,
                                          cols, right, allocator);
        } catch (const std::bad_alloc&) {
          // The intact panel can be factored without the block workspace.
          reduced.reset();
        }
        if (reduced) {
          if (!*reduced) {
            return 0.;
          }
          rank = *reduced;
          std::swap(offset_l, offset_r);
          continue;
        }
      }
    }
    DMRGFactorPanel(panel.Data(), rows, cols, allocator);
    rank = std::min(rows, cols);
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
