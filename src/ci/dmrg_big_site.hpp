#ifndef AUTOQC_CI_DMRG_BIG_SITE_HPP
#define AUTOQC_CI_DMRG_BIG_SITE_HPP

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2 && defined(_USE_BIG_SITE)
#include <algorithm>
#include <block2.hpp>
#include <cstddef>
#include <limits>
#include <memory>
#include <memory_resource>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"

namespace autoqc {

// Keep the reference endpoint and all single charge defects. The reduced SU2
// labels keep one spin doublet per missing/added electron and do not enumerate
// spin determinants. A final zero/one-defect state has zero or one defect at
// each intermediate fusion, so restricting the bra and ket after each tensor
// product leaves exactly the matrix element of the full local word.
template <class S>
auto DMRGEndpointBasis(const block2::StateInfo<S>& left,
                       const block2::StateInfo<S>& right, bool core,
                       PmrResource& resource) {
  using State = block2::StateInfo<S>;
  ArrayRequire(left.n > 0 && right.n > 0, ArrayErrorCode::kLayout);
  const S l0 = left.quanta[core ? left.n - 1 : 0];
  const S r0 = right.quanta[core ? right.n - 1 : 0];
  const int parent = l0.n() + r0.n();
  const auto defect = [&](S q) {
    return core ? parent - q.n() : q.n() - parent;
  };
  std::pmr::vector<S> labels(&resource);
  for (int l = 0; l < left.n; ++l) {
    for (int r = 0; r < right.n; ++r) {
      const auto q = left.quanta[l] + right.quanta[r];
      for (int k = 0; k < q.count(); ++k) {
        const auto d = defect(q[k]);
        if (d >= 0 && d <= 1) {
          labels.push_back(q[k]);
        }
      }
    }
  }
  std::ranges::sort(labels, [](S a, S b) { return a < b; });
  labels.erase(std::unique(labels.begin(), labels.end()), labels.end());
  ArrayRequire(std::in_range<int>(labels.size()), ArrayErrorCode::kOverflow);
  State selected;
  selected.allocate(as<int>(labels.size()));
  std::ranges::copy(labels, selected.quanta);
  auto value = State::tensor_product(left, right, selected);
  return std::allocate_shared<State>(
      std::pmr::polymorphic_allocator<State>(&resource), std::move(value));
}

template <class S, LapackScalar T>
class DMRGResponseBigSite {
 public:
  using State = block2::StateInfo<S>;
  using MPO = block2::MPO<S, T>;
  using Basis = std::vector<std::shared_ptr<State>>;

  DMRGResponseBigSite(const Basis& ordinary, std::size_t spectators, bool core,
                      PmrResource& resource)
      : basis_(ordinary), projections_(&resource), core_(core) {
    ArrayRequire(spectators > 0 && spectators < ordinary.size(),
                 ArrayErrorCode::kLayout);
    projections_.reserve(spectators - 1);
    for (auto i = 1UZ; i < spectators; ++i) {
      const auto a = core ? 0UZ : basis_.size() - 2;
      auto projection =
          DMRGEndpointBasis(*basis_[a], *basis_[a + 1], core, resource);
      projections_.push_back(projection);
      basis_[a] = std::move(projection);
      basis_.erase(basis_.begin() + as<std::ptrdiff_t>(a + 1));
    }
  }

  const Basis& BasisStates() const noexcept {
    return basis_;
  }

  std::shared_ptr<MPO> Fuse(std::shared_ptr<MPO> op, Basis basis,
                            std::string_view tag, PmrResource& resource,
                            bool csr = false) const {
    using Fused = block2::FusedMPO<S, T>;
    for (auto i = 0UZ; i < projections_.size(); ++i) {
      const auto a = core_ ? 0UZ : basis.size() - 2;
      ArrayRequire(std::in_range<std::uint16_t>(a + 1),
                   ArrayErrorCode::kOverflow);
      const auto& projection = projections_[i];
      bool padded = false;
      if (!core_) {
        op->load_right_operators(as<int>(a));
        padded = op->right_operator_names[a]->m == 1;
        op->unload_right_operators(as<int>(a));
        if (padded) {
          ResizeRightCut(*op, as<int>(a), true, resource);
        }
      }
      op = std::allocate_shared<Fused>(
          std::pmr::polymorphic_allocator<Fused>(&resource), op, basis,
          as<std::uint16_t>(a), as<std::uint16_t>(a + 1), projection,
          std::string(tag) + "-fused-" + std::to_string(i));
      if (padded) {
        ResizeRightCut(*op, as<int>(a), false, resource);
      }
      basis[a] = projection;
      basis.erase(basis.begin() + as<std::ptrdiff_t>(a + 1));
    }
    if (csr && !projections_.empty()) {
      PackEndpoint(*op, resource);
    }
    return op;
  }

  // Filter by the spectator occupation in the FCI bond basis, then use the
  // full local basis for the operator and source tensors.
  std::shared_ptr<block2::MPSInfo<S>> ResponseInfo(
      S vacuum, S target, std::string_view tag, PmrResource& resource) const {
    using Info = block2::MPSInfo<S>;
    auto q_basis = basis_;
    const auto site = core_ ? 0UZ : q_basis.size() - 1;
    const auto& b = *basis_[site];
    const int ref = b.quanta[core_ ? b.n - 1 : 0].n();
    const int response = core_ ? ref - 1 : ref + 1;
    auto kept = std::allocate_shared<State>(
        std::pmr::polymorphic_allocator<State>(&resource));
    auto size = 0;
    for (int k = 0; k < b.n; ++k) {
      size += b.quanta[k].n() == response;
    }
    ArrayRequire(size > 0, ArrayErrorCode::kLayout);
    kept->allocate(size);
    auto selected = 0;
    for (int k = 0; k < b.n; ++k) {
      if (b.quanta[k].n() == response) {
        kept->quanta[selected] = b.quanta[k];
        kept->n_states[selected++] = b.n_states[k];
      }
    }
    kept->collect();
    q_basis[site] = std::move(kept);
    auto result = std::allocate_shared<Info>(
        std::pmr::polymorphic_allocator<Info>(&resource),
        as<int>(basis_.size()), vacuum, target, std::move(q_basis));
    result->tag.assign(tag);
    result->basis[site] = basis_[site];
    return result;
  }

 private:
  void PackEndpoint(MPO& op, PmrResource& resource) const {
    using Matrix = block2::CSRSparseMatrix<S, T>;
    using Operator = block2::CSROperatorFunctions<S, T>;
    using Tensor = block2::TensorFunctions<S, T>;
    const int site = core_ ? 0 : op.n_sites - 1;
    op.load_tensor(site);
    for (auto& [symbol, matrix] : op.tensors[site]->ops) {
      (void)symbol;
      ArrayRequire(matrix->get_type() == block2::SparseMatrixTypes::Normal,
                   ArrayErrorCode::kLayout);
      auto sparse = std::allocate_shared<Matrix>(
          std::pmr::polymorphic_allocator<Matrix>(&resource));
      sparse->initialize(matrix->info);
      sparse->factor = matrix->factor;
      for (int i = 0; i < matrix->info->n; ++i) {
        sparse->csr_data[i]->from_dense((*matrix)[i], 0.);
      }
      matrix = std::move(sparse);
    }
    op.save_tensor(site);
    op.unload_tensor(site);
    auto functions = std::allocate_shared<Operator>(
        std::pmr::polymorphic_allocator<Operator>(&resource), op.tf->opf->cg);
    // These CSR rotations execute immediately. A tasked dense GEMM
    // precompute can pass placeholder buffers to the sparse operation.
    functions->seq->mode = block2::SeqTypes::None;
    op.tf = std::allocate_shared<Tensor>(
        std::pmr::polymorphic_allocator<Tensor>(&resource), functions);
    op.sparse_form[site] = 'S';
  }

  static void ResizeRightCut(MPO& op, int cut, bool pad,
                             PmrResource& resource) {
    // FusedMPO interprets a 1-by-1 product as a left endpoint. At a
    // non-leading cut with one incoming operator, add a zero virtual row
    // so it uses the corresponding right-environment labels.
    op.load_right_operators(cut);
    auto& right_names = op.right_operator_names[cut];
    const int width = pad ? 2 : 1;
    using Row = block2::SymbolicRowVector<S>;
    using Col = block2::SymbolicColumnVector<S>;
    using Mat = block2::SymbolicMatrix<S>;
    const auto make = [&]<class U>(std::in_place_type_t<U>, auto&&... args) {
      return std::allocate_shared<U>(
          std::pmr::polymorphic_allocator<U>(&resource),
          std::forward<decltype(args)>(args)...);
    };
    using Op = block2::OpElement<S, T>;
    const auto extra = [&](const auto& names, block2::OpNames name) {
      const auto& original = static_cast<const Op&>(*names->data[0]);
      return make(std::in_place_type<Op>, name,
                  block2::SiteIndex(std::numeric_limits<std::uint16_t>::max(),
                                    as<std::uint16_t>(cut)),
                  original.q_label);
    };
    auto names = make(std::in_place_type<Col>, width);
    names->data[0] = right_names->data[0];
    if (pad) {
      names->data[1] = extra(right_names, block2::OpNames::XR);
    }
    right_names = std::move(names);
    op.save_right_operators(cut);
    op.unload_right_operators(cut);

    op.load_left_operators(cut - 1);
    auto& left_names = op.left_operator_names[cut - 1];
    auto extended = make(std::in_place_type<Row>, width);
    extended->data[0] = left_names->data[0];
    if (pad) {
      extended->data[1] = extra(left_names, block2::OpNames::XL);
    }
    left_names = std::move(extended);
    op.save_left_operators(cut - 1);
    op.unload_left_operators(cut - 1);

    op.load_tensor(cut - 1);
    auto& before = *op.tensors[cut - 1];
    if (cut == 1) {
      auto row = make(std::in_place_type<Row>, width);
      row->data[0] = before.lmat->data[0];
      before.lmat = std::move(row);
    } else {
      auto matrix =
          make(std::in_place_type<Mat>, static_cast<const Mat&>(*before.lmat));
      matrix->n = width;
      before.lmat = std::move(matrix);
    }
    before.rmat = before.lmat;
    op.save_tensor(cut - 1);
    op.unload_tensor(cut - 1);

    op.load_tensor(cut);
    auto& after = *op.tensors[cut];
    if (pad) {
      auto matrix =
          make(std::in_place_type<Mat>, static_cast<const Mat&>(*after.lmat));
      matrix->m = width;
      after.rmat = after.lmat = std::move(matrix);
    } else {
      auto column = make(std::in_place_type<Col>, width);
      column->data[0] = after.lmat->data[0];
      after.ops.erase(block2::abs_value(after.lmat->data[1]));
      after.rmat = after.lmat = std::move(column);
    }
    op.save_tensor(cut);
    op.unload_tensor(cut);
  }

  Basis basis_;
  std::pmr::vector<std::shared_ptr<State>> projections_;
  bool core_;
};

}  // namespace autoqc
#endif
#endif  // AUTOQC_CI_DMRG_BIG_SITE_HPP
