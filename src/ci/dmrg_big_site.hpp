#ifndef AUTOQC_CI_DMRG_BIG_SITE_HPP
#define AUTOQC_CI_DMRG_BIG_SITE_HPP

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2 && defined(_USE_BIG_SITE)
#include <algorithm>
#include <array>
#include <block2.hpp>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <map>
#include <memory>
#include <memory_resource>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"

namespace autoqc {

// Defects are additive and nonnegative. Trimming each fused bra and ket at
// the same defect bound keeps the matrix elements of every complete word.
// StateInfo couples SU2 labels before the trim, including both spin channels
// when two singly occupied spatial orbitals are present.
template <class S>
auto DMRGEndpointBasis(const block2::StateInfo<S>& left,
                       const block2::StateInfo<S>& right, bool core,
                       PmrResource& resource, int max_defects = 1) {
  using State = block2::StateInfo<S>;
  ArrayRequire(
      left.n > 0 && right.n > 0 && max_defects >= 0 && max_defects <= 2,
      ArrayErrorCode::kLayout);
  const S l0 = left.quanta[core ? left.n - 1 : 0];
  const S r0 = right.quanta[core ? right.n - 1 : 0];
  const int parent = l0.n() + r0.n();
  const auto defect = [&](S q) {
    return core ? parent - q.n() : q.n() - parent;
  };
  std::pmr::map<S, std::size_t> counts(&resource);
  for (int l = 0; l < left.n; ++l) {
    for (int r = 0; r < right.n; ++r) {
      const auto q = left.quanta[l] + right.quanta[r];
      for (int k = 0; k < q.count(); ++k) {
        const auto d = defect(q[k]);
        if (d >= 0 && d <= max_defects) {
          auto& count = counts[q[k]];
          count = ArraySizeAdd(
              count, ArrayMultiply(left.n_states[l], right.n_states[r]));
        }
      }
    }
  }
  ArrayRequire(std::in_range<int>(counts.size()), ArrayErrorCode::kOverflow);
  auto value = std::allocate_shared<State>(
      std::pmr::polymorphic_allocator<State>(&resource));
  value->allocate(as<int>(counts.size()));
  auto total = 0UZ;
  int at = 0;
  for (const auto& [label, count] : counts) {
    ArrayRequire(std::in_range<block2::ubond_t>(count),
                 ArrayErrorCode::kOverflow);
    value->quanta[at] = label;
    value->n_states[at++] = as<block2::ubond_t>(count);
    total = ArraySizeAdd(total, count);
  }
  ArrayRequire(std::in_range<block2::total_bond_t>(total),
               ArrayErrorCode::kOverflow);
  value->n_states_total = as<block2::total_bond_t>(total);
  return value;
}

template <class S, LapackScalar T>
class DMRGResponseBigSite {
 public:
  using State = block2::StateInfo<S>;
  using MPO = block2::MPO<S, T>;
  using Basis = std::vector<std::shared_ptr<State>>;

  DMRGResponseBigSite(const Basis& ordinary, std::size_t spectators, bool core,
                      PmrResource& resource, int max_defects = 1)
      : basis_(ordinary), projections_(&resource), core_(core) {
    ArrayRequire(spectators > 0 && spectators < ordinary.size(),
                 ArrayErrorCode::kLayout);
    projections_.reserve(spectators - 1);
    for (auto i = 1UZ; i < spectators; ++i) {
      const auto a = core ? 0UZ : basis_.size() - 2;
      auto projection = DMRGEndpointBasis(*basis_[a], *basis_[a + 1], core,
                                          resource, max_defects);
      projections_.push_back(projection);
      basis_[a] = std::move(projection);
      basis_.erase(basis_.begin() + as<std::ptrdiff_t>(a + 1));
    }
  }

  const Basis& BasisStates() const noexcept {
    return basis_;
  }

  auto FusionBases() const noexcept {
    return std::span(projections_);
  }

  std::shared_ptr<MPO> Fuse(
      std::shared_ptr<MPO> op, Basis basis, std::string_view tag,
      PmrResource& resource, bool csr = false,
      std::size_t dense_limit = std::numeric_limits<std::size_t>::max()) const {
    using Fused = block2::FusedMPO<S, T>;
    for (auto i = 0UZ; i < projections_.size(); ++i) {
      const auto a = core_ ? 0UZ : basis.size() - 2;
      ArrayRequire(std::in_range<std::uint16_t>(a + 1),
                   ArrayErrorCode::kOverflow);
      const auto& projection = projections_[i];
      if (dense_limit != std::numeric_limits<std::size_t>::max()) {
        const auto site = as<int>(core_ ? a + 1 : a);
        if (core_) {
          op->load_left_operators(site);
        } else {
          op->load_right_operators(site);
        }
        const auto width = core_ ? op->left_operator_names[site]->n
                                 : op->right_operator_names[site]->m;
        if (core_) {
          op->unload_left_operators(site);
        } else {
          op->unload_right_operators(site);
        }
        const auto extent = as<std::size_t>(projection->n_states_total);
        const auto bytes =
            ArrayMultiply(ArrayMultiply(extent, extent),
                          ArrayMultiply(as<std::size_t>(width), sizeof(T)));
        // Allow the previous dense tensor and conversion to overlap with
        // the new one. This is a payload bound, separate from MPO metadata.
        ArrayRequire(bytes <= dense_limit / 4, ArrayErrorCode::kWorkspace);
      }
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
    if (csr) {
      Pack(*op, resource);
    }
    return op;
  }

  void Pack(MPO& op, PmrResource& resource) const {
    if (!projections_.empty()) {
      PackEndpoint(op, resource);
    }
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

template <class S, LapackScalar T>
class DMRGTwoEndpointBigSite {
 public:
  using Site = DMRGResponseBigSite<S, T>;
  using Basis = typename Site::Basis;
  using MPO = typename Site::MPO;

  DMRGTwoEndpointBigSite(const Basis& ordinary, std::size_t inactive,
                         std::size_t external, PmrResource& resource)
      : ordinary_(ordinary),
        inactive_sites_(std::min(1UZ, inactive)),
        external_sites_(std::min(1UZ, external)) {
    ArrayRequire(ArraySizeAdd(inactive, external) < ordinary.size(),
                 ArrayErrorCode::kShape);
    if (inactive > 1) {
      left_.emplace(ordinary_, inactive, true, resource, 2);
    }
    if (external > 1) {
      right_.emplace(BeforeRight(), external, false, resource, 2);
    }
  }

  const Basis& BasisStates() const noexcept {
    return right_ ? right_->BasisStates() : BeforeRight();
  }
  const Basis& BeforeRight() const noexcept {
    return left_ ? left_->BasisStates() : ordinary_;
  }
  const std::optional<Site>& Left() const noexcept {
    return left_;
  }
  const std::optional<Site>& Right() const noexcept {
    return right_;
  }
  std::size_t InactiveSites() const noexcept {
    return inactive_sites_;
  }
  std::size_t ExternalSites() const noexcept {
    return external_sites_;
  }

  std::shared_ptr<MPO> Fuse(std::shared_ptr<MPO> op, std::string_view tag,
                            PmrResource& resource, std::size_t dense_limit,
                            bool csr) const {
    if (left_) {
      op = left_->Fuse(std::move(op), ordinary_, std::string(tag) + "-left",
                       resource, false, dense_limit);
    }
    if (right_) {
      op = right_->Fuse(std::move(op), BeforeRight(),
                        std::string(tag) + "-right", resource, false,
                        dense_limit);
    }
    if (csr) {
      if (left_) {
        left_->Pack(*op, resource);
      }
      if (right_) {
        right_->Pack(*op, resource);
      }
    }
    return op;
  }

 private:
  const Basis& ordinary_;
  std::size_t inactive_sites_;
  std::size_t external_sites_;
  std::optional<Site> left_, right_;
};

struct DMRGSU2AuditComponent {
  int sector = 0;
  std::size_t slot = 0;
  double coefficient = 0.;
};

struct DMRGSU2AuditRow {
  std::array<DMRGSU2AuditComponent, 2> components{};
  std::size_t size = 0;

  std::span<const DMRGSU2AuditComponent> Terms() const noexcept {
    return std::span(components).first(size);
  }
};

// Local product-frame basis of the independently fused SZ MPO. Compose the
// spin couplings in the same order as the native endpoint tensor products.
// A two-defect magnetic determinant has at most two reduced components.
inline auto DMRGSU2EndpointAudit(
    const DMRGResponseBigSite<block2::SU2, double>::Basis& ordinary_su2,
    const DMRGResponseBigSite<block2::SZ, double>::Basis& ordinary_sz,
    const DMRGResponseBigSite<block2::SU2, double>& su2_site,
    const DMRGResponseBigSite<block2::SZ, double>& sz_site, bool core,
    const block2::CG<block2::SU2>& cg, PmrResource& resource) {
  using SU2 = block2::SU2;
  using SZ = block2::SZ;
  const auto spin = su2_site.FusionBases();
  const auto magnetic = sz_site.FusionBases();
  const auto n = ordinary_su2.size();
  ArrayRequire(n == ordinary_sz.size() && spin.size() == magnetic.size() &&
                   spin.size() < n,
               ArrayErrorCode::kShape);
  const auto primitive = [&](std::size_t site) {
    const auto& u = *ordinary_su2[site];
    const auto& z = *ordinary_sz[site];
    std::pmr::vector<DMRGSU2AuditRow> rows(&resource);
    rows.reserve(z.n_states_total);
    for (int k = 0; k < z.n; ++k) {
      const auto q = z.quanta[k];
      const auto j = u.find_state(SU2(q.n(), std::abs(q.twos()), q.pg()));
      ArrayRequire(j >= 0 && z.n_states[k] == 1 && u.n_states[j] == 1,
                   ArrayErrorCode::kLayout);
      rows.push_back({{{{j, 0, 1.}, {}}}, 1});
    }
    return rows;
  };
  const auto offsets = [&](const block2::StateInfo<SZ>& basis) {
    std::pmr::vector<std::size_t> result(&resource);
    result.reserve(as<std::size_t>(basis.n) + 1);
    result.push_back(0);
    for (int i = 0; i < basis.n; ++i) {
      result.push_back(ArraySizeAdd(result.back(), basis.n_states[i]));
    }
    return result;
  };
  const auto first = core ? 0UZ : n - 1;
  auto rows = primitive(first);
  const auto* u_prev = ordinary_su2[first].get();
  const auto* z_prev = ordinary_sz[first].get();
  for (auto step = 0UZ; step < spin.size(); ++step) {
    const auto next = core ? step + 1 : n - 2 - step;
    const auto& u_leaf = *ordinary_su2[next];
    const auto& z_leaf = *ordinary_sz[next];
    const auto& ul = core ? *u_prev : u_leaf;
    const auto& ur = core ? u_leaf : *u_prev;
    const auto& zl = core ? *z_prev : z_leaf;
    const auto& zr = core ? z_leaf : *z_prev;
    const auto& u = *spin[step];
    const auto& z = *magnetic[step];
    const auto uc = block2::StateInfo<SU2>::get_connection_info(ul, ur, u);
    const auto zc = block2::StateInfo<SZ>::get_connection_info(zl, zr, z);
    std::pmr::map<std::tuple<int, int, int>, std::size_t> product(&resource);
    for (int k = 0; k < u.n; ++k) {
      auto at = 0UZ;
      for (auto c = uc->acc_n_states[k]; c < uc->acc_n_states[k + 1]; ++c) {
        const auto [l, r] = uc->ij_indices[c];
        product.emplace(std::tuple{k, as<int>(l), as<int>(r)}, at);
        at = ArraySizeAdd(at, ArrayMultiply(ul.n_states[l], ur.n_states[r]));
      }
      ArrayRequire(at == u.n_states[k], ArrayErrorCode::kLayout);
    }
    const auto leaf = primitive(next);
    const auto& lm = core ? rows : leaf;
    const auto& rm = core ? leaf : rows;
    const auto lo = offsets(zl);
    const auto ro = offsets(zr);
    const auto zo = offsets(z);
    std::pmr::vector<DMRGSU2AuditRow> combined(&resource);
    combined.resize(zo.back());
    for (int k = 0; k < z.n; ++k) {
      auto at = zo[k];
      for (auto c = zc->acc_n_states[k]; c < zc->acc_n_states[k + 1]; ++c) {
        const auto [l, r] = zc->ij_indices[c];
        for (auto x = lo[l]; x < lo[l + 1]; ++x) {
          for (auto y = ro[r]; y < ro[r + 1]; ++y) {
            auto& row = combined[at++];
            for (const auto& left : lm[x].Terms()) {
              const auto ql = ul.quanta[left.sector];
              for (const auto& right : rm[y].Terms()) {
                const auto qr = ur.quanta[right.sector];
                const auto range = ql + qr;
                for (int j = 0; j < range.count(); ++j) {
                  const auto q = range[j];
                  if (std::abs(z.quanta[k].twos()) > q.twos()) {
                    continue;
                  }
                  const double scale = as<double>(
                      cg.cg(ql.twos(), qr.twos(), q.twos(), zl.quanta[l].twos(),
                            zr.quanta[r].twos(), z.quanta[k].twos()));
                  if (scale == 0.) {
                    continue;
                  }
                  const int sector = u.find_state(q);
                  ArrayRequire(sector >= 0 && row.size < row.components.size(),
                               ArrayErrorCode::kLayout);
                  const auto base =
                      product.at({sector, left.sector, right.sector});
                  row.components[row.size++] = {
                      sector,
                      base + left.slot * ur.n_states[right.sector] + right.slot,
                      scale * left.coefficient * right.coefficient};
                }
              }
            }
            ArrayRequire(row.size > 0, ArrayErrorCode::kLayout);
          }
        }
      }
      ArrayRequire(at == zo[k + 1], ArrayErrorCode::kLayout);
    }
    rows = std::move(combined);
    u_prev = &u;
    z_prev = &z;
  }
  return rows;
}

class DMRGSU2EndpointRows {
 public:
  explicit DMRGSU2EndpointRows(PmrResource& resource)
      : left_(&resource), right_(&resource) {}

  void Build(const DMRGTwoEndpointBigSite<block2::SU2, double>& spin,
             const DMRGTwoEndpointBigSite<block2::SZ, double>& magnetic,
             const DMRGResponseBigSite<block2::SU2, double>::Basis& su2,
             const DMRGResponseBigSite<block2::SZ, double>::Basis& sz,
             const block2::CG<block2::SU2>& cg, PmrResource& resource) {
    ArrayRequire(spin.Left().has_value() == magnetic.Left().has_value() &&
                     spin.Right().has_value() == magnetic.Right().has_value(),
                 ArrayErrorCode::kLayout);
    if (spin.Left()) {
      left_ = DMRGSU2EndpointAudit(su2, sz, *spin.Left(), *magnetic.Left(),
                                   true, cg, resource);
    }
    if (spin.Right()) {
      right_ = DMRGSU2EndpointAudit(spin.BeforeRight(), magnetic.BeforeRight(),
                                    *spin.Right(), *magnetic.Right(), false, cg,
                                    resource);
    }
    sites_ = spin.BasisStates().size();
  }

  std::span<const DMRGSU2AuditRow> operator()(std::size_t site) const noexcept {
    if (site == 0) {
      return left_;
    }
    if (site + 1 == sites_) {
      return right_;
    }
    return {};
  }

 private:
  std::pmr::vector<DMRGSU2AuditRow> left_, right_;
  std::size_t sites_ = 0;
};

}  // namespace autoqc
#endif
#endif  // AUTOQC_CI_DMRG_BIG_SITE_HPP
