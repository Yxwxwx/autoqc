#ifndef AUTOQC_CI_BINSIM_HPP
#define AUTOQC_CI_BINSIM_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>

#include "ci/abelian_space.hpp"
#include "ci/integrals.hpp"
#include "ci/space.hpp"
#include "ci/spatial_space.hpp"
#include "mol/mole_builder.hpp"
#include "utils/allocator.hpp"
#include "utils/blas.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/lapack.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/solver.hpp"
#include "utils/threading.hpp"

namespace autoqc {

struct CIBinSimOptions {
  int threads = 1;
  std::size_t window = 256, roots = 3;
};

template <class Group>
concept CIBinSimGroup =
    CIHasAbelianIrreps<Group>() && (!requires { Group::kDoubleGroup; }) &&
    !CIHasComplexIrreps<Group>();

// Real, common-orbital specialization of the shared spin-string factors of
// Li et al., arXiv:2612.32130. Rows and columns are the spatial STP addresses.
// Numerical data are owned. Each application exclusively borrows the panels.
template <CIBinSimGroup Group>
class CIBinSimOperator {
  using H = CISpatialHamiltonianView<double>;
  using Space = CISpatialDeterminantSpace<Group>;
  using Word = CIDeterminantSpace::Word;
  using Irrep = std::uint16_t;
  using Index = std::uint32_t;
  static constexpr auto kGroups = Group::kIrrepCount;
  static constexpr auto kIdentity = Group::kIdentity;
  static constexpr auto kMaxIndex = std::numeric_limits<Index>::max();
  static constexpr auto kProduct = CIAbelianDeterminantSpace<Group>::Product;
  using Pair = std::array<Index, 2>;
  // For a hop the low bit carries fermion parity. For a double this is
  // already the address of the signed quartet coefficient.
  struct Edge {
    Index row, key;
    // Grouped transfers have short, irregular beta runs. Encode their panel
    // slots modulo 2^32, subtracting the origin before decoding. The active
    // window fits in 31 bits. In C1 keep the long per-string runs intact.
    static constexpr Index Origin(std::size_t row, std::size_t channels) {
      return kGroups == 1 ? 0U : as<Index>(row) * as<Index>(channels) * 2U;
    }
    constexpr Index Channel(std::size_t first, std::size_t channels) const {
      return (key - Origin(first, channels)) >> 1;
    }
    double Sign() const {
      constexpr std::array values{1., -1.};
      return values[key & 1U];
    }
  };
  static_assert(kGroups == 1 || Edge{0, 5}.Channel(kMaxIndex, 2) == 4);
  struct Row {
    std::array<std::size_t, kGroups> hops;
    std::size_t doubles;
  };
  struct Channels {
    std::size_t first = 0, count = 0, offset = 0;
  };
  struct Axis {
    std::array<std::size_t, kGroups + 1> first{};
    Buffer<Word> bits;
    Buffer<Row> rows;
    Buffer<Edge> singles, doubles;
    Buffer<double> energy, field, one;
    std::size_t Count(Irrep g) const {
      return first[g + 1] - first[g];
    }
    std::span<const Edge> Hops(std::size_t row, Irrep t,
                               std::size_t count = 1) const {
      const auto* r = rows.Data() + row;
      return singles.Span().subspan(r[0].hops[t],
                                    r[count].hops[t] - r[0].hops[t]);
    }
    std::size_t SingleOffset(std::size_t row) const {
      return rows.Data()[row].hops[kIdentity] - rows.Data()[0].hops[kIdentity];
    }
    std::span<const Edge> Doubles(std::size_t row) const {
      const auto* r = rows.Data() + row;
      return doubles.Span().subspan(r[0].doubles, r[1].doubles - r[0].doubles);
    }
    const double* Field(std::size_t p) const {
      return field.Data() + p * first.back();
    }
  };

 public:
  CIBinSimOperator(const H& h, CISpatialSectorSelection sector,
                   CIBinSimOptions options, const Mole& molecule,
                   std::size_t limit)
      : CIBinSimOperator(h, sector, options, molecule.GetAllocator(), limit) {
    owner_ = molecule.ResourceOwner();
    ArrayRequire(as<bool>(owner_), ArrayErrorCode::kLayout);
  }

  // Prepared CI can supply its own bounded allocator. The caller retains it.
  CIBinSimOperator(const H& h, CISpatialSectorSelection sector,
                   CIBinSimOptions options, Allocator allocator,
                   std::size_t limit)
      : budget_(allocator, limit),
        n_(h.AlphaModes()),
        words_(CIDeterminantSpace::Words(n_)),
        options_(options) {
    ArrayRequire(options.threads > 0 && options.window && options.roots,
                 ArrayErrorCode::kLayout);
    Validate(h);
    const auto na = sector.alpha_electrons;
    ArrayRequire(na <= n_ && na <= h.electrons && h.electrons - na <= n_,
                 ArrayErrorCode::kLayout);
    occupied_ = {na, h.electrons - na};
    const auto& id = h.orbitals[0];
    CheckSector(sector, id.frozen_columns.size());
    labels_ = Copy(sector.symmetry.active_labels);
    frozen_ = Copy(sector.symmetry.frozen_labels);
    columns_ = Copy(id.columns);
    core_columns_ = Copy(id.frozen_columns);
    identity_ = id;
    identity_.columns = columns_.Span();
    identity_.frozen_columns = core_columns_.Span();
    {
      // The temporary address tables are released before the diagonal is
      // allocated. Test its lower bound before enumerating any transitions.
      const auto room = budget_.AvailableBytes();
      Space space({n_, n_}, occupied_, labels_.Span(), budget_);
      const auto dimension = space.Dimension(active_);
      ArrayRequire(ArrayMultiply(dimension, sizeof(double)) <= room,
                   ArrayErrorCode::kWorkspace);
      if (dimension) {
        PreparePairs();
        for (auto spin = 0UZ; spin < Axes(); ++spin) {
          PrepareAxis(space, spin);
        }
        for (Irrep g = 0; g < kGroups; ++g) {
          const auto extent =
              ArrayMultiply(Alpha().Count(g), Beta().Count(Partner(g)));
          offsets_[g + 1] = ArraySizeAdd(offsets_[g], extent);
        }
      }
      ArrayRequire(offsets_.back() == dimension, ArrayErrorCode::kLayout);
    }
    diagonal_ = Allocate<double>(offsets_.back());
    PlanPanels();
    Update(h);
  }

  std::size_t Dimension() const {
    return diagonal_.Size();
  }
  // Bytes includes WorkspaceBytes. PeakBytes also observes temporary addressing
  // tables.
  std::size_t Bytes() const {
    return budget_.Stats().live_bytes;
  }
  std::size_t PeakBytes() const {
    return budget_.Stats().peak_bytes;
  }
  std::size_t WorkspaceBytes() const {
    return scratch_.Size() * sizeof(double);
  }
  int Threads() const {
    return threads_;
  }
  std::size_t SingleEdges() const {
    return axes_[0].singles.Size() + axes_[1].singles.Size();
  }
  std::size_t DoubleEdges() const {
    return axes_[0].doubles.Size() + axes_[1].doubles.Size();
  }
  Irrep ActiveIrrep() const {
    return active_;
  }
  CIActiveSpaceIdentity Identity() const& {
    return identity_;
  }
  CIActiveSpaceIdentity Identity() const&& = delete;
  std::shared_ptr<const MoleOwner> ResourceOwner() const {
    return owner_;
  }
  std::size_t AvailableBytes() const {
    return budget_.AvailableBytes();
  }
  std::span<const double> Diagonal() const& {
    return diagonal_.Span();
  }
  std::span<const double> Diagonal() const&& = delete;

  // Unspecified labels keep the prepared sector. Validate before replacing
  // any coefficient, including entries which used to be zero.
  void Refresh(const H& h) {
    const auto& id = h.orbitals[0];
    ArrayRequire(
        h.AlphaModes() == n_ && h.electrons == occupied_[0] + occupied_[1] &&
            id.frame == identity_.frame &&
            id.molecule_state == identity_.molecule_state &&
            std::ranges::equal(id.columns, columns_.Span()) &&
            std::ranges::equal(id.frozen_columns, core_columns_.Span()),
        ArrayErrorCode::kLayout);
    Validate(h);
    Update(h);
  }
  void Refresh(const H& h, CISpatialSectorSelection sector) {
    ArrayRequire(
        sector.alpha_electrons == occupied_[0] &&
            sector.symmetry.total_irrep == total_ &&
            std::ranges::equal(sector.symmetry.active_labels, labels_.Span()) &&
            std::ranges::equal(sector.symmetry.frozen_labels, frozen_.Span()),
        ArrayErrorCode::kLayout);
    Refresh(h);
  }
  void DiagonalInto(NDArray<double, 1> out) const {
    ArrayRequire(out.Size() == Dimension(), ArrayErrorCode::kShape);
    CheckOutput(out);
    CopyInto(NDArray<const double, 1>(diagonal_.Span(), {Dimension()}), out);
  }
  void operator()(NDArray<const double, 1> x, NDArray<double, 1> y) {
    ApplyBlock({x.Storage(),
                {x.Size(), 1},
                {x.strides()[0], 0},
                x.Origin(),
                x.IsConjugated()},
               {y.Storage(), {y.Size(), 1}, {y.strides()[0], 0}, y.Origin()});
  }

 private:
  template <class T>
  Buffer<T> Allocate(std::size_t count) {
    ArrayRequire(ArrayMultiply(count, sizeof(T)) <= budget_.AvailableBytes(),
                 ArrayErrorCode::kWorkspace);
    return AllocateSolverBuffer<T>(budget_.GetAllocator(), count);
  }
  template <class T>
  Buffer<T> Copy(std::span<const T> values) {
    auto out = Allocate<T>(values.size());
    std::ranges::copy(values, out.Data());
    return out;
  }
  template <class Output, class... Inputs>
  void CheckOutput(const Output& y, const Inputs&... x) const {
    ArrayCheckOutput(y, x...);
    ArrayCheckScratch(diagonal_.Span(), y);
    ArrayCheckScratch(columns_.Span(), y);
    ArrayCheckScratch(core_columns_.Span(), y);
  }

  static bool CommonOrbitals(const H& h) {
    const auto& a = h.orbitals[0];
    const auto& b = h.orbitals[1];
    // A common set of coefficient IDs alone cannot prove that unrestricted
    // one-body or ERI blocks are equal. Require the same borrowed views.
    const auto common = [](const auto& x, const auto& y) {
      return x.data() == y.data() && std::ranges::equal(x.shape(), y.shape()) &&
             std::ranges::equal(x.strides(), y.strides());
    };
    return a.frame == b.frame && a.frame.layout == AOFrameLayout::kNative &&
           a.frame.small_component_scale == 1. &&
           (a.frame.representation == AoRepresentation::kSpherical ||
            a.frame.representation == AoRepresentation::kCartesian) &&
           a.hamiltonian == b.hamiltonian && a.orbitals == b.orbitals &&
           a.projection == CIProjection::kNone &&
           b.projection == a.projection && !a.channel && !b.channel &&
           a.molecule_state == b.molecule_state &&
           std::ranges::equal(a.columns, b.columns) &&
           std::ranges::equal(a.frozen_columns, b.frozen_columns) &&
           common(h.one_body[0], h.one_body[1]) &&
           common(h.mixed_spin, h.same_spin[0]) &&
           common(h.mixed_spin, h.same_spin[1]);
  }
  static void Validate(const H& h) {
    ArrayRequire(CommonOrbitals(h), ArrayErrorCode::kLayout);
    CIHamiltonianView<double>{
        h.orbitals[0], h.one_body[0], h.mixed_spin,
        h.electrons,   h.core_energy, CIOrbitalLayout::kInterleavedSpatial}
        .Validate();
  }
  static bool SharedLabels(std::span<const Irrep> ids) {
    return ids.size() % 2 == 0 && std::ranges::equal(ids.first(ids.size() / 2),
                                                     ids.last(ids.size() / 2));
  }
  // Check only after general integral and sector validation. Independent
  // orbital frames and simultaneous pair reversal use directed factors.
  static bool CanShareHops(const H& h, CISTPSectorSelection selection) {
    if (!CommonOrbitals(h) || !SharedLabels(selection.active_labels) ||
        !SharedLabels(selection.frozen_labels)) {
      return false;
    }
    const auto n = h.AlphaModes();
    const auto& g = h.mixed_spin;
    for (auto p = 0UZ; p < n; ++p) {
      for (auto q = 0UZ; q < p; ++q) {
        for (auto r = 0UZ; r < n; ++r) {
          for (auto s = 0UZ; s < n; ++s) {
            if (!CIHamiltonianView<double>::Equal(g.At({p, q, r, s}),
                                                  g.At({q, p, r, s}))) {
              return false;
            }
          }
        }
      }
    }
    return true;
  }
  void CheckSector(CISpatialSectorSelection sector, std::size_t nf) {
    const auto sel = sector.symmetry;
    total_ = sel.total_irrep;
    ArrayRequire(total_ < kGroups, ArrayErrorCode::kLayout);
    auto frozen = kIdentity;
    if constexpr (kGroups == 1) {
      ArrayRequire(sel.active_labels.empty() && sel.frozen_labels.empty(),
                   ArrayErrorCode::kLayout);
    } else {
      const auto valid = [](std::span<const Irrep> ids, std::size_t n) {
        return ids.size() == ArrayMultiply(n, 2) &&
               std::ranges::all_of(ids, [](auto g) { return g < kGroups; }) &&
               SharedLabels(ids);
      };
      ArrayRequire(valid(sel.active_labels, n_) && valid(sel.frozen_labels, nf),
                   ArrayErrorCode::kLayout);
      for (auto g : sel.frozen_labels) {
        frozen = kProduct(frozen, g);
      }
    }
    active_ = Space::Partner(total_, frozen);
  }
  Irrep Partner(Irrep g) const {
    return Space::Partner(active_, g);
  }
  Irrep Shift(std::size_t p, std::size_t q) const {
    if constexpr (kGroups == 1) {
      return kIdentity;
    }
    return kProduct(labels_.Data()[p], Group::Dual(labels_.Data()[q]));
  }
  auto Axes() const {
    return occupied_[0] == occupied_[1] ? 1UZ : 2UZ;
  }
  const Axis& Alpha() const {
    return axes_[0];
  }
  const Axis& Beta() const {
    return axes_[Axes() - 1];
  }

  // Each off-diagonal unordered orbital pair belongs to one charge transfer.
  // Store the square of each channel separately, including its diagonal.
  void PreparePairs() {
    const auto count = PairCount(n_, PairKind::kAntisymmetric);
    ArrayRequire(n_ <= kMaxIndex && count <= BlasCapabilities::kIntegerLimit,
                 ArrayErrorCode::kOverflow);
    pairs_ = Allocate<Pair>(count);
    auto next = 0UZ, offset = 0UZ;
    for (Irrep t = 0; t < kGroups; ++t) {
      const auto begin = next;
      for (Index p = 0; p < n_; ++p) {
        for (Index q = p + 1; q < n_; ++q) {
          if (Shift(p, q) == t) {
            pairs_.Data()[next++] = {p, q};
          }
        }
      }
      const auto n = next - begin;
      groups_[t] = {begin, n, offset};
      offset = ArraySizeAdd(offset, ArrayMultiply(n, n));
    }
    ArrayRequire(offset <= kMaxIndex / 2, ArrayErrorCode::kOverflow);
    if (occupied_[0] && occupied_[0] < n_ && occupied_[1] &&
        occupied_[1] < n_) {
      mixed_ = Allocate<double>(offset);
    }
    if (std::ranges::any_of(occupied_,
                            [&](auto n) { return n >= 2 && n_ - n >= 2; })) {
      quartet_ = Allocate<double>(2 * offset);
    }
  }
  static bool Occupied(std::span<const Word> bits, Index p) {
    constexpr auto kBits = CIDeterminantSpace::kWordBits;
    return (bits[p / kBits] >> (p % kBits)) & 1U;
  }
  // Generate the inverse edge from the output string. Real Hermiticity
  // preserves its weight and the fermion sign.
  template <std::size_t n>
  static Edge Link(const Space& space, std::size_t spin, Irrep g,
                   std::span<Word> bits, const std::array<Index, n>& action,
                   std::size_t index, Index origin = 0) {
    int sign = 1;
    for (auto p : action) {
      sign *= CIDeterminantSpace::Phase(bits, p);
      CIDeterminantSpace::Toggle(bits, p);
    }
    const auto rank = space.RankString(spin, g, bits);
    for (auto p : action) {
      CIDeterminantSpace::Toggle(bits, p);
    }
    return {as<Index>(rank), origin + as<Index>(2 * index + (sign < 0))};
  }

  std::size_t DoubleCount(std::size_t ne) const {
    if (ne < 2 || n_ - ne < 2) {
      return 0;
    }
    // Ordered distinct pairs of the same charge. A shared endpoint leaves
    // two equal-charge orbitals and any of the other K-2 endpoints.
    auto choices = 0UZ;
    for (const auto& group : groups_) {
      choices = ArraySizeAdd(
          choices, ArrayMultiply(group.count, group.count) - group.count);
    }
    const auto overlap = ArrayMultiply(2 * (n_ - 2), groups_[kIdentity].count);
    ArrayRequire(overlap <= choices, ArrayErrorCode::kLayout);
    return ArrayMultiply(choices - overlap, CombinationCount(n_ - 4, ne - 2));
  }

  void PrepareAxis(const Space& space, std::size_t spin) {
    auto& a = axes_[spin];
    for (Irrep g = 0; g < kGroups; ++g) {
      const auto n = space.StringCount(spin, g);
      ArrayRequire(n <= kMaxIndex, ArrayErrorCode::kOverflow);
      a.first[g + 1] = ArraySizeAdd(a.first[g], n);
    }
    const auto count = a.first.back();
    const auto ne = occupied_[spin];
    // Either endpoint is occupied. Choose the other electrons outside
    // the pair. Only neutral hops need their own x2 coefficient.
    const auto per_pair =
        ne && ne < n_ ? ArrayMultiply(2, CombinationCount(n_ - 2, ne - 1)) : 0;
    std::array<std::size_t, kGroups> next{}, stop{};
    auto nh = 0UZ;
    for (Irrep t = 0; t < kGroups; ++t) {
      next[t] = nh;
      if (t == kIdentity || mixed_.Size()) {
        nh = ArraySizeAdd(nh, ArrayMultiply(groups_[t].count, per_pair));
      }
      stop[t] = nh;
    }
    a.doubles = Allocate<Edge>(DoubleCount(ne));
    a.singles = Allocate<Edge>(nh);
    a.one = Allocate<double>(stop[kIdentity] - next[kIdentity]);
    a.bits = Allocate<Word>(ArrayMultiply(count, words_));
    a.rows = Allocate<Row>(ArraySizeAdd(count, 1));
    auto nd = 0UZ;
    for (Irrep g = 0; g < kGroups; ++g) {
      for (auto i = a.first[g]; i < a.first[g + 1]; ++i) {
        auto bits = a.bits.Span().subspan(i * words_, words_);
        space.UnrankStringInto(spin, g, i - a.first[g], bits);
        a.rows.Data()[i] = {next, nd};
        for (Irrep t = 0; t < kGroups; ++t) {
          const auto& group = groups_[t];
          for (auto u = 0UZ; u < group.count; ++u) {
            const auto [r, s] = pairs_.Data()[group.first + u];
            const bool left = Occupied(bits, r), right = Occupied(bits, s);
            if (left != right && (t == kIdentity || mixed_.Size())) {
              a.singles.Data()[next[t]++] =
                  Link(space, spin, kProduct(g, t), bits,
                       left ? Pair{r, s} : Pair{s, r}, u,
                       Edge::Origin(i, group.count));
            }
            if (!left || !right || !a.doubles.Size()) {
              continue;
            }
            for (auto v = 0UZ; v < group.count; ++v) {
              const auto [p, q] = pairs_.Data()[group.first + v];
              if (Occupied(bits, p) || Occupied(bits, q)) {
                continue;
              }
              // Rightmost annihilator acts first in a†p a†q a_s a_r.
              a.doubles.Data()[nd++] =
                  Link(space, spin, g, bits, std::array{r, s, q, p},
                       group.offset + u * group.count + v);
            }
          }
        }
      }
    }
    a.rows.Data()[count] = {next, nd};
    ArrayRequire(nd == a.doubles.Size() && next == stop,
                 ArrayErrorCode::kLayout);
    a.field = Allocate<double>(
        ArrayMultiply(count, ArraySizeAdd(n_, groups_[kIdentity].count)));
    a.energy = Allocate<double>(count);
  }

  template <class F>
  void ForOccupied(const Axis& a, std::size_t i, F&& visit) const {
    const auto bits = a.bits.Span().subspan(i * words_, words_);
    for (auto k = CIDeterminantSpace::NextMode(bits, n_, 0, true); k < n_;
         k = CIDeterminantSpace::NextMode(bits, n_, k + 1, true)) {
      visit(k);
    }
  }
  // Occupied-pair J fields are shared by all opposite-spin edges.
  void UpdateAxis(Axis& a, const H& h) {
    const auto& g = h.mixed_spin;
    const auto& one = h.one_body[0];
    const auto& zero = groups_[kIdentity];
    const auto count = a.first.back();
    for (auto i = 0UZ; i < count; ++i) {
      double energy = 0;
      ForOccupied(a, i, [&](auto p) {
        energy += one.At({p, p});
        ForOccupied(a, i, [&](auto q) {
          if (q < p) {
            energy += g.At({p, p, q, q}) - g.At({p, q, q, p});
          }
        });
      });
      a.energy.Data()[i] = energy;
      for (auto u = 0UZ; u < n_ + zero.count; ++u) {
        const auto [p, q] = u < n_ ? Pair{as<Index>(u), as<Index>(u)}
                                   : pairs_.Data()[zero.first + u - n_];
        double field = 0;
        ForOccupied(a, i, [&](auto k) { field += g.At({p, q, k, k}); });
        a.field.Data()[u * count + i] = field;
      }
      // The hopping orbital cancels identically in J-K.
      auto e = a.SingleOffset(i);
      for (auto edge : a.Hops(i, kIdentity)) {
        const auto u = edge.Channel(i, zero.count);
        const auto [p, q] = pairs_.Data()[zero.first + u];
        double value = one.At({p, q});
        ForOccupied(a, i, [&](auto k) {
          if (k != p && k != q) {
            value += g.At({p, q, k, k}) - g.At({p, k, k, q});
          }
        });
        a.one.Data()[e++] = value;
      }
    }
  }
  void Update(const H& h) {
    const auto& g = h.mixed_spin;
    // Standard CI admits simultaneous reversal. T^u needs both individual
    // pair swaps as well, and projected-out charges must be structurally zero.
    for (auto p = 0UZ; p < n_; ++p) {
      for (auto q = 0UZ; q < n_; ++q) {
        const auto t = Shift(p, q);
        ArrayRequire(t == kIdentity || h.one_body[0].At({p, q}) == 0.,
                     ArrayErrorCode::kLayout);
        for (auto r = 0UZ; r < n_; ++r) {
          for (auto s = 0UZ; s < n_; ++s) {
            const auto v = g.At({p, q, r, s});
            ArrayRequire(
                CIHamiltonianView<double>::Equal(v, g.At({q, p, r, s})),
                ArrayErrorCode::kNumeric);
            ArrayRequire(t == Shift(r, s) || v == 0., ArrayErrorCode::kLayout);
          }
        }
      }
    }
    for (const auto& group : groups_) {
      for (auto u = 0UZ; u < group.count; ++u) {
        const auto [p, q] = pairs_.Data()[group.first + u];
        for (auto v = 0UZ; v < group.count; ++v) {
          const auto [r, s] = pairs_.Data()[group.first + v];
          const auto i = group.offset + u * group.count + v;
          if (mixed_.Size()) {
            mixed_.Data()[i] = g.At({p, q, r, s});
          }
          if (quartet_.Size()) {
            const auto value = g.At({p, r, q, s}) - g.At({p, s, q, r});
            quartet_.Data()[2 * i] = value;
            quartet_.Data()[2 * i + 1] = -value;
          }
        }
      }
    }
    for (auto spin = 0UZ; spin < Axes(); ++spin) {
      UpdateAxis(axes_[spin], h);
    }
    const auto& a = Alpha();
    const auto& b = Beta();
    for (Irrep ga = 0; ga < kGroups; ++ga) {
      const auto gb = Partner(ga);
      const auto nb = b.Count(gb);
      for (auto i = 0UZ; i < a.Count(ga); ++i) {
        const auto ai = a.first[ga] + i;
        for (auto j = 0UZ; j < nb; ++j) {
          const auto bj = b.first[gb] + j;
          double value =
              h.core_energy + a.energy.Data()[ai] + b.energy.Data()[bj];
          ForOccupied(a, ai, [&](auto p) { value += b.Field(p)[bj]; });
          diagonal_.Data()[offsets_[ga] + i * nb + j] = value;
        }
      }
    }
    identity_.hamiltonian = h.orbitals[0].hamiltonian;
    identity_.orbitals = h.orbitals[0].orbitals;
  }
  // One lane = a beta source and one trial vector. The gathered weights are
  // independent of the beta window. Shrink windows before reducing workers.
  void PlanPanels() {
    auto rows = 0UZ, peak = 0UZ, weight_capacity = 0UZ, lane_stride = 0UZ;
    const auto& a = Alpha();
    for (Irrep g = 0; g < kGroups; ++g) {
      if (!Beta().Count(Partner(g))) {
        continue;
      }
      rows = ArraySizeAdd(rows, a.Count(g));
      for (Irrep t = 0; t < kGroups; ++t) {
        const auto nb = Beta().Count(Partner(kProduct(g, t)));
        if (!nb || !mixed_.Size()) {
          continue;
        }
        const auto nv = groups_[t].count;
        for (auto i = a.first[g]; i < a.first[g + 1]; ++i) {
          const auto ne = a.Hops(i, t).size();
          if (!ne) {
            continue;
          }
          weight_capacity = std::max(weight_capacity, ArrayMultiply(ne, nv));
          lane_stride = std::max(lane_stride, ArraySizeAdd(ne, nv));
          peak = std::max(peak, std::min(options_.window, nb));
        }
      }
    }
    const auto room = budget_.AvailableBytes();
    const auto minimum = ArrayMultiply(
        ArraySizeAdd(weight_capacity, lane_stride), sizeof(double));
    threads_ = TaskTeamPlan::Prepare(rows, options_.threads, 0, minimum, room)
                   .outer_workers;
    if (!peak) {
      return;
    }
    const auto available = room / sizeof(double) / as<std::size_t>(threads_);
    lanes_ = std::min({(available - weight_capacity) / lane_stride,
                       ArrayMultiply(peak, options_.roots),
                       BlasCapabilities::kIntegerLimit,
                       kMaxIndex / 2 / lane_stride});
    ArrayRequire(lanes_ > 0, ArrayErrorCode::kWorkspace);
    stride_ = ArraySizeAdd(weight_capacity, ArrayMultiply(lane_stride, lanes_));
    scratch_ =
        Allocate<double>(ArrayMultiply(stride_, as<std::size_t>(threads_)));
    if constexpr (EinsumExecutionPolicy{}.AllowsOuter() &&
                  BlasCapabilitiesFor<double>().backend !=
                      BlasBackend::kNative) {
      // A sparse x4 row is cheaper than padding it for GEMM. Require room for
      // an eight-row slab and about one nonzero per six columns on both axes.
      const auto dense = [&](const Axis& axis, Irrep g) {
        const auto n = axis.Count(g);
        if (n < 16 || n > stride_ / 8 || n > BlasCapabilities::kIntegerLimit) {
          return false;
        }
        const auto* r = axis.rows.Data();
        const auto edges =
            r[axis.first[g + 1]].doubles - r[axis.first[g]].doubles;
        return edges / n >= n / 6;
      };
      for (Irrep g = 0; g < kGroups; ++g) {
        slabs_[g] = dense(Alpha(), g) && dense(Beta(), Partner(g));
      }
    }
  }
  template <class T>
  static T* Entry(const NDArray<T, 2>& a, std::size_t row, std::size_t col) {
    return a.data() + as<std::ptrdiff_t>(row) * a.strides()[0] +
           as<std::ptrdiff_t>(col) * a.strides()[1];
  }
  static std::ptrdiff_t Offset(std::size_t row, std::ptrdiff_t stride) {
    return as<std::ptrdiff_t>(row) * stride;
  }

  using Input = NDArray<const double, 2>;
  using Output = NDArray<double, 2>;
  // The operator on one axis can be locally dense. Stream bounded slabs of
  // x4 weights through the same workspace as the mixed contraction.
  template <bool beta>
  void X4(Irrep ga, std::size_t begin, std::size_t end, const Input& x,
          const Output& y, double* w) const {
    constexpr auto no = BlasOperation::kNone, tr = BlasOperation::kTranspose;
    const auto& axis = beta ? Beta() : Alpha();
    const auto g = beta ? Partner(ga) : ga;
    // In a row-major block the beta and trial axes form one matrix column
    // dimension.
    const auto fold = !beta && x.strides()[0] != 1 ? x.shape()[1] : 1UZ;
    const auto n = axis.Count(g), nb = Beta().Count(Partner(ga)) * fold;
    const auto rows = std::min(128UZ, stride_ / n);
    const auto stop = beta ? nb : end;
    for (auto row = beta ? 0UZ : begin; row < stop; row += rows) {
      const auto m = std::min(rows, stop - row);
      std::fill_n(w, m * n, 0.);
      for (auto i = 0UZ; i < m; ++i) {
        for (auto edge : axis.Doubles(axis.first[g] + row + i)) {
          w[i * n + edge.row] = quartet_.Data()[edge.key];
        }
      }
      for (auto c = 0UZ; c < x.shape()[1]; c += fold) {
        const auto* block = Entry(x, offsets_[ga], c);
        auto* out = Entry(y, offsets_[ga], c);
        if constexpr (beta) {
          ArrayRequire(gemm_(no, tr, end - begin, m, nb, 1., block + begin * nb,
                             nb, w, nb, 1., out + begin * nb + row, nb),
                       ArrayErrorCode::kBackend);
        } else {
          ArrayRequire(gemm_(no, no, m, nb, n, 1., w, n, block, nb, 1.,
                             out + row * nb, nb),
                       ArrayErrorCode::kBackend);
        }
      }
    }
  }
  static constexpr std::size_t kTile = 16;
  void SpinRow(const Axis& a, std::size_t ai, const Axis& b, std::size_t b0,
               const double* in, double* out, std::size_t width, std::size_t n,
               std::ptrdiff_t sx, std::ptrdiff_t sy, bool dense) const {
    auto e = a.SingleOffset(ai);
    for (auto edge : a.Hops(ai, kIdentity)) {
      const auto* from = in + Offset(edge.row * width, sx);
      const auto* field =
          b.Field(n_ + edge.Channel(ai, groups_[kIdentity].count)) + b0;
      const auto own = a.one.Data()[e++];
      for (auto j = 0UZ; j < n; ++j) {
        out[Offset(j, sy)] +=
            edge.Sign() * (own + field[j]) * from[Offset(j, sx)];
      }
    }
    if (dense) {
      return;
    }
    for (auto edge : a.Doubles(ai)) {
      const auto* from = in + Offset(edge.row * width, sx);
      const auto w = quartet_.Data()[edge.key];
      for (auto j = 0UZ; j < n; ++j) {
        out[Offset(j, sy)] += w * from[Offset(j, sx)];
      }
    }
  }
  void SpinTerms(Irrep ga, std::size_t i0, std::size_t count, const Input& x,
                 const Output& y, double* scratch, bool alpha_slab,
                 bool beta_slab) const {
    const auto& a = Alpha();
    const auto& b = Beta();
    const auto gb = Partner(ga);
    const auto nb = b.Count(gb), a0 = a.first[ga] + i0, b0 = b.first[gb];
    const auto first = offsets_[ga] + i0 * nb;
    const auto sx = x.strides()[0], sy = y.strides()[0];
    for (auto c = 0UZ; c < x.shape()[1]; ++c) {
      const auto* block = Entry(x, offsets_[ga], c);
      for (auto i = 0UZ; i < count; ++i) {
        const auto row = first + i * nb;
        const auto* in = Entry(x, row, c);
        auto* out = Entry(y, row, c);
        for (auto j = 0UZ; j < nb; ++j) {
          out[Offset(j, sy)] = diagonal_.Data()[row + j] * in[Offset(j, sx)];
        }
        if (sx == 1 && sy == 1) {
          SpinRow(a, a0 + i, b, b0, block, out, nb, nb, 1, 1, alpha_slab);
        } else {
          SpinRow(a, a0 + i, b, b0, block, out, nb, nb, sx, sy, alpha_slab);
        }
      }
      if (count == 1) {
        const auto* in = Entry(x, first, c);
        auto* out = Entry(y, first, c);
        for (auto j = 0UZ; j < nb; ++j) {
          double value = 0;
          SpinRow(b, b0 + j, a, a0, in, &value, 1, 1, sx, 1, beta_slab);
          out[Offset(j, sy)] += value;
        }
        continue;
      }
      // Transpose just this owner's rows so each beta edge serves many alpha
      // strings.
      for (auto j = 0UZ; j < nb; ++j) {
        double* column = scratch + kTile * j;
        for (auto i = 0UZ; i < count; ++i) {
          column[i] = *Entry(x, first + i * nb + j, c);
        }
      }
      for (auto j = 0UZ; j < nb; ++j) {
        std::array<double, kTile> tmp{};
        SpinRow(b, b0 + j, a, a0, scratch, tmp.data(), kTile, count, 1, 1,
                beta_slab);
        for (auto i = 0UZ; i < count; ++i) {
          *Entry(y, first + i * nb + j, c) += tmp[i];
        }
      }
    }
  }
  // For each destination alpha string, gather only its allowed hops.
  // W is shared by all source windows and roots. Form X_window^T W to make
  // beta channels contiguous, then consume the panel in the owned row.
  void Mixed(Irrep ga, std::size_t i, const Input& x, const Output& y,
             double* scratch) const {
    const auto& b = Beta();
    const auto first = offsets_[ga] + i * b.Count(Partner(ga));
    const auto sx = x.strides()[0], sy = y.strides()[0];
    for (Irrep t = 0; t < kGroups; ++t) {
      const auto ai = Alpha().first[ga] + i;
      const auto edges = Alpha().Hops(ai, t);
      const auto from = kProduct(ga, t), gb = Partner(from);
      const auto nb = b.Count(gb), ne = edges.size(), nv = groups_[t].count;
      if (!nb || !ne) {
        continue;
      }
      auto* w = scratch;
      auto* block = w + ne * nv;
      auto* panel = block + ne * lanes_;
      for (auto k = 0UZ; k < ne; ++k) {
        const auto* source =
            mixed_.Data() + groups_[t].offset + edges[k].Channel(ai, nv) * nv;
        for (auto v = 0UZ; v < nv; ++v) {
          w[k * nv + v] = edges[k].Sign() * source[v];
        }
      }
      for (auto c = 0UZ; c < x.shape()[1];) {
        const auto nc = std::min({x.shape()[1] - c, options_.roots, lanes_});
        for (auto j = 0UZ; j < nb;) {
          const auto width = std::min({nb - j, options_.window, lanes_ / nc});
          const auto size = width * nc;
          for (auto k = 0UZ; k < ne; ++k) {
            const auto row = offsets_[from] + edges[k].row * nb + j;
            for (auto z = 0UZ; z < nc; ++z) {
              const auto* source = Entry(x, row, c + z);
              auto* dest = block + k * size + z * width;
              for (auto l = 0UZ; l < width; ++l) {
                dest[l] = source[Offset(l, sx)];
              }
            }
          }
          constexpr auto tr = BlasOperation::kTranspose,
                         no = BlasOperation::kNone;
          if constexpr (EinsumExecutionPolicy{}.AllowsOuter()) {
            ArrayRequire(gemm_(tr, no, size, nv, ne, 1., block, size, w, nv, 0.,
                               panel, nv),
                         ArrayErrorCode::kBackend);
          } else {
            BlasNativeGemm<double, tr, no>(size, nv, ne, 1., block, size, w, nv,
                                           0., panel, nv);
          }
          const auto scatter = [&]<std::size_t batch>() {
            const auto pitch = y.strides()[1];
            auto* out = Entry(y, first, c);
            const auto span = kGroups == 1 ? 1UZ : width;
            for (auto l = 0UZ; l < width; l += span) {
              const auto start = b.first[gb] + j + l;
              const auto* p = panel + l * nv;
              for (auto edge : b.Hops(start, t, span)) {
                auto* d = out + Offset(edge.row, sy);
                const auto* f = p + edge.Channel(start, nv);
                const auto sign = edge.Sign();
                for (auto z = 0UZ; z < (batch ? batch : nc); ++z) {
                  d[Offset(z, pitch)] += sign * f[z * width * nv];
                }
              }
            }
          };
          if (nc == 1) {
            scatter.template operator()<1>();
          } else if (nc == 3) {
            scatter.template operator()<3>();
          } else {
            scatter.template operator()<0>();
          }
          j += width;
        }
        c += nc;
      }
    }
  }

 public:
  // Both arguments must describe complete local [D,nvec] blocks.
  void ApplyBlock(Input x, Output y) {
    ArrayRequire(x.shape()[0] == Dimension() && y.shape()[0] == Dimension() &&
                     x.shape()[1] == y.shape()[1],
                 ArrayErrorCode::kShape);
    CheckOutput(y, x);
    ApplyRows(x, y, 0, 1);
  }

 private:
  template <LapackScalar, class, bool>
  friend class CIProductBinSim;

  void ApplyRows(Input x, Output y, std::size_t owner, std::size_t owners) {
    if (!x.Size()) {
      return;
    }
    ForEachWorker(threads_, [&](int id, int team) {
      const BlasThreadScope scope(1);
      for (Irrep g = 0; g < kGroups; ++g) {
        if (offsets_[g] == offsets_[g + 1]) {
          continue;
        }
        const auto rows = Alpha().Count(g), nb = Beta().Count(Partner(g));
        const auto workers = as<std::size_t>(team), rank = as<std::size_t>(id);
        const auto tile = stride_ / kTile >= nb ? kTile : 1;
        const auto lane = (rank + g) % workers;
        const auto start = PartitionOffset(rows, owners, owner);
        const auto local = PartitionOffset(rows, owners, owner + 1) - start;
        const auto begin = start + PartitionOffset(local, workers, lane);
        const auto end = start + PartitionOffset(local, workers, lane + 1);
        if (begin == end) {
          continue;
        }
        auto* scratch = lanes_ ? scratch_.Data() + rank * stride_ : nullptr;
        const bool beta_slab =
            slabs_[g] && x.strides()[0] == 1 && y.strides()[0] == 1;
        const bool alpha_slab =
            beta_slab ||
            (slabs_[g] &&
             nb <= BlasCapabilities::kIntegerLimit / x.shape()[1] &&
             x.IsContiguous() && y.IsContiguous());
        for (auto i = begin; i < end; i += tile) {
          const auto n = std::min(tile, end - i);
          SpinTerms(g, i, n, x, y, scratch, alpha_slab, beta_slab);
          if (lanes_) {
            for (auto l = i; l < i + n; ++l) {
              Mixed(g, l, x, y, scratch);
            }
          }
        }
        if (alpha_slab) {
          X4<false>(g, begin, end, x, y, scratch);
        }
        if (beta_slab) {
          X4<true>(g, begin, end, x, y, scratch);
        }
      }
    });
  }

#if defined(AUTOQC_RUNTIME_SIMD)
  const decltype(&BlasGemm<double>) gemm_ =
      BlasCapabilitiesFor<double>().backend == BlasBackend::kNative
          ? BlasRuntimeGemm<double>()
          : &BlasGemm<double>;
#else
  static constexpr auto gemm_ = &BlasGemm<double>;
#endif
  std::shared_ptr<const MoleOwner> owner_;
  BudgetAllocator<true> budget_;
  std::size_t n_, words_;
  CIBinSimOptions options_;
  std::array<std::size_t, 2> occupied_{};
  CIActiveSpaceIdentity identity_{};
  Irrep total_ = kIdentity, active_ = kIdentity;
  Buffer<Irrep> labels_, frozen_;
  Buffer<std::size_t> columns_, core_columns_;
  std::array<Axis, 2> axes_;
  std::array<std::size_t, kGroups + 1> offsets_{};
  std::array<Channels, kGroups> groups_{};
  std::array<bool, kGroups> slabs_{};
  Buffer<Pair> pairs_;
  Buffer<double> mixed_, quartet_, diagonal_, scratch_;
  int threads_ = 1;
  std::size_t lanes_ = 0, stride_ = 0;
};

}  // namespace autoqc
#endif  // AUTOQC_CI_BINSIM_HPP
