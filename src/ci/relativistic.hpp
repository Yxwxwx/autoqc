#ifndef AUTOQC_CI_RELATIVISTIC_HPP
#define AUTOQC_CI_RELATIVISTIC_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

#include "ao2mo/fitting.hpp"
#include "ao2mo/plan.hpp"
#include "ci/abelian_space.hpp"
#include "ci/double_group_space.hpp"
#include "ci/integrals.hpp"
#include "ci/orbital_frame.hpp"
#include "ci/relativistic_eri.hpp"
#include "ci/space.hpp"
#include "method.hpp"
#include "mol/gto_backend.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole_builder.hpp"
#include "scf/dhf.hpp"
#include "scf/dirac.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/rkb.hpp"
#include "scf/symmetry_state.hpp"
#include "scf/x2cmp.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/group_action.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/threading.hpp"
#include "wavefunction.hpp"

namespace autoqc {

template <CIQuaternionGroup Group>
void CIDoubletLabelsInto(SCFPointGroupStateView state,
                         std::span<const std::size_t> columns,
                         std::span<std::uint16_t> labels) {
  ArrayRequire(
      state.IsDoubleGroup() && state.Convention() == Group::kConvention &&
          columns.size() % 2 == 0 && labels.size() == columns.size() / 2,
      ArrayErrorCode::kLayout);
  ArrayRequire(!ArrayRangesOverlap(columns.data(), columns.size_bytes(),
                                   labels.data(), labels.size_bytes()),
               ArrayErrorCode::kAliasing);
  for (std::size_t copy = 0; copy < labels.size(); ++copy) {
    const auto p = columns[2 * copy], q = columns[2 * copy + 1];
    const auto a = state.Label(p), b = state.Label(q);
    ArrayRequire(a.irrep == b.irrep && a.copy == b.copy && a.row == 0 &&
                     b.row == 1 && Group::Dimension(a.irrep) == 2 &&
                     state.Active(p) && state.Active(q),
                 ArrayErrorCode::kLayout);
    labels[copy] = a.irrep;
  }
}

// An empty destination validates the selection without materializing charges.
template <class Symmetry>
void CISpinorModeChargesInto(SCFPointGroupStateView state,
                             std::span<const std::size_t> active,
                             std::span<std::uint16_t> labels) {
  using Group = typename Symmetry::GroupType;
  ArrayRequire(labels.empty() || labels.size() == active.size(),
               ArrayErrorCode::kShape);
  ArrayRequire(
      !ArrayRangesOverlap(active.data(), active.size_bytes(), labels.data(),
                          labels.size_bytes()) &&
          !ArrayRangesOverlap(state.Words().data(), state.Words().size_bytes(),
                              labels.data(), labels.size_bytes()),
      ArrayErrorCode::kAliasing);
  ArrayRequire(
      state.IsDoubleGroup() && state.Convention() == Group::kConvention,
      ArrayErrorCode::kLayout);
  if constexpr (std::is_same_v<typename Symmetry::AntiunitaryType,
                               RequireTimeReversal>) {
    ArrayRequire(state.RequiresTimeReversal(), ArrayErrorCode::kLayout);
  }
  for (auto i = 0UZ; i < active.size(); ++i) {
    const auto label = state.Label(active[i]);
    ArrayRequire(
        state.Active(active[i]) && Group::CentralSign(label.irrep) == -1,
        ArrayErrorCode::kLayout);
    if constexpr (CIQuaternionGroup<Group>) {
      const auto paired = i ^ 1UZ;
      ArrayRequire(paired < active.size() && label.row == i % 2 &&
                       state.Label(active[paired]).irrep == label.irrep &&
                       state.Label(active[paired]).copy == label.copy,
                   ArrayErrorCode::kLayout);
      if constexpr (std::is_same_v<CISpinorIntegralScalar<Symmetry>, double>) {
        ArrayRequire(state.KramersPartner(active[i]) ==
                         std::pair{active[paired], i % 2 ? -1 : 1},
                     ArrayErrorCode::kLayout);
      }
      if (!labels.empty()) {
        labels[i] = CIDoubleGroupDeterminantSpace<Group>::DiagonalLabel(
            label.irrep, label.row);
      }
    } else {
      ArrayRequire(label.row == 0, ArrayErrorCode::kLayout);
      if constexpr (std::is_same_v<typename Symmetry::AntiunitaryType,
                                   RequireTimeReversal>) {
        const auto partner = state.KramersPartner(active[i]).first;
        ArrayRequire(std::ranges::find(active, partner) != active.end(),
                     ArrayErrorCode::kLayout);
      }
      if (!labels.empty()) {
        labels[i] = label.irrep;
      }
    }
  }
}

template <bool native>
void CICheckForbiddenSpinorValue(std::complex<double> value) {
  const auto valid =
      native ? CINativeWithinRoundoff(value, {})
             : CIHamiltonianView<std::complex<double>>::Equal(value, {});
  ArrayRequire(valid, ArrayErrorCode::kLayout);
}

inline void CheckCIKramersStorage(SCFPointGroupStateView state,
                                  std::span<const std::size_t> columns,
                                  std::span<std::size_t> partners,
                                  std::span<std::uint8_t> phases) {
  const auto modes = columns.size();
  ArrayRequire(state.RequiresTimeReversal() && modes % 2 == 0 &&
                   partners.size() == modes && phases.size() == modes,
               ArrayErrorCode::kLayout);
  const auto a = std::as_bytes(partners), b = std::as_bytes(phases);
  const auto overlap = [](auto left, auto right) {
    return ArrayRangesOverlap(left.data(), left.size_bytes(), right.data(),
                              right.size_bytes());
  };
  for (auto input : {std::as_bytes(columns), std::as_bytes(state.Words())}) {
    ArrayRequire(!overlap(a, input) && !overlap(b, input),
                 ArrayErrorCode::kAliasing);
  }
  ArrayRequire(!overlap(a, b), ArrayErrorCode::kAliasing);
  ValidateCIColumns(columns, {}, state.Rank());
}

// Uses the verified electronic columns and actual SCF partner phases.
inline MonomialAntiunitaryAction CIKramersActionInto(
    SCFPointGroupStateView state, std::span<const std::size_t> columns,
    std::span<std::size_t> partners, std::span<std::uint8_t> phases) {
  CheckCIKramersStorage(state, columns, partners, phases);
  for (std::size_t p = 0; p < columns.size(); ++p) {
    const auto [partner, sign] = state.KramersPartner(columns[p]);
    const auto q = std::ranges::find(columns, partner);
    ArrayRequire(q != columns.end() && state.Active(columns[p]),
                 ArrayErrorCode::kLayout);
    partners[p] = q - columns.begin();
    phases[p] = sign < 0 ? 2 : 0;
  }
  return {partners, phases, -1};
}

inline MonomialAntiunitaryAction CIDoubletKramersActionInto(
    SCFPointGroupStateView state, std::span<const std::size_t> columns,
    std::span<std::size_t> partners, std::span<std::uint8_t> phases) {
  CheckCIKramersStorage(state, columns, partners, phases);
  const auto modes = columns.size();
  for (std::size_t p = 0; p < modes; ++p) {
    const auto [partner, sign] = state.KramersPartner(columns[p]);
    ArrayRequire(partner == columns[p ^ 1] && state.Active(columns[p]) &&
                     sign == (p % 2 ? -1 : 1),
                 ArrayErrorCode::kLayout);
  }
  for (std::size_t p = 0; p < modes; ++p) {
    partners[p] = p ^ 1;
    phases[p] = 2 * (p % 2);
  }
  return {partners, phases, -1};
}

inline std::optional<SpinorMOPairRowSink> CIPairSink(
    const std::optional<CIPairRowsTarget<std::complex<double>>>& target,
    SpinorMOIntegralLayout layout, std::size_t modes) {
  if (!target) {
    return {};
  }
  const auto pairs = PairCount(modes, PairKind::kAntisymmetric);
  ArrayRequire(layout == SpinorMOIntegralLayout::kCanonicalPairs &&
                   target->view.read_row && target->view.validate &&
                   target->view.diagonal.size() == pairs && target->finish,
               ArrayErrorCode::kLayout);
  const SpinorMOPairRowSink sink{target->tile_rows, target->view.source,
                                 target->write};
  (void)sink.Rows(pairs);
  return sink;
}

// Local bridge to the X2C molecular-projector active Hamiltonian.
// The provider takes the positive-energy lift to RKB and includes the
// inactive-vacuum normal ordering exactly once.
class CIX2CCorrInput {
 public:
  using Scalar = std::complex<double>;

  template <class Method, DiracOptions physical>
  CIX2CCorrInput(
      const Method& method, const SCFResult<Scalar>& reference,
      const X2CMP<physical>& model, std::span<const std::size_t> inactive,
      std::span<const std::size_t> active,
      SpinorMOIntegralLayout layout = SpinorMOIntegralLayout::kRowMajor,
      ExecutionContext* local = nullptr,
      std::optional<CIPairRowsTarget<Scalar>> target = {})
      : active_(method, reference, model, inactive,
                CheckSelection(reference, inactive, active),
                JKAlgorithm::kDirect, layout, local,
                CIPairSink(target, layout, active.size())) {
    if (target) {
      target->finish(target->view.source);
      streamed_pairs_ = target->view;
      View().Validate();
    }
  }

  CIHamiltonianView<Scalar> View() const& {
    const AO2MODataVersion version{active_.Identity(), 1};
    CIHamiltonianView<Scalar> input{
        {active_.ReferenceFrame(), version, version, active_.ActiveOrbitals(),
         0, active_.InactiveOrbitals(), CIProjection::kX2CMolecularProjector},
        active_.OneBody(),
        {},
        active_.NumElectrons(),
        active_.CoreEnergy(),
        CIOrbitalLayout::kSpinOrbital};
    if (streamed_pairs_) {
      input.pair_rows = streamed_pairs_;
    } else if (active_.HasPairIntegrals()) {
      input.pair_integrals = active_.PairIntegrals();
    } else {
      input.chemists = active_.TwoBody();
    }
    return input;
  }
  CIHamiltonianView<Scalar> View() const&& = delete;

 private:
  static std::span<const std::size_t> CheckSelection(
      const SCFResult<Scalar>& reference, std::span<const std::size_t> inactive,
      std::span<const std::size_t> active) {
    ArrayRequire(reference.Report().converged && reference.Channels() == 1,
                 ArrayErrorCode::kLayout);
    const AO2MODataVersion version{reference.Identity(), 1};
    const AO2MOSelection selection{reference.Frame(), version,
                                   reference.Coefficients(), active};
    (void)ValidateCIOrbitals(selection, reference.Overlap(), version, inactive);
    return active;
  }

  X2CCorrActiveSpace active_;
  std::optional<CIPairRowsView<Scalar>> streamed_pairs_;
};

// An explicit double-group binding writes canonical pairs in the certified
// orbital frame. The AO spinors remain complex in every case.
template <class Representation, class Symmetry = NoSymmetry>
  requires(std::same_as<Representation, Rkb4C> ||
           std::same_as<Representation, Spinor2C>)
class CIDenseSpinorInput {
  using Group = typename Symmetry::GroupType;
  using DiagonalGroup = typename CISTPGroupTraits<Group>::Diagonal;
  using Spinor = std::complex<double>;
  static constexpr bool kDirac = std::same_as<Representation, Rkb4C>;
  static constexpr bool kSymmetric = requires { Group::kDoubleGroup; };
  static_assert(kSymmetric || std::same_as<Symmetry, NoSymmetry>);

 public:
  using Scalar = CISpinorIntegralScalar<Symmetry>;

 private:
  struct ShellShard {
    enum class Stage : std::uint8_t { kPreparing, kReducing, kWriting };

    ExecutionContext& context;
    Stage stage = Stage::kPreparing;

    JKTaskRange Tasks() const {
      return {as<std::size_t>(context.Rank()), kMaxAllocation,
              as<std::size_t>(context.Size())};
    }

    void MatchFrame(std::span<const std::uint64_t> identity) {
      stage = Stage::kReducing;
      context.Validate([] {});
      context.MatchWords(identity);
    }

    void ReducePacked(std::span<const std::uint64_t> identity,
                      std::span<Spinor> h, std::span<Scalar> coulomb,
                      std::span<Scalar> magnetic, double& energy) {
      MatchFrame(identity);
      context.Sum(h);
      context.Sum(coulomb);
      context.Sum(magnetic);
      energy = context.Sum(energy);
      stage = Stage::kWriting;
    }
  };

 public:
  enum class Transform : std::uint8_t { kAntisymmetric, kKramersPacked };

  template <class Reference>
    requires std::same_as<typename Reference::Model::Representation,
                          Representation>
  CIDenseSpinorInput(const Reference& method,
                     const SCFResult<Spinor>& reference,
                     std::span<const std::size_t> inactive,
                     std::span<const std::size_t> active,
                     ExecutionContext& local,
                     SpinorMOIntegralLayout integral_layout =
                         kSymmetric ? SpinorMOIntegralLayout::kCanonicalPairs
                                    : SpinorMOIntegralLayout::kRowMajor,
                     std::optional<CIPairRowsTarget<Scalar>> target = {},
                     Transform transform_kind = Transform::kAntisymmetric)
      : CIDenseSpinorInput(method, reference, inactive, active, local,
                           integral_layout, target, transform_kind, nullptr) {}

  template <class Reference>
    requires std::same_as<typename Reference::Model::Representation,
                          Representation>
  CIDenseSpinorInput(const Reference& method,
                     const SCFResult<Spinor>& reference,
                     std::span<const std::size_t> inactive,
                     std::span<const std::size_t> active,
                     ExecutionContext& local,
                     const CITrialOrbitals<Spinor>& trial)
      : CIDenseSpinorInput(method, reference, inactive, active, local,
                           kSymmetric ? SpinorMOIntegralLayout::kCanonicalPairs
                                      : SpinorMOIntegralLayout::kRowMajor,
                           {}, Transform::kAntisymmetric, nullptr, 0, false,
                           static_cast<const std::nullptr_t*>(nullptr),
                           &trial) {}

  // Prepare complete canonical pairs from disjoint shell work. Each rank may
  // write to its own row target instead of allocating resident canonical pairs.
  template <class Reference>
    requires(
        kSymmetric &&
        std::same_as<typename Reference::Model::Representation,
                     Representation> &&
        std::same_as<typename Reference::Model::SymmetryType, Symmetry> &&
        std::same_as<typename Symmetry::AntiunitaryType, RequireTimeReversal>)
  static CIDenseSpinorInput PrepareKramersPackedCollective(
      const Reference& method, const SCFResult<Spinor>& reference,
      std::span<const std::size_t> inactive,
      std::span<const std::size_t> active, ExecutionContext& context,
      std::optional<CIPairRowsTarget<Scalar>> target = {}) {
    return PrepareCollective(method, reference, inactive, active, context,
                             target, Transform::kKramersPacked);
  }

  // Direct shell contraction keeps only the current canonical tile resident.
  // Target callbacks are rank-local and the smallest tile capacity is shared.
  template <class Reference>
    requires(kSymmetric &&
             std::same_as<typename Reference::Model::Representation,
                          Representation> &&
             std::same_as<typename Reference::Model::SymmetryType, Symmetry>)
  static CIDenseSpinorInput PrepareCanonicalRowsCollective(
      const Reference& method, const SCFResult<Spinor>& reference,
      std::span<const std::size_t> inactive,
      std::span<const std::size_t> active, ExecutionContext& context,
      CIPairRowsTarget<Scalar> target, std::size_t ao_cache_bytes = 0) {
    return PrepareCollective(method, reference, inactive, active, context,
                             target, Transform::kAntisymmetric, ao_cache_bytes);
  }

  // Contract the physical RKB Hamiltonian in the molecular projector's
  // electronic columns. The result retains the original two-component frame.
  template <class Reference, DiracOptions physical>
    requires(kSymmetric && !kDirac &&
             std::same_as<typename Reference::Model::Representation,
                          Representation> &&
             std::same_as<typename Reference::Model::SymmetryType, Symmetry>)
  static CIDenseSpinorInput PrepareMolecularProjector(
      const Reference& method, const SCFResult<Spinor>& reference,
      const X2CMP<physical>& projector, std::span<const std::size_t> inactive,
      std::span<const std::size_t> active, ExecutionContext& context,
      std::optional<CIPairRowsTarget<Scalar>> target = {},
      Transform transform_kind = Transform::kAntisymmetric,
      std::size_t ao_cache_bytes = 0) {
    return PrepareCollective(method, reference, inactive, active, context,
                             target, transform_kind, ao_cache_bytes,
                             &projector);
  }

 private:
  template <class Reference, class Projector = std::nullptr_t>
  static CIDenseSpinorInput PrepareCollective(
      const Reference& method, const SCFResult<Spinor>& reference,
      std::span<const std::size_t> inactive,
      std::span<const std::size_t> active, ExecutionContext& context,
      std::optional<CIPairRowsTarget<Scalar>> target, Transform transform_kind,
      std::size_t ao_cache_bytes = 0, const Projector* projector = nullptr) {
    constexpr auto kLayout = SpinorMOIntegralLayout::kCanonicalPairs;
    const bool direct_rows =
        transform_kind == Transform::kAntisymmetric && target.has_value();
    if (context.Size() == 1) {
      return {method,  reference,      inactive,    active,
              context, kLayout,        target,      transform_kind,
              nullptr, ao_cache_bytes, direct_rows, projector};
    }
    context.MatchWords(std::array<std::uint64_t, 4>{
        inactive.size(), active.size(),
        2 * as<std::uint64_t>(transform_kind) + target.has_value(),
        projector != nullptr});
    if (transform_kind == Transform::kKramersPacked) {
      context.Require(active.size() % 2 == 0, ArrayErrorCode::kLayout);
    } else if (target) {
      const auto pairs = PairCount(active.size(), PairKind::kAntisymmetric);
      target->tile_rows = context.MinCount(std::min(pairs, target->tile_rows));
    }
    const bool has_pairs = active.size() >= 2;
    ShellShard shard{context};
    std::optional<CIDenseSpinorInput> prepared;
    std::array<std::uint64_t, BasisDigest{}.size()> scalar_identity;
    std::exception_ptr failure;
    try {
      auto local = context.Local();
      prepared.emplace(CIDenseSpinorInput(
          method, reference, inactive, active, local, kLayout, target,
          transform_kind, has_pairs ? &shard : nullptr, ao_cache_bytes,
          direct_rows, projector));
      local.Close();
      if (!has_pairs) {
        scalar_identity = CollectiveIdentity(*prepared, reference, active);
      }
    } catch (...) {
      if (shard.stage == ShellShard::Stage::kReducing) {
        throw;
      }
      failure = std::current_exception();
    }
    // A local failure before MatchFrame meets its pending validation.
    // After reduction it instead coordinates projection and row-target errors.
    context.Validate([&] {
      if (failure) {
        std::rethrow_exception(failure);
      }
    });
    if (!has_pairs) {
      context.MatchWords(scalar_identity);
      context.Broadcast(std::span(&prepared->energy_, 1), 0);
      context.Broadcast(prepared->data_.Span(), 0);
    }
    return std::move(*prepared);
  }

  template <class Reference, class Projector = std::nullptr_t>
  CIDenseSpinorInput(const Reference& method,
                     const SCFResult<Spinor>& reference,
                     std::span<const std::size_t> inactive,
                     std::span<const std::size_t> active,
                     ExecutionContext& local,
                     SpinorMOIntegralLayout integral_layout,
                     std::optional<CIPairRowsTarget<Scalar>> target,
                     Transform transform_kind, ShellShard* shard,
                     std::size_t ao_cache_bytes = 0, bool coalesce_rows = false,
                     const Projector* projector = nullptr,
                     const CITrialOrbitals<Spinor>* trial = nullptr)
      : owner_(reference.Molecule().ResourceOwner()),
        frame_(reference.Frame()),
        ncore_(inactive.size()),
        nactive_(active.size()),
        canonical_pairs_(integral_layout ==
                         SpinorMOIntegralLayout::kCanonicalPairs) {
    using Model = typename Reference::Model;
    constexpr bool kMolecularProjector =
        !std::same_as<Projector, std::nullptr_t>;
    if constexpr (kMolecularProjector) {
      projection_ = CIProjection::kX2CMolecularProjector;
    }
    constexpr bool kCertifiedSymmetry = [] {
      if constexpr (kSymmetric && requires { typename Model::SymmetryType; }) {
        return std::same_as<Symmetry, typename Model::SymmetryType>;
      }
      return false;
    }();
    constexpr bool kPartnerProjection =
        kCertifiedSymmetry &&
        (CIQuaternionGroup<Group> ||
         std::same_as<typename Symmetry::AntiunitaryType, RequireTimeReversal>);
    constexpr bool kPackedAllowed =
        kCertifiedSymmetry &&
        std::same_as<typename Symmetry::AntiunitaryType, RequireTimeReversal>;
    ArrayRequire(transform_kind == Transform::kAntisymmetric ||
                     (transform_kind == Transform::kKramersPacked &&
                      kPackedAllowed && canonical_pairs_),
                 ArrayErrorCode::kLayout);
    const auto& molecule = reference.Molecule();
    const auto mol = molecule.View();
    const auto model = method.HamiltonianModel();
    const auto n = frame_.dimension;
    const auto rank = reference.Report().rank;
    ArrayRequire((canonical_pairs_ ||
                  integral_layout == SpinorMOIntegralLayout::kRowMajor) &&
                     (!kSymmetric || canonical_pairs_) && local.Size() == 1 &&
                     reference.Report().converged &&
                     !reference.Report().energy_corrected &&
                     reference.Channels() == 1 && rank <= n &&
                     reference.Identity() == method.Identity() &&
                     mol.state_hash == method.Molecule().View().state_hash &&
                     frame_ == model.MakeFrame(mol),
                 ArrayErrorCode::kLayout);
    ArrayRequire(as<bool>(owner_), ArrayErrorCode::kWorkspace);
    const auto work_frame = [&] {
      if constexpr (kMolecularProjector) {
        ArrayRequire(
            reference.Identity() == SCFModelIdentity(method, *projector),
            ArrayErrorCode::kLayout);
        return MakeAOFrame(mol, AoRepresentation::kSpinor, AOFrameLayout::kRkb,
                           Projector::kDiracOptions.SmallScale());
      } else {
        return frame_;
      }
    }();
    const auto allocator = molecule.GetAllocator();
    auto available = owner_->AvailableBytes(local.MemoryLimit());
    if (trial) {
      const auto live = ArraySizeAdd(reference.Bytes(), trial->Bytes());
      ArrayRequire(live <= local.MemoryLimit(), ArrayErrorCode::kWorkspace);
      available = std::min(available, local.MemoryLimit() - live);
    }
    Buffer<std::size_t> electronic;
    if constexpr (kDirac) {
      ArrayRequire(
          !trial || trial->LightSpeed() == Model::kDiracOptions.light_speed,
          ArrayErrorCode::kLayout);
      RkbSCFOrbitals::ValidateFrame(frame_);
      RkbSCFOrbitals::ValidateRank(frame_, rank);
      ArrayRequire(ArrayMultiply(n / 2, sizeof(std::size_t)) <= available,
                   ArrayErrorCode::kWorkspace);
      electronic = GtoAllocate<std::size_t>(allocator, n / 2);
      RkbSCFOrbitals::ElectronicColumnsInto(reference.Energies(),
                                            Model::kDiracOptions.light_speed,
                                            electronic.Span());
    }
    const auto is_electronic = [&](std::size_t j) {
      if constexpr (kDirac) {
        return std::ranges::binary_search(electronic.Span(), j);
      } else {
        return j < rank;
      }
    };
    ArrayRequire(std::ranges::all_of(active, is_electronic) &&
                     ncore_ <= mol.electrons &&
                     mol.electrons - ncore_ <= nactive_,
                 ArrayErrorCode::kLayout);
    for (auto j : inactive) {
      ArrayRequire(is_electronic(j) && reference.Occupations()[j] == 1.,
                   ArrayErrorCode::kLayout);
    }
    const auto symmetry = reference.PointGroupState();
    std::size_t occupied_columns = 0;
    for (std::size_t j = 0; j < rank; ++j) {
      const auto occupied = reference.Occupations()[j];
      const auto electron = is_electronic(j);
      ArrayRequire(!symmetry.IsDoubleGroup() || symmetry.Active(j) == electron,
                   ArrayErrorCode::kLayout);
      ArrayRequire(occupied == 0. ||
                       (occupied == 1. && electron &&
                        (std::ranges::find(inactive, j) != inactive.end() ||
                         std::ranges::find(active, j) != active.end())),
                   ArrayErrorCode::kLayout);
      occupied_columns += occupied == 1.;
    }
    ArrayRequire(occupied_columns == mol.electrons, ArrayErrorCode::kLayout);
    const AO2MODataVersion version{reference.Identity(), 1};
    const auto coefficients =
        trial ? trial->Coefficients(reference) : reference.Coefficients();
    const AO2MOSelection<Spinor> selected{frame_, version, coefficients,
                                          active};
    (void)ValidateCIOrbitals(selected, reference.Overlap(), version, inactive);
    electronic = {};
    electrons_ = mol.electrons - ncore_;
    molecule_state_ = mol.state_hash;

    const auto columns = ArraySizeAdd(ncore_, nactive_);
    const auto pairs = ArrayMultiply(nactive_, nactive_);
    const auto output_pairs =
        canonical_pairs_ ? PairCount(nactive_, PairKind::kAntisymmetric)
                         : pairs;
    const auto sink = [&] {
      if constexpr (kSymmetric) {
        return std::optional<SpinorMOPairRowSink>{};
      } else {
        return CIPairSink(target, integral_layout, nactive_);
      }
    }();
    if constexpr (kSymmetric) {
      ArrayRequire(!target || (target->view.source && target->view.read_row &&
                               target->view.validate &&
                               target->view.diagonal.size() == output_pairs &&
                               target->write && target->finish &&
                               (target->tile_rows || !output_pairs)),
                   ArrayErrorCode::kLayout);
    }
    const auto labels = kSymmetric ? ArraySizeAdd(nactive_, output_pairs) : 0;
    const auto labels_bytes = ArrayMultiply(labels, sizeof(std::uint16_t));
    ArrayRequire(labels_bytes <= available, ArrayErrorCode::kWorkspace);
    auto labels_storage = GtoAllocate<std::uint16_t>(allocator, labels);
    std::array<std::size_t, DiagonalGroup::kIrrepCount + 1> offsets{};
    auto pair_width = output_pairs;
    if constexpr (kSymmetric) {
      auto mode_labels = labels_storage.Span().first(nactive_);
      auto pair_labels = labels_storage.Span().subspan(nactive_);
      CISpinorModeChargesInto<Symmetry>(symmetry, inactive, {});
      CISpinorModeChargesInto<Symmetry>(symmetry, active, mode_labels);
      offsets =
          CICanonicalPairChargesInto<DiagonalGroup>(mode_labels, pair_labels);
      if constexpr (kCertifiedSymmetry) {
        // Only the bound model and its validated SCF state certify zeros.
        pair_width = *std::ranges::max_element(offsets);
      }
    }
    const bool split_pairs = pair_width < output_pairs;
    const bool packed =
        transform_kind == Transform::kKramersPacked && output_pairs != 0;
    const bool grouped_pairs =
        split_pairs || packed || shard || (coalesce_rows && output_pairs);
    const bool charged_target = split_pairs && target &&
                                target->prepare_charges &&
                                target->write_charge && target->finish_native;
    if (charged_target) {
      const auto capacity = available - labels_bytes;
      const auto extra = target->prepare_charges(
          target->view.source, labels_storage.Span().subspan(nactive_),
          capacity);
      ArrayRequire(extra <= capacity, ArrayErrorCode::kWorkspace);
      available -= extra;
    }
    for (auto group = 1UZ; group < offsets.size(); ++group) {
      offsets[group] += offsets[group - 1];
    }
    const bool resident_blocks = split_pairs && !target;
    auto stored_pairs = 0UZ;
    if (resident_blocks) {
      for (auto g = 0UZ; g < pair_layout_.size(); ++g) {
        const auto size = offsets[g + 1] - offsets[g];
        pair_layout_[g] = {offsets[g], size, stored_pairs};
        stored_pairs = ArraySizeAdd(stored_pairs, ArrayMultiply(size, size));
      }
    } else if (!target) {
      stored_pairs = ArrayMultiply(output_pairs, output_pairs);
    }
    // Resident output uses one shell sweep whenever its conversion tile fits.
    const auto rows = [&] {
      if constexpr (kSymmetric) {
        const auto row_bytes = ArrayMultiply(pair_width, sizeof(Spinor));
        const auto staging_bytes = std::min(8UZ * 1024 * 1024, available / 8);
        const auto width =
            target ? target->tile_rows
                   : std::max(1UZ, staging_bytes / std::max(1UZ, row_bytes));
        return std::min(output_pairs, width);
      } else {
        return sink ? sink->Rows(output_pairs) : output_pairs;
      }
    }();
    const auto pair_elements = ArrayMultiply(rows, pair_width);
    const auto payload = ArraySizeAdd(pairs, stored_pairs);
    const auto dimension = work_frame.dimension;
    const auto square = ArrayMultiply(dimension, dimension);
    const auto core_coefficients = ArrayMultiply(dimension, ncore_);
    const auto active_coefficients = ArrayMultiply(dimension, nactive_);
    const auto projected_core = kMolecularProjector ? square : 0UZ;
    const auto scratch =
        ArraySizeAdd(ArraySizeAdd(core_coefficients, active_coefficients),
                     ArraySizeAdd(ArraySizeAdd(square, projected_core),
                                  target || kSymmetric ? pair_elements : 0));
    const auto spinor_scratch = ArraySizeAdd(scratch, kSymmetric ? pairs : 0);
    const auto projected_scratch =
        kSymmetric && target
            ? ArrayMultiply(rows, charged_target ? pair_width : output_pairs)
            : 0;
    const auto pair_index_bytes =
        grouped_pairs ? ArrayMultiply(output_pairs, sizeof(SpinorMOPair)) : 0;
    const auto address_count = resident_blocks ? output_pairs : 0;
    const auto partner_count =
        kPartnerProjection ? ArraySizeAdd(nactive_, output_pairs) : 0;
    const auto new_bytes = ArraySizeAdd(
        ArraySizeAdd(
            ArraySizeAdd(sizeof(*this), pair_index_bytes),
            ArraySizeAdd(
                ArrayMultiply(partner_count, sizeof(CINativePartner)),
                ArrayMultiply(address_count, sizeof(CIPairBlockAddress)))),
        ArraySizeAdd(
            ArrayMultiply(columns, sizeof(std::size_t)),
            ArraySizeAdd(
                ArrayMultiply(ArraySizeAdd(payload, projected_scratch),
                              sizeof(Scalar)),
                ArraySizeAdd(ArrayMultiply(spinor_scratch, sizeof(Spinor)),
                             labels_bytes))));
    ArrayRequire(new_bytes <= available, ArrayErrorCode::kWorkspace);
    indices_ = GtoAllocate<std::size_t>(allocator, columns);
    std::ranges::copy(inactive, indices_.Span().begin());
    std::ranges::copy(active, indices_.Span().subspan(ncore_).begin());
    data_ = GtoAllocate<Scalar>(allocator, payload);
    pair_addresses_ = GtoAllocate<CIPairBlockAddress>(allocator, address_count);
    const CIChargePairBlocks<Scalar> compact{
        data_.Span().subspan(pairs), pair_addresses_.Span(), pair_layout_};
    auto storage = GtoAllocate<Spinor>(allocator, spinor_scratch);
    auto projected = GtoAllocate<Scalar>(allocator, projected_scratch);
    const auto remaining = available - new_bytes;
    BudgetAllocator budget(allocator, remaining);
    const auto resource = budget.GetAllocator();
    const NDArray<Spinor, 2> ci(storage.Span().first(core_coefficients),
                                {dimension, ncore_});
    const NDArray<Spinor, 2> ca(
        storage.Span().subspan(core_coefficients, active_coefficients),
        {dimension, nactive_});
    const auto matrices = storage.Span().subspan(
        core_coefficients + active_coefficients,
        scratch - core_coefficients - active_coefficients);
    const NDArray<Spinor, 2> density(matrices.first(square),
                                     {dimension, dimension});
    const auto pair_tile = matrices.subspan(square + projected_core);
    const AO2MOSelection<Spinor> frozen{frame_, version, coefficients,
                                        inactive};
    auto hcore = reference.Hcore();
    GtoRequest request(GtoBackend::kLibcint, GtoOperator::kCoulomb,
                       AoRepresentation::kSpinor);
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    request.schwarz_cutoff = 0.;
    if constexpr (kMolecularProjector) {
      {
        auto stage = GtoAllocate<Spinor>(
            resource, ArrayMultiply(n, std::max(ncore_, nactive_)));
        const auto lift = [&](const auto& selection, auto output) {
          const auto count = output.shape()[1];
          const NDArray<Spinor, 2> columns_2c(stage.Span().first(n * count),
                                              {n, count});
          selection.PackInto(columns_2c);
          MatmulInto(projector->Decoupling(), columns_2c.AsConst(), output);
        };
        lift(frozen, ci);
        lift(selected, ca);
      }
      const NDArray<Spinor, 2> physical_core(
          matrices.subspan(square, projected_core), {dimension, dimension});
      auto overlap = request;
      overlap.op = GtoOperator::kOverlap;
      const auto limit =
          ArraySizeAdd(remaining, ArrayMultiply(square, 2 * sizeof(Spinor)));
      ArrayRequire(
          RkbOneBodyInto(mol, overlap, Projector::kDiracOptions, density,
                         physical_core, resource, local, limit) == work_frame,
          ArrayErrorCode::kLayout);
      hcore = physical_core.AsConst();
    } else {
      frozen.PackInto(ci);
      selected.PackInto(ca);
    }
    MatmulInto(ci.AsConst(), ci.Adjoint(), density);

    const auto fingerprint = [&](NDArray<const Spinor, 2> coefficients) {
      if constexpr (kDirac) {
        return SCFDiracElectronicIdentity(reference.Identity(), coefficients);
      } else {
        BasisHash hash;
        hash.Text(kMolecularProjector ? "autoqc-x2c-lifted-coefficients-v1"
                                      : "autoqc-native-spinor-coefficients-v1");
        for (auto byte : reference.Identity()) {
          hash.Byte(byte);
        }
        hash.Word(coefficients.shape()[1]);
        for (auto value : coefficients.Storage()) {
          hash.Word(std::bit_cast<std::uint64_t>(
              value.real() == 0. ? 0. : value.real()));
          hash.Word(std::bit_cast<std::uint64_t>(
              value.imag() == 0. ? 0. : value.imag()));
        }
        return hash.Finish();
      }
    };
    orbitals_ = fingerprint(ca.AsConst());
    const auto core = fingerprint(ci.AsConst());
    BasisHash hash;
    hash.Text(kMolecularProjector ? "autoqc-x2c-projector-active-hamiltonian-v1"
              : kDirac            ? "autoqc-dirac-no-pair-active-hamiltonian-v1"
                       : "autoqc-native-spinor-active-hamiltonian-v1");
    for (const auto& identity : {orbitals_, core}) {
      for (auto value : identity) {
        hash.Byte(value);
      }
    }
    for (auto j : indices_.Span()) {
      hash.Word(j);
    }
    if constexpr (kSymmetric) {
      hash.Text("autoqc-double-group-canonical-pairs");
      hash.Word(Group::kConvention);
      hash.Word(std::is_same_v<Scalar, double>);
    }
    hamiltonian_ = hash.Finish();

    // The provider's limit includes its input/output views. The separate
    // allocator limit covers only incremental workspace and plan allocations.
    const auto reserved_payload = ArraySizeAdd(pairs, pair_elements);
    const auto caller = ArrayMultiply(
        ArraySizeAdd(ArraySizeAdd(active_coefficients, reserved_payload),
                     ArrayMultiply(2, square)),
        sizeof(Spinor));
    const auto limit = ArraySizeAdd(remaining, caller);
    const auto transform = [&]<class Plan>(const Plan& plan, double scale,
                                           bool with_magnetic) {
      const auto policy = JKContractionPolicy(
          JKAlgorithm::kDirect, GtoSymmetry::kS1, 1, local.Policy());
      const DensityView<Spinor> frozen_density{work_frame, density.AsConst(),
                                               DensitySymmetry::kHermitian};
      const auto classical_energy = SCFClassicalEnergy(mol, model);
      const auto ordinary = [&] {
        const auto accumulator =
            std::same_as<Scalar, double> && grouped_pairs ? pair_elements : 0;
        return SpinorMOIntegralWorkspace<Plan>(
            plan, nactive_, 1, resource, policy, scale, integral_layout,
            target || kSymmetric ? rows : 0, split_pairs ? pair_width : 0, {},
            accumulator);
      };
      if constexpr (kSymmetric) {
        const auto cache_shells = [&](auto& workspace, JKTaskRange tasks,
                                      std::size_t sweep_rows) {
          if (ao_cache_bytes && sweep_rows < output_pairs) {
            workspace.CacheCanonicalShellBlocks(
                tasks, std::min(ao_cache_bytes, budget.AvailableBytes()));
          }
        };
        auto mode_labels = labels_storage.Span().first(nactive_);
        auto pair_labels = labels_storage.Span().subspan(nactive_);
        const NDArray<Spinor, 2> active_spinor(storage.Span().last(pairs),
                                               {nactive_, nactive_});
        if (grouped_pairs) {
          auto indices = GtoAllocate<SpinorMOPair>(allocator, output_pairs);
          auto next = offsets;
          for (auto q = 1UZ, i = 0UZ; q < nactive_; ++q) {
            for (auto p = 0UZ; p < q; ++p, ++i) {
              const auto g = pair_labels[i];
              const auto slot = next[g]++;
              indices.Data()[slot] = {p, q, i};
              if (resident_blocks) {
                pair_addresses_.Data()[i] = {g, slot - offsets[g]};
              }
            }
          }
          const auto emit = [&](auto&& produce, std::span<Spinor> tile,
                                std::size_t sweep_rows,
                                ExecutionContext* collective = nullptr) {
            return ProjectPairBlocks(tile, indices.Span(), offsets, sweep_rows,
                                     compact, projected.Span(), target,
                                     charged_target, produce, collective);
          };
          const auto base_tile = pair_tile;
          const auto energy = [&] {
            if constexpr (kPackedAllowed) {
              if (packed) {
                auto addresses = GtoAllocate<std::size_t>(resource, nactive_);
                auto phases = GtoAllocate<std::uint8_t>(resource, nactive_);
                const auto action = CIKramersActionInto(
                    symmetry, active, addresses.Span(), phases.Span());
                auto pair_charges = GtoAllocate<std::uint16_t>(resource, pairs);
                for (auto p = 0UZ; p < nactive_; ++p) {
                  for (auto q = 0UZ; q < nactive_; ++q) {
                    pair_charges.Data()[p * nactive_ + q] =
                        CIAbelianDeterminantSpace<DiagonalGroup>::Product(
                            DiagonalGroup::Dual(mode_labels[p]),
                            mode_labels[q]);
                  }
                }
                CIRawKramersERI<Scalar> coulomb(
                    action, CIDensityTimeParity::kEven, pair_charges.Span(),
                    resource, budget.AvailableBytes());
                std::optional<CIRawKramersERI<Scalar>> magnetic;
                if (with_magnetic) {
                  magnetic.emplace(action, CIDensityTimeParity::kOdd,
                                   pair_charges.Span(), resource,
                                   budget.AvailableBytes());
                }
                const auto packed_rows = std::max(
                    coulomb.PairRows(), magnetic ? magnetic->PairRows() : 0);
                const auto packed_columns =
                    std::max(coulomb.PairColumns(),
                             magnetic ? magnetic->PairColumns() : 0);
                // Wider partial sums limit changes from sharding magnetic shell
                // work.
                const auto pair_accumulator_elements =
                    shard && (std::same_as<Scalar, double> ||
                              (kDirac && with_magnetic))
                        ? ArraySizeAdd(
                              coulomb.PayloadBytes(),
                              magnetic ? magnetic->PayloadBytes() : 0) /
                              sizeof(Scalar)
                        : 0UZ;
                auto core = [&] {
                  SpinorMOIntegralWorkspace<Plan, Scalar> workspace(
                      plan, nactive_, 1, resource, policy, scale,
                      SpinorMOIntegralLayout::kDensityPairs, packed_rows,
                      packed_columns,
                      {coulomb.Panels(),
                       magnetic ? magnetic->Panels() : SpinorMODensityPanels{}},
                      pair_accumulator_elements);
                  return coulomb.TransformFrozenCore(
                      workspace, frozen_density, hcore, ca.AsConst(),
                      active_spinor, classical_energy,
                      magnetic ? &*magnetic : nullptr,
                      shard ? shard->Tasks() : JKTaskRange{0, kMaxAllocation});
                }();
                if (shard) {
                  shard->ReducePacked(
                      CollectiveIdentity(*this, reference, active),
                      active_spinor.Storage(), coulomb.Representatives(),
                      magnetic ? magnetic->Representatives()
                               : std::span<Scalar>{},
                      core);
                }
                return emit(
                    [&](std::size_t, auto work) {
                      for (const auto& block : work) {
                        const auto& bra = block.bra;
                        const auto& ket = block.ket;
                        for (auto i = 0UZ; i < bra.size(); ++i) {
                          for (auto j = 0UZ; j < ket.size(); ++j) {
                            const auto ab = bra[i], cd = ket[j];
                            auto value =
                                coulomb.Antisymmetrized(ab.p, ab.q, cd.p, cd.q);
                            if (magnetic) {
                              value += magnetic->Antisymmetrized(ab.p, ab.q,
                                                                 cd.p, cd.q);
                            }
                            block.values.At({i, j}) = value;
                          }
                        }
                      }
                      return core;
                    },
                    base_tile, rows);
              }
            }
            using Workspace = SpinorMOIntegralWorkspace<Plan>;
            Buffer<Spinor> wider_tile;
            std::optional<Workspace> workspace;
            const auto bind = [&](std::size_t sweep_rows) {
              const auto accumulator =
                  std::same_as<Scalar, double>
                      ? ArrayMultiply(sweep_rows, pair_width)
                      : 0UZ;
              workspace.emplace(plan, nactive_, 1, resource, policy, scale,
                                integral_layout, sweep_rows,
                                split_pairs ? pair_width : 0,
                                SpinorMODensityPanelSet{}, accumulator);
            };
            bind(rows);
            auto* collective = shard ? &shard->context : nullptr;
            const auto tasks =
                shard ? shard->Tasks() : JKTaskRange{0, kMaxAllocation};
            auto sweep_rows = rows;
            if (coalesce_rows && rows < output_pairs) {
              const auto output_row = ArrayMultiply(pair_width, sizeof(Spinor));
              const auto row_bytes = ArraySizeAdd(
                  output_row, workspace->CanonicalRowScratchBytes());
              const auto provider_slack = budget.AvailableBytes();
              const auto admit_slack =
                  plan.Limit() -
                  std::min(plan.Limit(), workspace->FrozenCoreAdmittedBytes());
              if (provider_slack > base_tile.size_bytes()) {
                sweep_rows += std::min(
                    {output_pairs - rows,
                     (provider_slack - base_tile.size_bytes()) / row_bytes,
                     admit_slack / row_bytes});
              }
            }
            if (shard) {
              shard->MatchFrame(CollectiveIdentity(*this, reference, active));
              if (coalesce_rows) {
                sweep_rows = collective->MinCount(sweep_rows);
              }
              shard->stage = ShellShard::Stage::kWriting;
            }
            if ((output_pairs - 1) / sweep_rows < (output_pairs - 1) / rows) {
              bool fitted = true;
              CollectivePhase(collective, [&] {
                workspace.reset();
                try {
                  wider_tile = GtoAllocate<Spinor>(
                      resource, ArrayMultiply(sweep_rows, pair_width));
                  bind(sweep_rows);
                } catch (const std::bad_alloc&) {
                  fitted = false;
                } catch (const ArrayError& error) {
                  if (error.Code() != ArrayErrorCode::kWorkspace) {
                    throw;
                  }
                  fitted = false;
                }
              });
              if (collective) {
                fitted = collective->MaxCount(!fitted) == 0;
              }
              if (!fitted) {
                CollectivePhase(collective, [&] {
                  workspace.reset();
                  wider_tile = {};
                  sweep_rows = rows;
                  bind(rows);
                });
              }
            } else {
              sweep_rows = rows;
            }
            cache_shells(*workspace, tasks, sweep_rows);
            auto core = emit(
                [&](std::size_t first, auto work) {
                  if (first == 0) {
                    return workspace
                        ->FrozenCoreAndPairBlocksInto(
                            frozen_density, hcore, ca.AsConst(), active_spinor,
                            work, classical_energy, tasks)
                        .first;
                  }
                  workspace->PairBlocksInto(work_frame, ca.AsConst(), work,
                                            tasks);
                  return 0.;
                },
                wider_tile.Size() ? wider_tile.Span() : base_tile, sweep_rows,
                collective);
            if (collective) {
              collective->Sum(active_spinor.Storage());
              core = collective->Sum(core);
            }
            return core;
          }();
          ProjectBlock<kCertifiedSymmetry>(
              active_spinor.AsConst(), mode_labels, mode_labels,
              {data_.Span().first(pairs), {nactive_, nactive_}});
          return energy;
        }
        auto workspace = ordinary();
        cache_shells(workspace, {0, kMaxAllocation}, rows);
        struct Destination {
          std::span<const std::uint16_t> labels;
          std::span<Scalar> values;
          const std::optional<CIPairRowsTarget<Scalar>>& target;
        } destination{pair_labels,
                      target ? projected.Span() : data_.Span().subspan(pairs),
                      target};
        const SpinorMOPairRowSink emit{
            rows, &destination,
            [](void* opaque, std::size_t first,
               NDArray<const Spinor, 2> block) {
              auto& dest = *static_cast<Destination*>(opaque);
              const auto width = dest.labels.size();
              const auto offset = dest.target ? 0 : first * width;
              const NDArray<Scalar, 2> out(dest.values.subspan(offset),
                                           {block.shape()[0], width});
              ProjectBlock<kCertifiedSymmetry>(
                  block, dest.labels.subspan(first, block.shape()[0]),
                  dest.labels, out);
              if (dest.target) {
                dest.target->write(dest.target->view.source, first,
                                   out.AsConst());
              }
            }};
        const auto energy =
            workspace
                .StreamFrozenCoreAndPairRows(frozen_density, hcore,
                                             ca.AsConst(), active_spinor,
                                             pair_tile, emit, classical_energy)
                .first;
        ProjectBlock<kCertifiedSymmetry>(
            active_spinor.AsConst(), mode_labels, mode_labels,
            {data_.Span().first(pairs), {nactive_, nactive_}});
        return energy;
      } else {
        auto workspace = ordinary();
        const NDArray<Scalar, 2> hactive(data_.Span().first(pairs),
                                         {nactive_, nactive_});
        const auto two_body = data_.Span().subspan(pairs);
        if (sink) {
          return workspace
              .StreamFrozenCoreAndPairRows(frozen_density, hcore, ca.AsConst(),
                                           hactive, pair_tile, *sink,
                                           classical_energy)
              .first;
        }
        if (canonical_pairs_) {
          return workspace
              .FrozenCoreAndPairIntegralsInto(
                  frozen_density, hcore, ca.AsConst(), hactive,
                  {two_body, {output_pairs, output_pairs}}, classical_energy)
              .first;
        }
        // One transformed pair contains LL + SS only for the full Coulomb
        // operator. Truncated RKB and magnetic terms retain explicit kernels.
        const auto full_coulomb = [&] {
          if constexpr (std::same_as<Plan, RkbJKPlan>) {
            return plan.Options().with_ssss && !with_magnetic &&
                   plan.Coulomb() == RkbCoulomb::kFull;
          }
          return true;
        };
        const NDArray<Spinor, 4> eri(two_body,
                                     {nactive_, nactive_, nactive_, nactive_});
        if (mol.coulomb && full_coulomb()) {
          const auto energy = workspace.FrozenCoreInto(
              frozen_density, hcore, ca.AsConst(), hactive, classical_energy);
          const auto execution = local.Policy();
          AO2MOFittedInto(
              mol, GeneralAO2MO(selected, selected, selected, selected), eri,
              resource, budget.AvailableBytes(),
              {execution.max_threads, EinsumThreading::kAuto, execution.blas});
          if constexpr (std::same_as<Plan, RkbJKPlan>) {
            scale *= plan.Contraction(0).factor;
          }
          if (scale != 1.) {
            for (auto& value : two_body) {
              value *= scale;
            }
          }
          return energy;
        }
        return workspace
            .FrozenCoreAndIntegralsInto(frozen_density, hcore, ca.AsConst(),
                                        hactive, eri, classical_energy)
            .first;
      }
    };
    if constexpr (kMolecularProjector) {
      constexpr auto options = Projector::kDiracOptions;
      const RkbJKPlan plan(mol, request, JKAlgorithm::kDirect,
                           RkbHamiltonian<options>{}, resource, local, limit);
      energy_ = transform(plan, 1.,
                          options.interaction != DiracInteraction::kCoulomb);
    } else if constexpr (kDirac) {
      const auto weights = model.CouplingCoefficients();
      const RkbJKPlan plan(mol, request, JKAlgorithm::kDirect,
                           RkbHamiltonian<Model::kDiracOptions>{}, resource,
                           local, limit, weights[0], weights[1]);
      energy_ = transform(plan, 1., weights[1] != 0.);
    } else {
      const JKPlan<Spinor> plan(mol, request, JKAlgorithm::kDirect,
                                GtoSymmetry::kS1, resource, local, limit);
      energy_ = transform(plan, model.CoulombScale(), false);
    }
    if (canonical_pairs_) {
      FinishCanonical<kPartnerProjection>(symmetry, active, allocator, target);
    }
    if (target) {
      streamed_pairs_ = target->view;
    }

    View().Validate();
  }

 public:
  ~CIDenseSpinorInput() = default;
  CIDenseSpinorInput(const CIDenseSpinorInput&) = delete;
  CIDenseSpinorInput& operator=(const CIDenseSpinorInput&) = delete;
  CIDenseSpinorInput(CIDenseSpinorInput&&) = default;
  CIDenseSpinorInput& operator=(CIDenseSpinorInput&&) = delete;

  CIHamiltonianView<Scalar> View() const& {
    const auto pairs = nactive_ * nactive_;
    CIHamiltonianView<Scalar> result{
        {frame_,
         {hamiltonian_, 1},
         {orbitals_, 1},
         indices_.Span().subspan(ncore_),
         0,
         indices_.Span().first(ncore_),
         projection_,
         molecule_state_},
        {data_.Span().first(pairs), {nactive_, nactive_}},
        {},
        electrons_,
        energy_,
        CIOrbitalLayout::kSpinOrbital};
    const auto two_body = data_.Span().subspan(pairs);
    if (streamed_pairs_) {
      result.pair_rows = streamed_pairs_;
    } else if (pair_addresses_.Size()) {
      result.pair_blocks.emplace(two_body, pair_addresses_.Span(),
                                 pair_layout_);
    } else if (canonical_pairs_) {
      const auto count = PairCount(nactive_, PairKind::kAntisymmetric);
      result.pair_integrals.emplace(two_body,
                                    std::array<std::size_t, 2>{count, count});
    } else {
      result.chemists = {two_body, {nactive_, nactive_, nactive_, nactive_}};
    }
    return result;
  }
  CIHamiltonianView<Scalar> View() const&& = delete;

 private:
  static auto CollectiveIdentity(const CIDenseSpinorInput& input,
                                 const SCFResult<Spinor>& reference,
                                 std::span<const std::size_t> active) {
    BasisHash hash;
    for (const auto byte : input.hamiltonian_) {
      hash.Byte(byte);
    }
    const auto symmetry = reference.PointGroupState();
    for (const auto j : active) {
      const auto label = symmetry.Label(j);
      hash.Word(label.irrep);
      hash.Word(label.row);
      if constexpr (std::same_as<typename Symmetry::AntiunitaryType,
                                 RequireTimeReversal>) {
        const auto [partner, sign] = symmetry.KramersPartner(j);
        hash.Word(partner);
        hash.Word(sign < 0);
      }
    }
    const auto hcore = reference.Hcore();
    for (auto i = 0UZ; i < hcore.shape()[0]; ++i) {
      for (auto j = 0UZ; j < hcore.shape()[1]; ++j) {
        const auto z = hcore.At({i, j});
        hash.Word(std::bit_cast<std::uint64_t>(z.real() == 0. ? 0. : z.real()));
        hash.Word(std::bit_cast<std::uint64_t>(z.imag() == 0. ? 0. : z.imag()));
      }
    }
    std::array<std::uint64_t, BasisDigest{}.size()> words;
    std::ranges::copy(hash.Finish(), words.begin());
    return words;
  }

  template <bool project_partners>
  void FinishCanonical(SCFPointGroupStateView symmetry,
                       std::span<const std::size_t> active, Allocator allocator,
                       const std::optional<CIPairRowsTarget<Scalar>>& target) {
    const auto pairs = nactive_ * nactive_;
    const auto output_pairs = PairCount(nactive_, PairKind::kAntisymmetric);
    Buffer<CINativePartner> partners;
    CINativeCovariance mode_covariance, pair_covariance;
    if constexpr (project_partners) {
      partners = GtoAllocate<CINativePartner>(
          allocator, ArraySizeAdd(nactive_, output_pairs));
      const auto mode_map = partners.Span().first(nactive_);
      const auto pair_map = partners.Span().subspan(nactive_);
      PreparePartners(symmetry, active, mode_map, pair_map);
      constexpr bool kConjugate = !CIQuaternionGroup<Group>;
      mode_covariance = {mode_map, kConjugate};
      pair_covariance = {pair_map, kConjugate};
    }
    CIProjectNativeMatrix(
        NDArray<Scalar, 2>(data_.Span().first(pairs), {nactive_, nactive_}),
        mode_covariance);
    if (pair_addresses_.Size()) {
      const CIChargePairBlocks<Scalar> compact{
          data_.Span().subspan(pairs), pair_addresses_.Span(), pair_layout_};
      for (auto g = 0UZ; g < pair_layout_.size(); ++g) {
        const auto& block = pair_layout_[g];
        const auto local_map =
            pair_covariance.partners.empty()
                ? std::span<const CINativePartner>{}
                : pair_covariance.partners.subspan(block.first, block.size);
        // Transposition preserves Hermitian and signed-partner relations.
        CIProjectNativeMatrix(compact.Block(g).TransposeView({1, 0}),
                              {local_map, pair_covariance.conjugate});
      }
    } else if (!target) {
      CIProjectNativeMatrix(NDArray<Scalar, 2>(data_.Span().subspan(pairs),
                                               {output_pairs, output_pairs}),
                            pair_covariance);
    } else if (target->finish_native) {
      target->finish_native(target->view.source, pair_covariance);
    } else {
      target->finish(target->view.source);
    }
  }

  template <class Produce>
  static double ProjectPairBlocks(
      std::span<Spinor> tile, std::span<const SpinorMOPair> indices,
      const std::array<std::size_t, DiagonalGroup::kIrrepCount + 1>& offsets,
      std::size_t rows, CIChargePairBlocks<Scalar> resident,
      std::span<Scalar> projected,
      const std::optional<CIPairRowsTarget<Scalar>>& target,
      bool charged_target, Produce&& produce, ExecutionContext* collective) {
    const auto pairs = indices.size();
    double energy = 0.;
    for (auto first = 0UZ; first < pairs;) {
      const auto count = std::min(rows, pairs - first);
      std::array<SpinorMOPairBlock, DiagonalGroup::kIrrepCount> blocks;
      std::array<CIPairBlockAddress, DiagonalGroup::kIrrepCount> destinations;
      auto used = 0UZ, position = 0UZ;
      CollectivePhase(collective, [&] {
        for (auto label = 0UZ; label + 1 < offsets.size(); ++label) {
          const auto ket = indices.subspan(offsets[label],
                                           offsets[label + 1] - offsets[label]);
          const auto begin =
              std::ranges::lower_bound(ket, first, {}, &SpinorMOPair::address);
          const auto end = std::ranges::lower_bound(ket, first + count, {},
                                                    &SpinorMOPair::address);
          if (begin != end) {
            const std::span<const SpinorMOPair> bra(begin, end);
            const auto elements = bra.size() * ket.size();
            destinations[used] = {label, as<std::size_t>(begin - ket.begin())};
            blocks[used++] = {
                bra,
                ket,
                {tile.subspan(position, elements), {bra.size(), ket.size()}}};
            position += elements;
          }
        }
        const auto work = std::span(blocks).first(used);
        const auto phase_energy = produce(first, work);
        if (first == 0) {
          energy = phase_energy;
        }
      });
      if (collective) {
        collective->Sum(tile.first(position));
      }
      const auto work = std::span(blocks).first(used);
      CollectivePhase(collective, [&] {
        const bool dense_target = target && !charged_target;
        const bool dense_output =
            dense_target || (!target && resident.addresses.empty());
        std::array<std::size_t, DiagonalGroup::kIrrepCount> consumed{};
        for (auto write_first = first; write_first < first + count;) {
          const auto remaining = first + count - write_first;
          const auto write_rows =
              target ? std::min(remaining, target->tile_rows) : remaining;
          const auto write_end = write_first + write_rows;
          const auto out =
              dense_output
                  ? NDArray<Scalar, 2>(
                        target ? projected
                               : resident.values.subspan(write_first * pairs),
                        {write_rows, pairs})
                  : NDArray<Scalar, 2>{};
          if (dense_output) {
            FillInto(out, Scalar{});
          }
          for (auto g = 0UZ; g < used; ++g) {
            const auto& block = work[g];
            const auto ket = block.ket;
            const auto start_row = consumed[g];
            const auto end_row =
                write_end == first + count
                    ? block.bra.size()
                    : as<std::size_t>(
                          std::ranges::lower_bound(block.bra.subspan(start_row),
                                                   write_end, {},
                                                   &SpinorMOPair::address) -
                          block.bra.begin());
            consumed[g] = end_row;
            const auto bra = block.bra.subspan(start_row, end_row - start_row);
            if (bra.empty()) {
              continue;
            }
            const auto [charge, start] = destinations[g];
            const auto& values = block.values;
            if (dense_output) {
              for (auto i = 0UZ; i < bra.size(); ++i) {
                auto* row = out.data() + (bra[i].address - write_first) * pairs;
                for (auto j = 0UZ; j < ket.size(); ++j) {
                  row[ket[j].address] =
                      ProjectAllowed<true>(values.At({start_row + i, j}));
                }
              }
            } else if (charged_target) {
              const NDArray<Scalar, 2> converted(projected,
                                                 {bra.size(), ket.size()});
              for (auto i = 0UZ; i < bra.size(); ++i) {
                for (auto j = 0UZ; j < ket.size(); ++j) {
                  converted.At({i, j}) =
                      ProjectAllowed<true>(values.At({start_row + i, j}));
                }
              }
              target->write_charge(target->view.source, charge,
                                   start + start_row, converted.AsConst());
            } else {
              const auto output = resident.Block(charge);
              for (auto j = 0UZ; j < ket.size(); ++j) {
                for (auto i = 0UZ; i < bra.size(); ++i) {
                  output.At({start + start_row + i, j}) =
                      ProjectAllowed<true>(values.At({start_row + i, j}));
                }
              }
            }
          }
          if (dense_target) {
            target->write(target->view.source, write_first, out.AsConst());
          }
          write_first = write_end;
        }
      });
      first += count;
    }
    return energy;
  }

  void PreparePartners(SCFPointGroupStateView state,
                       std::span<const std::size_t> active,
                       std::span<CINativePartner> modes,
                       std::span<CINativePartner> pairs) {
    for (auto i = 0UZ; i < modes.size(); ++i) {
      if constexpr (CIQuaternionGroup<Group>) {
        // The common phase of the row exchange cancels in each matrix.
        modes[i] = {i ^ 1UZ, false};
      } else {
        const auto [column, sign] = state.KramersPartner(active[i]);
        const auto pos = std::ranges::find(active, column);
        ArrayRequire(pos != active.end(), ArrayErrorCode::kLayout);
        modes[i] = {as<std::size_t>(pos - active.begin()), sign < 0};
      }
    }
    for (auto q = 1UZ, i = 0UZ; q < modes.size(); ++q) {
      for (auto p = 0UZ; p < q; ++p, ++i) {
        const auto [a, sa] = modes[p];
        const auto [b, sb] = modes[q];
        const auto mapped =
            PairIndex(std::max(a, b), std::min(a, b), PairKind::kAntisymmetric);
        const bool negative = (sa != sb) != (a > b);
        if (pair_addresses_.Size()) {
          // All two-spinor charges of the supported double groups are
          // self-dual.
          const auto source = pair_addresses_.Data()[i];
          const auto partner = pair_addresses_.Data()[mapped];
          ArrayRequire(source.block == partner.block, ArrayErrorCode::kLayout);
          pairs[pair_layout_[source.block].first + source.local] = {
              partner.local, negative};
        } else {
          pairs[i] = {mapped, negative};
        }
      }
    }
  }

  template <bool native>
  static bool EqualGenerated(Spinor a, Spinor b) {
    if constexpr (native) {
      return CINativeWithinRoundoff(a, b);
    }
    return CIHamiltonianView<Spinor>::Equal(a, b);
  }

  template <bool native>
  static void ProjectBlock(NDArray<const Spinor, 2> source,
                           std::span<const std::uint16_t> rows,
                           std::span<const std::uint16_t> columns,
                           NDArray<Scalar, 2> output) {
    for (auto i = 0UZ; i < rows.size(); ++i) {
      for (auto j = 0UZ; j < columns.size(); ++j) {
        const auto value = source.At({i, j});
        if (rows[i] != columns[j]) {
          CICheckForbiddenSpinorValue<native>(value);
          output.At({i, j}) = {};
        } else {
          output.At({i, j}) = ProjectAllowed<native>(value);
        }
      }
    }
  }

  template <bool native>
  static Scalar ProjectAllowed(Spinor value) {
    if constexpr (std::is_same_v<Scalar, double>) {
      ArrayRequire(EqualGenerated<native>(value, {value.real(), 0.}),
                   ArrayErrorCode::kLayout);
      return value.real();
    } else {
      return value;
    }
  }

  std::shared_ptr<const MoleOwner> owner_;
  AOFrame frame_;
  std::size_t ncore_, nactive_, electrons_ = 0;
  bool canonical_pairs_;
  CIProjection projection_ =
      kDirac ? CIProjection::kDiracNoPair : CIProjection::kNativeSpinor;
  BasisDigest hamiltonian_{}, orbitals_{}, molecule_state_{};
  double energy_ = 0.;
  std::optional<CIPairRowsView<Scalar>> streamed_pairs_;
  std::array<CIPairBlockLayout, DiagonalGroup::kIrrepCount> pair_layout_{};
  Buffer<CIPairBlockAddress> pair_addresses_;
  Buffer<std::size_t> indices_;
  Buffer<Scalar> data_;
};

template <class Reference>
CIDenseSpinorInput(
    const Reference&, const SCFResult<std::complex<double>>&,
    std::span<const std::size_t>, std::span<const std::size_t>,
    ExecutionContext&,
    SpinorMOIntegralLayout = SpinorMOIntegralLayout::kCanonicalPairs,
    std::optional<CIPairRowsTarget<
        CISpinorIntegralScalar<typename Reference::Model::SymmetryType>>> = {},
    typename CIDenseSpinorInput<typename Reference::Model::Representation,
                                typename Reference::Model::SymmetryType>::
        Transform = CIDenseSpinorInput<
            typename Reference::Model::Representation,
            typename Reference::Model::SymmetryType>::Transform::kAntisymmetric)
    -> CIDenseSpinorInput<typename Reference::Model::Representation,
                          typename Reference::Model::SymmetryType>;

using CIDiracInput = CIDenseSpinorInput<Rkb4C>;
using CINativeSpinorInput = CIDenseSpinorInput<Spinor2C>;

}  // namespace autoqc
#endif  // AUTOQC_CI_RELATIVISTIC_HPP
