#ifndef AUTOQC_MOLE_HPP
#define AUTOQC_MOLE_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "mol/basis.hpp"  // IWYU pragma: export
#include "utils/allocator.hpp"
#include "utils/cast.hpp"

namespace autoqc {

template <std::size_t atoms>
class MoleSpec;
class MoleOwner;
struct CoulombFactors;

// Matches PySCF's declared Bohr/Angstrom conversion for direct input
// comparisons.
inline constexpr double kBohrInAngstrom = 0.52917721092;
enum class LengthUnit : std::uint8_t { kBohr, kAngstrom };
enum class NuclearModel : std::uint8_t { kPoint, kGaussian };
struct NuclearCenter {
  std::array<double, 3> position;
  std::uint32_t charge;
  NuclearModel model;
  // Gaussian charge density Z*(zeta/pi)^(3/2)*exp(-zeta*r^2), in Bohr^-2.
  // Zero for point nuclei. A ghost has charge zero independently of basis Z.
  double zeta;
};
inline constexpr std::size_t kDefaultMoleMaxMemory = 4000;  // Decimal MB.
constexpr std::size_t MoleMemoryBytes(std::size_t max_memory) {
  const auto bytes = ArrayMultiply(max_memory, std::size_t{1000000});
  ArrayRequire(bytes <= kMaxAllocation, ArrayErrorCode::kOverflow);
  return bytes;
}

struct MoleMemory {
  BasisLayoutCounts layout;
  std::size_t payload_bytes;
};
constexpr MoleMemory PlanMoleMemory(std::size_t atoms, std::size_t bases,
                                    BasisLayoutCounts counts) {
  ArrayRequire(atoms > 0, ArrayErrorCode::kLayout);
  const auto offsets = ArraySizeAdd(
      ArraySizeAdd(atoms, 1), ArrayMultiply(3, ArraySizeAdd(counts.shells, 1)));
  auto bytes = ArrayMultiply(
      atoms, sizeof(CenterBasis) + sizeof(NuclearCenter) + sizeof(BasisDigest));
  bytes = ArraySizeAdd(bytes, ArrayMultiply(bases, sizeof(BasisView)));
  bytes = ArraySizeAdd(
      bytes, ArrayMultiply(counts.shells, sizeof(BasisShellInstance)));
  bytes = ArraySizeAdd(bytes, ArrayMultiply(offsets, sizeof(std::size_t)));
  return {counts, bytes};
}

constexpr std::uint64_t MoleElectronCount(
    std::span<const NuclearCenter> centers, std::int64_t charge,
    LengthUnit unit) {
  ArrayRequire(unit <= LengthUnit::kAngstrom, ArrayErrorCode::kLayout);
  std::uint64_t nuclear_charge = 0;
  for (const auto& center : centers) {
    ArrayRequire(center.charge <= 118 &&
                     center.model <= NuclearModel::kGaussian &&
                     std::isfinite(center.zeta) &&
                     (center.model == NuclearModel::kPoint ? center.zeta == 0
                                                           : center.zeta > 0),
                 ArrayErrorCode::kNumeric);
    for (double position : center.position) {
      ArrayRequire(std::isfinite(position) &&
                       (unit == LengthUnit::kBohr ||
                        std::isfinite(position / kBohrInAngstrom)),
                   ArrayErrorCode::kNumeric);
    }
    ArrayRequire(
        nuclear_charge <=
            as<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) -
                center.charge,
        ArrayErrorCode::kOverflow);
    nuclear_charge += center.charge;
  }
  if (charge >= 0) {
    ArrayRequire(as<std::uint64_t>(charge) <= nuclear_charge,
                 ArrayErrorCode::kNumeric);
    return nuclear_charge - as<std::uint64_t>(charge);
  }
  const auto extra = as<std::uint64_t>(-(charge + 1)) + 1;
  ArrayRequire(
      extra <= std::numeric_limits<std::uint64_t>::max() - nuclear_charge,
      ArrayErrorCode::kOverflow);
  return nuclear_charge + extra;
}
constexpr void ConvertCentersToBohr(std::span<NuclearCenter> centers,
                                    LengthUnit unit) {
  for (auto& center : centers) {
    for (double& position : center.position) {
      if (unit == LengthUnit::kAngstrom) {
        position /= kBohrInAngstrom;
      }
      if (position == 0) {
        position = 0.;
      }
    }
  }
}
struct MoleView {
  std::span<const CenterBasis> assignments;
  std::span<const NuclearCenter> centers;
  std::span<const BasisView> bases;
  BasisLayoutView layout;
  std::int64_t charge;
  std::uint64_t electrons;
  BasisDigest layout_hash, state_hash;
  // Resource policy is deliberately excluded from scientific identity.
  std::size_t max_memory = kDefaultMoleMaxMemory;
  // Optional immutable integral source, borrowed for the lifetime of this view.
  const CoulombFactors* coulomb = nullptr;
};

struct MoleIdentity {
  BasisDigest layout, state;
};
// Recompute from immutable fields, independently of the supplied cached hashes.
MoleIdentity IdentifyMole(MoleView input);

// Native AO coordinates and overlap metric; electronic charge and nuclear
// potentials belong to the Hamiltonian. Transformed/RKB frames need new IDs.
enum class AOFrameLayout : std::uint8_t { kNative, kSpinStacked, kRkb };
struct AOFrame {
  BasisDigest identity;
  AoRepresentation representation;
  std::size_t dimension;
  AOFrameLayout layout = AOFrameLayout::kNative;
  double small_component_scale = 1;
  bool operator==(const AOFrame&) const = default;
};
inline AOFrame MakeAOFrame(MoleView molecule, AoRepresentation representation,
                           AOFrameLayout layout = AOFrameLayout::kNative,
                           double small_component_scale = 1) {
  ArrayRequire(representation <= AoRepresentation::kSpinor,
               ArrayErrorCode::kLayout);
  ArrayRequire(layout == AOFrameLayout::kNative ||
                   (layout == AOFrameLayout::kSpinStacked &&
                    representation == AoRepresentation::kSpherical) ||
                   (layout == AOFrameLayout::kRkb &&
                    representation == AoRepresentation::kSpinor),
               ArrayErrorCode::kLayout);
  ArrayRequire(
      std::isfinite(small_component_scale) && small_component_scale > 0 &&
          (layout == AOFrameLayout::kRkb || small_component_scale == 1),
      ArrayErrorCode::kLayout);
  BasisHash hash;
  hash.Text("autoqc-native-ao-frame-v1");
  for (auto byte : molecule.layout_hash) {
    hash.Byte(byte);
  }
  ArrayRequire(molecule.assignments.size() == molecule.centers.size(),
               ArrayErrorCode::kLayout);
  for (std::size_t i = 0; i < molecule.centers.size(); ++i) {
    if (!molecule.assignments[i].HasBasis()) {
      continue;
    }
    const auto slot = molecule.assignments[i].basis_slot;
    ArrayRequire(slot < molecule.bases.size(), ArrayErrorCode::kBounds);
    for (auto byte : molecule.bases[slot].identity.value_hash) {
      hash.Byte(byte);
    }
    for (double position : molecule.centers[i].position) {
      ArrayRequire(std::isfinite(position), ArrayErrorCode::kNumeric);
      hash.Word(std::bit_cast<std::uint64_t>(position == 0 ? 0. : position));
    }
  }
  hash.Word(as<std::uint64_t>(representation));
  auto dimension = molecule.layout.counts.nao[as<std::size_t>(representation)];
  if (layout == AOFrameLayout::kSpinStacked) {
    hash.Text("alpha-then-beta-v1");
    dimension = ArrayMultiply(dimension, 2);
  }
  if (layout == AOFrameLayout::kRkb) {
    hash.Text("restricted-kinetic-balance-v1");
    hash.Word(std::bit_cast<std::uint64_t>(small_component_scale));
    dimension = ArrayMultiply(dimension, 2);
  }
  return {hash.Finish(), representation, dimension, layout,
          small_component_scale};
}

// Owns metadata and geometry. The explicit constructor borrows radial payloads
// and its allocator; Create().Build() owns both through a resource lease.
// MoleView always borrows, and must not outlive this Mole.
class Mole {
 public:
  static constexpr MoleSpec<0> Create();
  static MoleMemory Plan(std::span<const CenterBasis> assignments,
                         std::span<const BasisView> bases);
  Mole(std::span<const CenterBasis> assignments,
       std::span<const BasisView> bases, std::span<const NuclearCenter> centers,
       std::int64_t charge, LengthUnit unit, Allocator allocator,
       std::size_t max_memory = kDefaultMoleMaxMemory);
  Mole(const Mole&) = delete;
  Mole& operator=(const Mole&) = delete;
  ~Mole() = default;
  MoleView View() const&;
  MoleView View() const&& = delete;
  std::size_t NumAtoms() const {
    return assignments_.size();
  }
  std::size_t NumShells() const {
    return counts_.shells;
  }
  std::size_t NumAOs(AoRepresentation representation) const {
    ArrayRequire(representation <= AoRepresentation::kSpinor);
    return counts_.nao[as<std::size_t>(representation)];
  }
  std::size_t MaxMemory() const {
    return max_memory_;
  }
  std::size_t MaxMemoryBytes() const {
    return MoleMemoryBytes(max_memory_);
  }
  // Use this origin for molecule-derived allocations. For a borrowed Mole,
  // the Mole itself must outlive them; built Mole owners can be retained.
  Allocator GetAllocator() const {
    return allocator_;
  }
  // Descriptor-local payload. Owning Mole numerical allocations use the
  // shared ResourceOwner budget instead; backing capacity is separate.
  std::size_t LocalResourceBytes() const {
    return budget_.Stats().live_bytes;
  }
  std::shared_ptr<const MoleOwner> ResourceOwner() const {
    return owner_;
  }
  // Remaining controlled capacity for an owning molecule. The absolute
  // process ceiling comes from the caller and never triggers a collective.
  std::size_t AvailableBytes(std::size_t process_limit) const;
  // Owning snapshot, including when the source uses the low-level borrowed API.
  Mole WithGeometry(std::span<const NuclearCenter> centers,
                    LengthUnit unit) const;
  // A new snapshot; caller chooses the new metadata resource explicitly.
  Mole WithGeometry(std::span<const NuclearCenter> centers, LengthUnit unit,
                    Allocator allocator) const;
  void RequireLayout(BasisLayoutView expected) const;

 private:
  friend class MoleOwner;
  friend class AuxiliaryBasis;
  friend class DF;
  struct Prepared {
    MoleMemory memory;
    std::uint64_t electrons;
  };
  Mole(std::span<const CenterBasis> assignments,
       std::span<const BasisView> bases, std::span<const NuclearCenter> centers,
       std::int64_t charge, LengthUnit unit,
       std::shared_ptr<const MoleOwner> owner, Allocator allocator,
       std::size_t max_memory,
       std::shared_ptr<const CoulombFactors> coulomb = {},
       std::optional<Prepared> prepared = {}, const Mole* snapshot = nullptr);
  // Declared first: vectors and PMR adapter must die before their owner.
  std::shared_ptr<const MoleOwner> owner_;
  std::shared_ptr<const CoulombFactors> coulomb_;
  mutable BudgetAllocator<true> budget_;
  Allocator allocator_;
  std::size_t max_memory_;
  PmrResource resource_;
  std::pmr::vector<CenterBasis> assignments_;
  std::pmr::vector<BasisView> bases_;
  std::pmr::vector<NuclearCenter> centers_;
  std::pmr::vector<BasisShellInstance> shells_;
  std::pmr::vector<std::size_t> offsets_;
  std::pmr::vector<BasisDigest> center_basis_values_;
  BasisLayoutCounts counts_;
  std::int64_t charge_;
  std::uint64_t electrons_ = 0;
  BasisDigest layout_hash_{}, state_hash_{};
};

inline MoleMemory Mole::Plan(std::span<const CenterBasis> assignments,
                             std::span<const BasisView> bases) {
  ArrayRequire(!assignments.empty(), ArrayErrorCode::kLayout);
  for (const auto& basis : bases) {
    ArrayRequire(IdentifyBasis(basis) == basis.identity,
                 ArrayErrorCode::kLayout);
  }
  const auto counts = CountBasisLayout(assignments, bases);
  return PlanMoleMemory(assignments.size(), bases.size(), counts);
}

inline Mole::Mole(std::span<const CenterBasis> assignments,
                  std::span<const BasisView> bases,
                  std::span<const NuclearCenter> centers, std::int64_t charge,
                  LengthUnit unit, Allocator allocator, std::size_t max_memory)
    : Mole(assignments, bases, centers, charge, unit, {}, allocator,
           max_memory) {}

inline Mole::Mole(std::span<const CenterBasis> assignments,
                  std::span<const BasisView> bases,
                  std::span<const NuclearCenter> centers, std::int64_t charge,
                  LengthUnit unit, std::shared_ptr<const MoleOwner> owner,
                  Allocator allocator, std::size_t max_memory,
                  std::shared_ptr<const CoulombFactors> coulomb,
                  std::optional<Prepared> prepared, const Mole* snapshot)
    : owner_(std::move(owner)),
      coulomb_(std::move(coulomb)),
      budget_(allocator, MoleMemoryBytes(max_memory)),
      allocator_(budget_.GetAllocator()),
      max_memory_(max_memory),
      resource_(allocator_),
      assignments_(&resource_),
      bases_(&resource_),
      centers_(&resource_),
      shells_(&resource_),
      offsets_(&resource_),
      center_basis_values_(&resource_),
      charge_(charge) {
  // Only the private owner path can supply immutable payloads already
  // verified by ParseNwchem or Clone. Raw inputs still need the full check.
  if (snapshot) {
    prepared = Prepared{
        PlanMoleMemory(assignments.size(), bases.size(), snapshot->counts_),
        snapshot->electrons_};
  }
  const auto plan = prepared ? prepared->memory
                    : owner_
                        ? PlanMoleMemory(assignments.size(), bases.size(),
                                         CountBasisLayout(assignments, bases))
                        : Plan(assignments, bases);
  counts_ = plan.layout;
  ArrayRequire(centers.size() == assignments.size() &&
               unit <= LengthUnit::kAngstrom);
  electrons_ =
      prepared ? prepared->electrons : MoleElectronCount(centers, charge, unit);
  // Preserve the PMR allocation failure contract even on early rejection.
  if (plan.payload_bytes > allocator_.AvailableBytes()) {
    throw std::bad_alloc{};
  }
  assignments_.assign(assignments.begin(), assignments.end());
  bases_.assign(bases.begin(), bases.end());
  centers_.assign(centers.begin(), centers.end());
  if (snapshot) {
    shells_ = snapshot->shells_;
    offsets_ = snapshot->offsets_;
    center_basis_values_ = snapshot->center_basis_values_;
    layout_hash_ = snapshot->layout_hash_;
    state_hash_ = snapshot->state_hash_;
    allocator_ = allocator;
    return;
  }
  if (!prepared) {
    ConvertCentersToBohr(centers_, unit);
  }
  shells_.resize(counts_.shells);
  const auto atoms = assignments.size();
  const auto shell_offsets = ArraySizeAdd(counts_.shells, 1);
  offsets_.resize(ArraySizeAdd(atoms + 1, ArrayMultiply(3, shell_offsets)));
  const std::span offsets(offsets_);
  FillBasisLayout(
      assignments, bases, shells_, offsets.first(atoms + 1),
      {offsets.subspan(atoms + 1, shell_offsets),
       offsets.subspan(atoms + 1 + shell_offsets, shell_offsets),
       offsets.subspan(atoms + 1 + 2 * shell_offsets, shell_offsets)},
      counts_);
  center_basis_values_.resize(atoms);
  for (std::size_t i = 0; i < atoms; ++i) {
    center_basis_values_[i] =
        assignments[i].HasBasis()
            ? bases[assignments[i].basis_slot].identity.value_hash
            : BasisDigest{};
  }
  const auto identity = IdentifyMole(View());
  layout_hash_ = identity.layout;
  state_hash_ = identity.state;
  if (owner_) {
    allocator_ = allocator;
  }
}

inline MoleIdentity IdentifyMole(MoleView input) {
  ArrayRequire(input.assignments.size() == input.centers.size(),
               ArrayErrorCode::kLayout);
  const auto atoms = input.assignments.size();
  BasisHash layout, state;
  layout.Text("autoqc-mole-layout-v1");
  state.Text("autoqc-mole-state-v1");
  layout.Word(atoms);
  for (std::size_t i = 0; i < atoms; ++i) {
    const auto& assignment = input.assignments[i];
    layout.Word(assignment.element);
    layout.Word(assignment.HasBasis()
                    ? assignment.basis_slot
                    : std::numeric_limits<std::uint64_t>::max());
    if (assignment.HasBasis()) {
      ArrayRequire(assignment.basis_slot < input.bases.size(),
                   ArrayErrorCode::kBounds);
      const auto& basis = input.bases[assignment.basis_slot];
      for (auto byte : basis.identity.layout_hash) {
        layout.Byte(byte);
      }
      for (auto byte : basis.identity.value_hash) {
        state.Byte(byte);
      }
    }
    const auto& center = input.centers[i];
    state.Word(center.charge);
    state.Word(as<std::uint64_t>(center.model));
    state.Word(
        std::bit_cast<std::uint64_t>(center.zeta == 0 ? 0. : center.zeta));
    for (double position : center.position) {
      state.Word(std::bit_cast<std::uint64_t>(position));
    }
  }
  const auto layout_hash = layout.Finish();
  for (auto byte : layout_hash) {
    state.Byte(byte);
  }
  state.Word(std::bit_cast<std::uint64_t>(input.charge));
  return {layout_hash, state.Finish()};
}

inline MoleView Mole::View() const& {
  const auto atoms = assignments_.size(), shell_offsets = counts_.shells + 1;
  const std::span offsets(offsets_);
  const BasisLayoutView layout{
      shells_,
      offsets.first(atoms + 1),
      {offsets.subspan(atoms + 1, shell_offsets),
       offsets.subspan(atoms + 1 + shell_offsets, shell_offsets),
       offsets.subspan(atoms + 1 + 2 * shell_offsets, shell_offsets)},
      counts_,
      center_basis_values_};
  return {assignments_, centers_,     bases_,      layout,      charge_,
          electrons_,   layout_hash_, state_hash_, max_memory_, coulomb_.get()};
}
inline Mole Mole::WithGeometry(std::span<const NuclearCenter> centers,
                               LengthUnit unit, Allocator allocator) const {
  return Mole(assignments_, bases_, centers, charge_, unit, allocator,
              max_memory_);
}
inline void Mole::RequireLayout(BasisLayoutView expected) const {
  const auto actual = View().layout;
  ArrayRequire(actual.counts.nao == expected.counts.nao &&
                   actual.shells.size() == expected.shells.size() &&
                   actual.atom_shell_offsets.size() ==
                       expected.atom_shell_offsets.size() &&
                   actual.center_basis_values.size() ==
                       expected.center_basis_values.size(),
               ArrayErrorCode::kLayout);
  ArrayRequire(std::equal(actual.shells.begin(), actual.shells.end(),
                          expected.shells.begin()) &&
                   std::equal(actual.atom_shell_offsets.begin(),
                              actual.atom_shell_offsets.end(),
                              expected.atom_shell_offsets.begin()) &&
                   std::equal(actual.center_basis_values.begin(),
                              actual.center_basis_values.end(),
                              expected.center_basis_values.begin()),
               ArrayErrorCode::kLayout);
  for (std::size_t r = 0; r < 3; ++r) {
    ArrayRequire(
        actual.ao_loc[r].size() == expected.ao_loc[r].size() &&
            std::equal(actual.ao_loc[r].begin(), actual.ao_loc[r].end(),
                       expected.ao_loc[r].begin()),
        ArrayErrorCode::kLayout);
  }
}

}  // namespace autoqc
#endif  // AUTOQC_MOLE_HPP
