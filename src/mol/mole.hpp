#ifndef AUTOQC_MOLE_HPP
#define AUTOQC_MOLE_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "mol/basis.hpp"  // IWYU pragma: export
#include "utils/allocator.hpp"

namespace autoqc {

template <std::size_t atoms>
class MoleSpec;
class MoleOwner;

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
struct MoleMemory {
  BasisLayoutCounts layout;
  std::size_t payload_bytes;
};
struct MoleView {
  std::span<const CenterBasis> assignments;
  std::span<const NuclearCenter> centers;
  std::span<const BasisView> bases;
  BasisLayoutView layout;
  std::int64_t charge;
  std::uint64_t electrons;
  BasisDigest layout_hash, state_hash;
};

struct MoleIdentity {
  BasisDigest layout, state;
};
// Recompute from immutable fields, independently of the supplied cached hashes.
MoleIdentity IdentifyMole(MoleView input);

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
       std::int64_t charge, LengthUnit unit, Allocator allocator);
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
    return counts_.nao[static_cast<std::size_t>(representation)];
  }
  // Owning snapshot, including when the source uses the low-level borrowed API.
  Mole WithGeometry(std::span<const NuclearCenter> centers,
                    LengthUnit unit) const;
  // A new snapshot; caller chooses the new metadata resource explicitly.
  Mole WithGeometry(std::span<const NuclearCenter> centers, LengthUnit unit,
                    Allocator allocator) const;
  void RequireLayout(BasisLayoutView expected) const;

 private:
  friend class MoleOwner;
  Mole(std::span<const CenterBasis> assignments,
       std::span<const BasisView> bases, std::span<const NuclearCenter> centers,
       std::int64_t charge, LengthUnit unit,
       std::shared_ptr<const MoleOwner> owner, Allocator allocator);
  // Declared first: vectors and PMR adapter must die before their owner.
  std::shared_ptr<const MoleOwner> owner_;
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

}  // namespace autoqc
#endif
