#ifndef AUTOQC_MOL_SELECTION_HPP
#define AUTOQC_MOL_SELECTION_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <new>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "mol/mole_builder.hpp"
#include "utils/ndarray.hpp"

namespace autoqc {

enum class MolecularEntity : std::uint8_t {
  kCenter,
  kAtom,
  kNuclearSource,
  kShell
};
// Scientific snapshot IDs, not interchangeable integer positions. A new
// geometry/charge/basis needs explicit new IDs or a mapping.
template <MolecularEntity entity>
struct MolecularId {
  static_assert(entity <= MolecularEntity::kShell);
  BasisDigest molecule;
  std::size_t index;
  bool operator==(const MolecularId&) const = default;
};
using CenterId = MolecularId<MolecularEntity::kCenter>;
using AtomId = MolecularId<MolecularEntity::kAtom>;
using NuclearSourceId = MolecularId<MolecularEntity::kNuclearSource>;
using BasisShellId = MolecularId<MolecularEntity::kShell>;

template <MolecularEntity entity>
inline MolecularId<entity> MakeMolecularId(MoleView molecule,
                                           std::size_t index) {
  if constexpr (entity == MolecularEntity::kShell) {
    ArrayRequire(index < molecule.layout.shells.size(),
                 ArrayErrorCode::kBounds);
  } else {
    ArrayRequire(
        index < molecule.centers.size() && index < molecule.assignments.size(),
        ArrayErrorCode::kBounds);
    if constexpr (entity != MolecularEntity::kCenter) {
      // Zero-charge entries are geometric/basis centers, not nuclei. A charged
      // nuclear source may explicitly have no attached orbital basis.
      ArrayRequire(molecule.centers[index].charge != 0,
                   ArrayErrorCode::kLayout);
    }
  }
  return {molecule.state_hash, index};
}
inline CenterId MakeCenterId(MoleView molecule, std::size_t index) {
  return MakeMolecularId<MolecularEntity::kCenter>(molecule, index);
}
inline AtomId MakeAtomId(MoleView molecule, std::size_t index) {
  return MakeMolecularId<MolecularEntity::kAtom>(molecule, index);
}
inline NuclearSourceId MakeNuclearSourceId(MoleView molecule,
                                           std::size_t index) {
  return MakeMolecularId<MolecularEntity::kNuclearSource>(molecule, index);
}
inline BasisShellId MakeBasisShellId(MoleView molecule, std::size_t index) {
  return MakeMolecularId<MolecularEntity::kShell>(molecule, index);
}
template <MolecularEntity entity>
inline void ValidateMolecularId(MoleView molecule, MolecularId<entity> id) {
  ArrayRequire(id == MakeMolecularId<entity>(molecule, id.index),
               ArrayErrorCode::kLayout);
}

// Compact owning indices with one shared snapshot identity. Built Mole owners
// are retained; an explicitly borrowed Mole must outlive its derived selection.
template <MolecularEntity entity>
class MolecularSelection {
  static_assert(entity <= MolecularEntity::kShell);

 public:
  using Id = MolecularId<entity>;
  MolecularSelection(const Mole& molecule, std::span<const Id> ids)
      : owner_(molecule.ResourceOwner()), source_(molecule.View().state_hash) {
    ArrayRequire(
        ids.size() <= (entity == MolecularEntity::kShell ? molecule.NumShells()
                                                         : molecule.NumAtoms()),
        ArrayErrorCode::kShape);
    for (const auto& id : ids) {
      ValidateMolecularId(molecule.View(), id);
    }
    Allocate(molecule, ids.size());
    for (std::size_t i = 0; i < ids.size(); ++i) {
      indices_.Span()[i] = ids[i].index;
    }
    // Sort only private, unpublished storage; restore caller order afterward.
    std::ranges::sort(indices_.Span());
    ArrayRequire(
        std::ranges::adjacent_find(indices_.Span()) == indices_.Span().end(),
        ArrayErrorCode::kLayout);
    for (std::size_t i = 0; i < ids.size(); ++i) {
      indices_.Span()[i] = ids[i].index;
    }
  }
  MolecularSelection(const Mole& molecule, std::initializer_list<Id> ids)
      : MolecularSelection(molecule, std::span(ids.begin(), ids.size())) {}
  MolecularSelection(const Mole& molecule, std::string_view element)
      : owner_(molecule.ResourceOwner()), source_(molecule.View().state_hash) {
    const auto z = ElementNumber(element);
    if (!z) {
      throw BasisError(element, 0, 0, 0, "unknown selection element");
    }
    const auto input = molecule.View();
    const auto count = entity == MolecularEntity::kShell
                           ? input.layout.shells.size()
                           : input.centers.size();
    const auto match = [&](std::size_t i) {
      if constexpr (entity == MolecularEntity::kAtom ||
                    entity == MolecularEntity::kNuclearSource) {
        return input.centers[i].charge == z;
      } else {
        const auto center = entity == MolecularEntity::kShell
                                ? input.layout.shells[i].center
                                : i;
        return input.assignments[center].element == z;
      }
    };
    std::size_t selected = 0;
    for (std::size_t i = 0; i < count; ++i) {
      selected = ArraySizeAdd(selected, match(i));
    }
    Allocate(molecule, selected);
    selected = 0;
    for (std::size_t i = 0; i < count; ++i) {
      if (match(i)) {
        indices_.Span()[selected++] = i;
      }
    }
  }
  template <MolecularEntity other>
    requires(entity == MolecularEntity::kCenter &&
             (other == MolecularEntity::kAtom ||
              other == MolecularEntity::kNuclearSource))
  MolecularSelection(const Mole& molecule,
                     const MolecularSelection<other>& input)
      : MolecularSelection(molecule, input.SourceIdentity(), input.Indices()) {}
  MolecularSelection(
      const Mole& molecule,
      const MolecularSelection<MolecularEntity::kCenter>& centers)
    requires(entity == MolecularEntity::kShell)
      : owner_(molecule.ResourceOwner()), source_(molecule.View().state_hash) {
    ArrayRequire(centers.SourceIdentity() == source_, ArrayErrorCode::kLayout);
    const auto offsets = molecule.View().layout.atom_shell_offsets;
    std::size_t count = 0;
    for (const auto center : centers.Indices()) {
      count = ArraySizeAdd(count, offsets[center + 1] - offsets[center]);
    }
    Allocate(molecule, count);
    count = 0;
    for (const auto center : centers.Indices()) {
      for (auto shell = offsets[center]; shell < offsets[center + 1]; ++shell) {
        indices_.Span()[count++] = shell;
      }
    }
  }
  ~MolecularSelection() = default;
  MolecularSelection(const MolecularSelection&) = delete;
  MolecularSelection& operator=(const MolecularSelection&) = delete;
  MolecularSelection Clone(const Mole& molecule) const {
    return MolecularSelection(molecule, source_, indices_.Span());
  }
  BasisDigest SourceIdentity() const {
    return source_;
  }
  std::size_t Size() const {
    return indices_.Size();
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(sizeof(*this), indices_.Span().size_bytes());
  }
  Id At(std::size_t i) const {
    ArrayRequire(i < Size(), ArrayErrorCode::kBounds);
    return {source_, indices_.Span()[i]};
  }
  std::span<const std::size_t> Indices() const& {
    return indices_.Span();
  }
  std::span<const std::size_t> Indices() const&& = delete;

 private:
  MolecularSelection(const Mole& molecule, BasisDigest source,
                     std::span<const std::size_t> indices)
      : owner_(molecule.ResourceOwner()), source_(molecule.View().state_hash) {
    ArrayRequire(source == source_, ArrayErrorCode::kLayout);
    for (const auto i : indices) {
      (void)MakeMolecularId<entity>(molecule.View(), i);
    }
    Allocate(molecule, indices.size());
    std::ranges::copy(indices, indices_.Span().begin());
  }
  void Allocate(const Mole& molecule, std::size_t count) {
    ArrayRequire(ArraySizeAdd(sizeof(*this),
                              ArrayMultiply(count, sizeof(std::size_t))) <=
                     molecule.MaxMemoryBytes(),
                 ArrayErrorCode::kWorkspace);
    auto memory = Buffer<std::size_t>::Create(molecule.GetAllocator(), count);
    if (!memory) {
      throw std::bad_alloc{};
    }
    indices_ = std::move(memory).Value();
  }
  std::shared_ptr<const MoleOwner> owner_;
  BasisDigest source_;
  Buffer<std::size_t> indices_;
};
using CenterSelection = MolecularSelection<MolecularEntity::kCenter>;
using AtomSelection = MolecularSelection<MolecularEntity::kAtom>;
using NuclearSourceSelection =
    MolecularSelection<MolecularEntity::kNuclearSource>;
using BasisShellSelection = MolecularSelection<MolecularEntity::kShell>;
inline CenterSelection SelectCenters(const Mole& molecule,
                                     std::string_view element) {
  return CenterSelection(molecule, element);
}
inline CenterSelection SelectCenters(const Mole& molecule,
                                     std::span<const CenterId> ids) {
  return CenterSelection(molecule, ids);
}
inline CenterSelection SelectCenters(const Mole& molecule,
                                     std::initializer_list<CenterId> ids) {
  return CenterSelection(molecule, ids);
}
inline AtomSelection SelectAtoms(const Mole& molecule,
                                 std::string_view element) {
  return AtomSelection(molecule, element);
}
inline NuclearSourceSelection SelectNuclearSources(const Mole& molecule,
                                                   std::string_view element) {
  return NuclearSourceSelection(molecule, element);
}
template <MolecularEntity entity>
  requires(entity == MolecularEntity::kAtom ||
           entity == MolecularEntity::kNuclearSource)
inline CenterSelection SelectCenters(const Mole& molecule,
                                     const MolecularSelection<entity>& atoms) {
  return CenterSelection(molecule, atoms);
}
inline BasisShellSelection SelectShells(const Mole& molecule,
                                        const CenterSelection& centers) {
  return BasisShellSelection(molecule, centers);
}

struct AOIndex {
  AOFrame frame;
  std::size_t index;
  bool operator==(const AOIndex&) const = default;
};
inline AOIndex MakeAOIndex(MoleView molecule, AoRepresentation representation,
                           std::size_t index) {
  const auto frame = MakeAOFrame(molecule, representation);
  ArrayRequire(index < frame.dimension, ArrayErrorCode::kBounds);
  return {frame, index};
}
struct AOLabel {
  CenterId center;
  BasisShellId shell;
  std::uint32_t l;
  std::size_t contraction, angular;
};
inline AOLabel LabelAO(const Mole& molecule, AOIndex ao) {
  const auto input = molecule.View();
  ArrayRequire(ao.frame == MakeAOFrame(input, ao.frame.representation),
               ArrayErrorCode::kLayout);
  ArrayRequire(ao.index < ao.frame.dimension, ArrayErrorCode::kBounds);
  const auto offsets =
      input.layout.ao_loc[static_cast<std::size_t>(ao.frame.representation)];
  const auto shell = static_cast<std::size_t>(
      std::upper_bound(offsets.begin(), offsets.end(), ao.index) -
      offsets.begin() - 1);
  const auto instance = input.layout.shells[shell];
  const auto radial =
      input.bases[instance.basis_slot].shells[instance.radial_shell];
  const auto angular = AngularSize(radial.l, ao.frame.representation);
  const auto within = ao.index - offsets[shell];
  return {MakeCenterId(input, instance.center), MakeBasisShellId(input, shell),
          radial.l, within / angular, within % angular};
}

class MoleFragment;
// A basis injection/permutation, not a metric orthogonal projector. Into calls
// overwrite, forbid aliases, and allocate nothing. Local frames name the exact
// selected ordering; fragment maps bind the actual child Mole frame.
class AOSelection {
 public:
  AOSelection(const Mole& molecule, AoRepresentation representation,
              std::span<const AOIndex> ids)
      : owner_(molecule.ResourceOwner()),
        parent_(MakeAOFrame(molecule.View(), representation)) {
    ArrayRequire(ids.size() <= parent_.dimension, ArrayErrorCode::kShape);
    for (const auto& id : ids) {
      ArrayRequire(id.frame == parent_ && id.index < parent_.dimension,
                   ArrayErrorCode::kLayout);
    }
    Allocate(molecule, ids.size());
    for (std::size_t i = 0; i < ids.size(); ++i) {
      indices_.Span()[i] = ids[i].index;
    }
    std::ranges::sort(indices_.Span());
    ArrayRequire(
        std::ranges::adjacent_find(indices_.Span()) == indices_.Span().end(),
        ArrayErrorCode::kLayout);
    for (std::size_t i = 0; i < ids.size(); ++i) {
      indices_.Span()[i] = ids[i].index;
    }
    BindSubsetFrame();
  }
  template <MolecularEntity entity>
    requires(entity == MolecularEntity::kCenter ||
             entity == MolecularEntity::kShell)
  AOSelection(const Mole& molecule, const MolecularSelection<entity>& selection,
              AoRepresentation representation)
      : owner_(molecule.ResourceOwner()),
        parent_(MakeAOFrame(molecule.View(), representation)) {
    ArrayRequire(selection.SourceIdentity() == molecule.View().state_hash,
                 ArrayErrorCode::kLayout);
    Expand<entity>(molecule, selection.Indices());
    BindSubsetFrame();
  }
  ~AOSelection() = default;
  AOSelection(const AOSelection&) = delete;
  AOSelection& operator=(const AOSelection&) = delete;
  AOFrame ParentFrame() const {
    return parent_;
  }
  AOFrame LocalFrame() const {
    return local_;
  }
  std::size_t Size() const {
    return indices_.Size();
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(sizeof(*this), indices_.Span().size_bytes());
  }
  std::span<const std::size_t> Indices() const& {
    return indices_.Span();
  }
  std::span<const std::size_t> Indices() const&& = delete;
  template <class T>
  void GatherRowsInto(AOFrame source, NDArray<const T, 2> input,
                      NDArray<T, 2> output) const {
    Copy<false, false>(source, input, output);
  }
  template <class T>
  void EmbedRowsInto(AOFrame source, NDArray<const T, 2> input,
                     NDArray<T, 2> output) const {
    Copy<true, false>(source, input, output);
  }
  template <class T>
  void GatherMatrixInto(AOFrame source, NDArray<const T, 2> input,
                        NDArray<T, 2> output) const {
    Copy<false, true>(source, input, output);
  }
  template <class T>
  void EmbedMatrixInto(AOFrame source, NDArray<const T, 2> input,
                       NDArray<T, 2> output) const {
    Copy<true, true>(source, input, output);
  }

 private:
  friend class MoleFragment;
  AOSelection(const Mole& parent, std::span<const std::size_t> centers,
              AOFrame child)
      : owner_(parent.ResourceOwner()),
        parent_(MakeAOFrame(parent.View(), child.representation)),
        local_(child) {
    ArrayRequire(child.layout == AOFrameLayout::kNative &&
                     child.small_component_scale == 1,
                 ArrayErrorCode::kLayout);
    Expand<MolecularEntity::kCenter>(parent, centers);
    ArrayRequire(local_.dimension == Size(), ArrayErrorCode::kShape);
  }
  void Allocate(const Mole& molecule, std::size_t count) {
    ArrayRequire(ArraySizeAdd(sizeof(*this),
                              ArrayMultiply(count, sizeof(std::size_t))) <=
                     molecule.MaxMemoryBytes(),
                 ArrayErrorCode::kWorkspace);
    auto memory = Buffer<std::size_t>::Create(molecule.GetAllocator(), count);
    if (!memory) {
      throw std::bad_alloc{};
    }
    indices_ = std::move(memory).Value();
  }
  template <MolecularEntity entity>
  void Expand(const Mole& molecule, std::span<const std::size_t> indices) {
    const auto input = molecule.View();
    const auto offsets =
        input.layout.ao_loc[static_cast<std::size_t>(parent_.representation)];
    const auto range = [&](std::size_t i) {
      if constexpr (entity == MolecularEntity::kCenter) {
        ArrayRequire(i < input.centers.size(), ArrayErrorCode::kBounds);
        return std::array{offsets[input.layout.atom_shell_offsets[i]],
                          offsets[input.layout.atom_shell_offsets[i + 1]]};
      } else {
        ArrayRequire(i < input.layout.shells.size(), ArrayErrorCode::kBounds);
        return std::array{offsets[i], offsets[i + 1]};
      }
    };
    std::size_t count = 0;
    for (const auto i : indices) {
      const auto r = range(i);
      count = ArraySizeAdd(count, r[1] - r[0]);
    }
    Allocate(molecule, count);
    count = 0;
    for (const auto i : indices) {
      const auto r = range(i);
      for (auto j = r[0]; j < r[1]; ++j) {
        indices_.Span()[count++] = j;
      }
    }
  }
  void BindSubsetFrame() {
    local_ = parent_;
    local_.dimension = Size();
    bool identity = Size() == parent_.dimension;
    for (std::size_t i = 0; i < Size(); ++i) {
      identity &= indices_.Span()[i] == i;
    }
    if (identity) {
      return;
    }
    BasisHash hash;
    hash.Text("autoqc-native-ao-selection-v1");
    for (const auto byte : parent_.identity) {
      hash.Byte(byte);
    }
    hash.Word(Size());
    for (const auto i : indices_.Span()) {
      hash.Word(i);
    }
    local_.identity = hash.Finish();
  }
  template <bool embed, bool matrix, class T>
  void Copy(AOFrame source, NDArray<const T, 2> input,
            NDArray<T, 2> output) const {
    const auto from = embed ? local_ : parent_, to = embed ? parent_ : local_;
    ArrayRequire(source == from, ArrayErrorCode::kLayout);
    ArrayRequire(
        !input.IsDistributed() && !output.IsDistributed() &&
            !output.IsConjugated() && input.shape()[0] == from.dimension &&
            output.shape()[0] == to.dimension &&
            input.shape()[1] == (matrix ? from.dimension : output.shape()[1]) &&
            (!matrix || output.shape()[1] == to.dimension),
        ArrayErrorCode::kShape);
    ArrayCheckOutput(output, input);
    ArrayCheckScratch(indices_.Span(), input, output);
    ArrayCheckScratch(std::span(this, 1), input, output);
    if constexpr (embed) {
      FillInto(output, T{});
    }
    for (std::size_t i = 0; i < Size(); ++i) {
      const auto a = embed ? i : indices_.Span()[i],
                 b = embed ? indices_.Span()[i] : i;
      for (std::size_t j = 0; j < (matrix ? Size() : output.shape()[1]); ++j) {
        const auto c = matrix && !embed ? indices_.Span()[j] : j;
        const auto d = matrix && embed ? indices_.Span()[j] : j;
        output.At({b, d}) = input.At({a, c});
      }
    }
  }
  std::shared_ptr<const MoleOwner> owner_;
  AOFrame parent_, local_;
  Buffer<std::size_t> indices_;
};
inline AOSelection SelectAOs(
    const Mole& molecule, const CenterSelection& centers,
    AoRepresentation representation = AoRepresentation::kSpherical) {
  return AOSelection(molecule, centers, representation);
}
inline AOSelection SelectAOs(
    const Mole& molecule, const BasisShellSelection& shells,
    AoRepresentation representation = AoRepresentation::kSpherical) {
  return AOSelection(molecule, shells, representation);
}
inline AOSelection SelectAOs(
    const Mole& molecule, std::span<const AOIndex> ids,
    AoRepresentation representation = AoRepresentation::kSpherical) {
  return AOSelection(molecule, representation, ids);
}
inline AOSelection SelectAOs(
    const Mole& molecule, std::initializer_list<AOIndex> ids,
    AoRepresentation representation = AoRepresentation::kSpherical) {
  return AOSelection(molecule, representation,
                     std::span(ids.begin(), ids.size()));
}

enum class FragmentNuclei : std::uint8_t { kSelectedOnly, kGhostEnvironment };
struct FragmentSpec {
  constexpr FragmentSpec(std::int64_t charge, int spin, FragmentNuclei nuclei)
      : charge(charge), spin(spin), nuclei(nuclei) {}
  std::int64_t charge;
  int spin;  // Nalpha-Nbeta reference filling; not a total-spin/SO eigenvalue.
  FragmentNuclei nuclei;
};
class MoleFragment {
 public:
  MoleFragment(const Mole& parent, const CenterSelection& centers,
               FragmentSpec spec)
      : parent_(parent.WithGeometry(parent.View().centers, LengthUnit::kBohr)),
        centers_(centers.Clone(parent_)),
        spec_(spec),
        molecule_(Build(parent_, centers_, spec_)) {
    const auto electrons = molecule_.View().electrons;
    const auto magnitude = static_cast<std::uint64_t>(
        spec.spin < 0 ? -static_cast<std::int64_t>(spec.spin) : spec.spin);
    ArrayRequire(magnitude <= electrons && (electrons - magnitude) % 2 == 0,
                 ArrayErrorCode::kNumeric);
    const auto minority = (electrons - magnitude) / 2;
    electrons_ = {spec.spin >= 0 ? electrons - minority : minority,
                  spec.spin >= 0 ? minority : electrons - minority};
    const auto count = molecule_.NumAtoms();
    auto mapping = Buffer<std::size_t>::Create(parent_.GetAllocator(), count);
    if (!mapping) {
      throw std::bad_alloc{};
    }
    parent_centers_ = std::move(mapping).Value();
    for (std::size_t i = 0; i < count; ++i) {
      parent_centers_.Span()[i] = spec.nuclei == FragmentNuclei::kSelectedOnly
                                      ? centers_.Indices()[i]
                                      : i;
    }
    BasisHash hash;
    hash.Text("autoqc-fragment-electronic-state-v1");
    for (const auto byte : molecule_.View().state_hash) {
      hash.Byte(byte);
    }
    hash.Word(
        std::bit_cast<std::uint64_t>(static_cast<std::int64_t>(spec.spin)));
    identity_ = hash.Finish();
  }
  ~MoleFragment() = default;
  MoleFragment(const MoleFragment&) = delete;
  MoleFragment& operator=(const MoleFragment&) = delete;
  const Mole& Molecule() const& {
    return molecule_;
  }
  const Mole& Molecule() const&& = delete;
  int Spin() const {
    return spec_.spin;
  }
  std::array<std::uint64_t, 2> Electrons() const {
    return electrons_;
  }
  BasisDigest Identity() const {
    return identity_;
  }
  BasisDigest ParentIdentity() const {
    return parent_.View().state_hash;
  }
  std::span<const std::size_t> ParentCenters() const& {
    return parent_centers_.Span();
  }
  std::span<const std::size_t> ParentCenters() const&& = delete;
  CenterId ParentCenter(CenterId child) const {
    ValidateMolecularId(molecule_.View(), child);
    return MakeCenterId(parent_.View(), parent_centers_.Span()[child.index]);
  }
  AOSelection AOs(
      AoRepresentation representation = AoRepresentation::kSpherical) const {
    return AOSelection(parent_, parent_centers_.Span(),
                       MakeAOFrame(molecule_.View(), representation));
  }

 private:
  static Mole Build(const Mole& parent, const CenterSelection& selected,
                    FragmentSpec spec) {
    ArrayRequire(spec.nuclei <= FragmentNuclei::kGhostEnvironment,
                 ArrayErrorCode::kLayout);
    const auto input = parent.View();
    const auto count = spec.nuclei == FragmentNuclei::kSelectedOnly
                           ? selected.Size()
                           : input.centers.size();
    ArrayRequire(count != 0, ArrayErrorCode::kShape);
    PmrResource resource(parent.GetAllocator());
    std::pmr::vector<CenterBasis> assignments(count, &resource);
    std::pmr::vector<NuclearCenter> nuclei(count, &resource);
    std::pmr::vector<unsigned char> keep(&resource);
    if (spec.nuclei == FragmentNuclei::kGhostEnvironment) {
      keep.resize(count);
      for (const auto i : selected.Indices()) {
        keep[i] = 1;
      }
    }
    for (std::size_t i = 0; i < count; ++i) {
      const auto original = spec.nuclei == FragmentNuclei::kSelectedOnly
                                ? selected.Indices()[i]
                                : i;
      assignments[i] = input.assignments[original];
      nuclei[i] = input.centers[original];
      if (spec.nuclei == FragmentNuclei::kGhostEnvironment && !keep[i]) {
        nuclei[i].charge = 0;
      }
    }
    auto child = input;
    child.assignments = assignments;
    child.charge = spec.charge;
    const auto plan = Mole::Plan(child.assignments, child.bases);
    // Temporaries use at least as many bytes as the later center map. Releasing
    // them after Snapshot leaves the map's capacity available without overlap.
    ArrayRequire(plan.payload_bytes <= parent.ResourceOwner()->AvailableBytes(),
                 ArrayErrorCode::kWorkspace);
    return MoleOwner::Snapshot(child, nuclei, LengthUnit::kBohr,
                               parent.ResourceOwner());
  }
  Mole parent_;
  CenterSelection centers_;
  FragmentSpec spec_;
  Mole molecule_;
  std::array<std::uint64_t, 2> electrons_;
  BasisDigest identity_;
  Buffer<std::size_t> parent_centers_;
};
inline MoleFragment MakeFragment(const Mole& molecule,
                                 const CenterSelection& centers,
                                 FragmentSpec spec) {
  return MoleFragment(molecule, centers, spec);
}
inline MoleFragment MakeFragment(const Mole& molecule,
                                 const AtomSelection& atoms,
                                 FragmentSpec spec) {
  return MoleFragment(molecule, SelectCenters(molecule, atoms), spec);
}

}  // namespace autoqc
#endif
