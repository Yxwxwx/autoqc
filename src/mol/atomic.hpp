#ifndef AUTOQC_MOL_ATOMIC_HPP
#define AUTOQC_MOL_ATOMIC_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <new>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "mol/mole_builder.hpp"
#include "mol/selection.hpp"

namespace autoqc {

// Numerical spherical restricted-HF populations, not the Aufbau spin state.
// Reference: PySCF 2.14 NRSRHF data, Phys. Rev. A 101, 012516 (2020).
// ANO column maps were independently matched to our ANO-RCC version 0 payload.
struct AtomicReference {
  std::array<std::uint8_t, 4> electrons;
  std::array<std::string_view, 4> minao_columns;
};
inline constexpr std::array<AtomicReference, 97> kAtomicReferences{{
    {{0, 0, 0, 0}, {"", "", "", ""}},
    {{1, 0, 0, 0}, {"0", "", "", ""}},                      // H
    {{2, 0, 0, 0}, {"1", "", "", ""}},                      // He
    {{3, 0, 0, 0}, {"04", "", "", ""}},                     // Li
    {{4, 0, 0, 0}, {"02", "", "", ""}},                     // Be
    {{4, 1, 0, 0}, {"02", "0", "", ""}},                    // B
    {{4, 2, 0, 0}, {"02", "1", "", ""}},                    // C
    {{4, 3, 0, 0}, {"02", "0", "", ""}},                    // N
    {{4, 4, 0, 0}, {"02", "1", "", ""}},                    // O
    {{4, 5, 0, 0}, {"02", "0", "", ""}},                    // F
    {{4, 6, 0, 0}, {"02", "0", "", ""}},                    // Ne
    {{5, 6, 0, 0}, {"014", "0", "", ""}},                   // Na
    {{6, 6, 0, 0}, {"013", "0", "", ""}},                   // Mg
    {{6, 7, 0, 0}, {"014", "02", "", ""}},                  // Al
    {{6, 8, 0, 0}, {"013", "01", "", ""}},                  // Si
    {{6, 9, 0, 0}, {"013", "02", "", ""}},                  // P
    {{6, 10, 0, 0}, {"013", "01", "", ""}},                 // S
    {{6, 11, 0, 0}, {"013", "01", "", ""}},                 // Cl
    {{6, 12, 0, 0}, {"013", "01", "", ""}},                 // Ar
    {{7, 12, 0, 0}, {"0125", "01", "", ""}},                // K
    {{8, 12, 0, 0}, {"0136", "01", "", ""}},                // Ca
    {{8, 13, 0, 0}, {"0124", "013", "", ""}},               // Sc
    {{8, 12, 2, 0}, {"0124", "01", "0", ""}},               // Ti
    {{8, 12, 3, 0}, {"0123", "01", "1", ""}},               // V
    {{8, 12, 4, 0}, {"0135", "01", "0", ""}},               // Cr
    {{6, 12, 7, 0}, {"012", "01", "1", ""}},                // Mn
    {{6, 12, 8, 0}, {"012", "01", "1", ""}},                // Fe
    {{6, 12, 9, 0}, {"012", "01", "1", ""}},                // Co
    {{6, 12, 10, 0}, {"012", "01", "1", ""}},               // Ni
    {{7, 12, 10, 0}, {"0135", "01", "0", ""}},              // Cu
    {{8, 12, 10, 0}, {"0123", "01", "1", ""}},              // Zn
    {{8, 13, 10, 0}, {"0124", "012", "0", ""}},             // Ga
    {{8, 14, 10, 0}, {"0124", "012", "0", ""}},             // Ge
    {{8, 15, 10, 0}, {"0124", "013", "0", ""}},             // As
    {{8, 16, 10, 0}, {"0124", "013", "0", ""}},             // Se
    {{8, 17, 10, 0}, {"0124", "013", "0", ""}},             // Br
    {{8, 18, 10, 0}, {"0124", "012", "0", ""}},             // Kr
    {{9, 18, 10, 0}, {"01235", "012", "0", ""}},            // Rb
    {{10, 18, 10, 0}, {"01235", "013", "0", ""}},           // Sr
    {{10, 19, 10, 0}, {"01245", "0137", "0", ""}},          // Y
    {{10, 18, 12, 0}, {"01235", "013", "01", ""}},          // Zr
    {{10, 18, 13, 0}, {"01246", "013", "02", ""}},          // Nb
    {{8, 18, 16, 0}, {"0123", "012", "02", ""}},            // Mo
    {{8, 18, 17, 0}, {"0123", "013", "01", ""}},            // Tc
    {{8, 18, 18, 0}, {"0123", "013", "01", ""}},            // Ru
    {{8, 18, 19, 0}, {"0123", "013", "01", ""}},            // Rh
    {{8, 18, 20, 0}, {"0123", "012", "02", ""}},            // Pd
    {{9, 18, 20, 0}, {"01236", "013", "01", ""}},           // Ag
    {{10, 18, 20, 0}, {"01236", "012", "01", ""}},          // Cd
    {{10, 19, 20, 0}, {"01235", "0124", "01", ""}},         // In
    {{10, 20, 20, 0}, {"01234", "0124", "01", ""}},         // Sn
    {{10, 21, 20, 0}, {"01234", "0124", "01", ""}},         // Sb
    {{10, 22, 20, 0}, {"01235", "0124", "01", ""}},         // Te
    {{10, 23, 20, 0}, {"01234", "0124", "01", ""}},         // I
    {{10, 24, 20, 0}, {"01234", "0123", "01", ""}},         // Xe
    {{11, 24, 20, 0}, {"012346", "0123", "01", ""}},        // Cs
    {{12, 24, 20, 0}, {"012345", "0123", "01", ""}},        // Ba
    {{12, 24, 21, 0}, {"012357", "0124", "013", ""}},       // La
    {{12, 24, 22, 0}, {"012345", "0123", "013", ""}},       // Ce
    {{12, 24, 21, 2}, {"012345", "0123", "013", "0"}},      // Pr
    {{12, 24, 20, 4}, {"012346", "0123", "01", "0"}},       // Nd
    {{12, 24, 20, 5}, {"012345", "0123", "01", "0"}},       // Pm
    {{12, 24, 20, 6}, {"012346", "0123", "01", "0"}},       // Sm
    {{12, 24, 20, 7}, {"023146", "0123", "10", "0"}},       // Eu
    {{11, 24, 20, 9}, {"012346", "0123", "01", "0"}},       // Gd
    {{10, 24, 20, 11}, {"01234", "0124", "01", "0"}},       // Tb
    {{10, 24, 20, 12}, {"01234", "0124", "01", "0"}},       // Dy
    {{10, 24, 20, 13}, {"01234", "0123", "01", "0"}},       // Ho
    {{10, 24, 20, 14}, {"01234", "0123", "01", "0"}},       // Er
    {{11, 24, 20, 14}, {"012346", "0123", "01", "0"}},      // Tm
    {{12, 24, 20, 14}, {"012347", "0124", "01", "0"}},      // Yb
    {{12, 25, 20, 14}, {"012345", "01236", "01", "0"}},     // Lu
    {{12, 24, 22, 14}, {"012347", "0123", "014", "0"}},     // Hf
    {{12, 24, 23, 14}, {"012346", "0124", "014", "0"}},     // Ta
    {{10, 24, 26, 14}, {"01234", "0124", "014", "0"}},      // W
    {{10, 24, 27, 14}, {"01234", "0124", "013", "0"}},      // Re
    {{10, 24, 28, 14}, {"01234", "0124", "014", "0"}},      // Os
    {{10, 24, 29, 14}, {"01235", "0124", "013", "0"}},      // Ir
    {{10, 24, 30, 14}, {"01234", "0124", "013", "0"}},      // Pt
    {{11, 24, 30, 14}, {"012346", "0124", "013", "0"}},     // Au
    {{12, 24, 30, 14}, {"012345", "0124", "012", "0"}},     // Hg
    {{12, 25, 30, 14}, {"012345", "01245", "013", "0"}},    // Tl
    {{12, 26, 30, 14}, {"012345", "01246", "013", "1"}},    // Pb
    {{12, 27, 30, 14}, {"012345", "01246", "013", "0"}},    // Bi
    {{12, 28, 30, 14}, {"012345", "01246", "013", "0"}},    // Po
    {{12, 29, 30, 14}, {"012345", "01246", "013", "0"}},    // At
    {{12, 30, 30, 14}, {"012345", "01245", "013", "0"}},    // Rn
    {{13, 30, 30, 14}, {"012345a", "01234", "012", "0"}},   // Fr
    {{14, 30, 30, 14}, {"0123457", "01234", "012", "0"}},   // Ra
    {{14, 30, 31, 14}, {"0123457", "01234", "0124", "0"}},  // Ac
    {{14, 30, 32, 14}, {"0123457", "01234", "0124", "0"}},  // Th
    {{14, 30, 30, 17}, {"0123457", "01234", "012", "02"}},  // Pa
    {{14, 30, 30, 18}, {"0123467", "01235", "012", "02"}},  // U
    {{14, 30, 30, 19}, {"0123457", "01235", "012", "01"}},  // Np
    {{13, 30, 30, 21}, {"0123467", "01235", "012", "02"}},  // Pu
    {{12, 30, 30, 23}, {"012346", "01235", "012", "01"}},   // Am
    {{12, 30, 30, 24}, {"012345", "01234", "012", "01"}},   // Cm
}};

constexpr double AtomicSphericalOccupation(std::uint32_t element, std::size_t l,
                                           std::size_t radial) {
  ArrayRequire(element < kAtomicReferences.size(), ArrayErrorCode::kBackend);
  if (l >= 4) {
    return 0;
  }
  const auto degeneracy = 2 * l + 1;
  const auto electrons =
      static_cast<std::size_t>(kAtomicReferences[element].electrons[l]);
  const auto filled = electrons / (2 * degeneracy);
  return radial < filled
             ? 2.
             : (radial == filled
                    ? static_cast<double>(electrons % (2 * degeneracy)) /
                          static_cast<double>(degeneracy)
                    : 0.);
}

// Neutral atomic configurations used by the local X2CAMF reference (H--Og).
// These are configuration data, distinct from the numerical NRSRHF table.
// Distribute each l population over j=l-1/2,l+1/2 by their degeneracies.
constexpr std::array<double, 7> AtomicDiracPopulations(std::uint32_t element) {
  constexpr std::array<std::array<std::uint8_t, 4>, 119> configurations{{
      {0, 0, 0, 0},     {1, 0, 0, 0},  // H
      {2, 0, 0, 0},                    // HE
      {3, 0, 0, 0},                    // LI
      {4, 0, 0, 0},                    // BE
      {4, 1, 0, 0},                    // B
      {4, 2, 0, 0},                    // C
      {4, 3, 0, 0},                    // N
      {4, 4, 0, 0},                    // O
      {4, 5, 0, 0},                    // F
      {4, 6, 0, 0},                    // NE
      {5, 6, 0, 0},                    // NA
      {6, 6, 0, 0},                    // MG
      {6, 7, 0, 0},                    // AL
      {6, 8, 0, 0},                    // SI
      {6, 9, 0, 0},                    // P
      {6, 10, 0, 0},                   // S
      {6, 11, 0, 0},                   // CL
      {6, 12, 0, 0},                   // AR
      {7, 12, 0, 0},                   // K
      {8, 12, 0, 0},                   // CA
      {8, 12, 1, 0},                   // SC
      {8, 12, 2, 0},                   // TI
      {8, 12, 3, 0},                   // V
      {7, 12, 5, 0},                   // CR
      {8, 12, 5, 0},                   // MN
      {8, 12, 6, 0},                   // FE
      {8, 12, 7, 0},                   // CO
      {8, 12, 8, 0},                   // NI
      {7, 12, 10, 0},                  // CU
      {8, 12, 10, 0},                  // ZN
      {8, 13, 10, 0},                  // GA
      {8, 14, 10, 0},                  // GE
      {8, 15, 10, 0},                  // AS
      {8, 16, 10, 0},                  // SE
      {8, 17, 10, 0},                  // BR
      {8, 18, 10, 0},                  // KR
      {9, 18, 10, 0},                  // RB
      {10, 18, 10, 0},                 // SR
      {10, 18, 11, 0},                 // Y
      {10, 18, 12, 0},                 // ZR
      {9, 18, 14, 0},                  // NB
      {9, 18, 15, 0},                  // MO
      {10, 18, 15, 0},                 // TC
      {9, 18, 17, 0},                  // RU
      {9, 18, 18, 0},                  // RH
      {8, 18, 20, 0},                  // PD
      {9, 18, 20, 0},                  // AG
      {10, 18, 20, 0},                 // CD
      {10, 19, 20, 0},                 // IN
      {10, 20, 20, 0},                 // SN
      {10, 21, 20, 0},                 // SB
      {10, 22, 20, 0},                 // TE
      {10, 23, 20, 0},                 // I
      {10, 24, 20, 0},                 // XE
      {11, 24, 20, 0},                 // CS
      {12, 24, 20, 0},                 // BA
      {12, 24, 21, 0},                 // LA
      {12, 24, 21, 1},                 // CE
      {12, 24, 20, 3},                 // PR
      {12, 24, 20, 4},                 // ND
      {12, 24, 20, 5},                 // PM
      {12, 24, 20, 6},                 // SM
      {12, 24, 20, 7},                 // EU
      {12, 24, 21, 7},                 // GD
      {12, 24, 20, 9},                 // TB
      {12, 24, 20, 10},                // DY
      {12, 24, 20, 11},                // HO
      {12, 24, 20, 12},                // ER
      {12, 24, 20, 13},                // TM
      {12, 24, 20, 14},                // YB
      {12, 24, 21, 14},                // LU
      {12, 24, 22, 14},                // HF
      {12, 24, 23, 14},                // TA
      {12, 24, 24, 14},                // W
      {12, 24, 25, 14},                // RE
      {12, 24, 26, 14},                // OS
      {12, 24, 27, 14},                // IR
      {11, 24, 29, 14},                // PT
      {11, 24, 30, 14},                // AU
      {12, 24, 30, 14},                // HG
      {12, 25, 30, 14},                // TL
      {12, 26, 30, 14},                // PB
      {12, 27, 30, 14},                // BI
      {12, 28, 30, 14},                // PO
      {12, 29, 30, 14},                // AT
      {12, 30, 30, 14},                // RN
      {13, 30, 30, 14},                // FR
      {14, 30, 30, 14},                // RA
      {14, 30, 31, 14},                // AC
      {14, 30, 32, 14},                // TH
      {14, 30, 31, 16},                // PA
      {14, 30, 31, 17},                // U
      {14, 30, 31, 18},                // NP
      {14, 30, 30, 20},                // PU
      {14, 30, 30, 21},                // AM
      {14, 30, 31, 21},                // CM
      {14, 30, 30, 23},                // BK
      {14, 30, 30, 24},                // CF
      {14, 30, 30, 25},                // ES
      {14, 30, 30, 26},                // FM
      {14, 30, 30, 27},                // MD
      {14, 30, 30, 28},                // NO
      {14, 31, 30, 28},                // LR
      {14, 30, 32, 28},                // RF
      {14, 30, 33, 28},                // DB
      {14, 30, 34, 28},                // SG
      {14, 30, 35, 28},                // BH
      {14, 30, 36, 28},                // HS
      {14, 30, 37, 28},                // MT
      {13, 30, 39, 28},                // DS
      {14, 30, 39, 28},                // RG
      {14, 30, 40, 28},                // CN
      {14, 31, 40, 28},                // NH
      {14, 32, 40, 28},                // FL
      {14, 33, 40, 28},                // MC
      {14, 34, 40, 28},                // LV
      {14, 35, 40, 28},                // TS
      {14, 36, 40, 28},                // OG
  }};
  ArrayRequire(element > 0 && element < configurations.size(),
               ArrayErrorCode::kBackend);
  std::array<double, 7> populations{};
  populations[0] = configurations[element][0];
  for (std::size_t l = 1; l < 4; ++l) {
    const auto electrons = static_cast<double>(configurations[element][l]);
    populations[2 * l - 1] =
        electrons * static_cast<double>(l) / static_cast<double>(2 * l + 1);
    populations[2 * l] =
        electrons * static_cast<double>(l + 1) / static_cast<double>(2 * l + 1);
  }
  return populations;
}

// Scoped reference for MINAO/atomic AO targets. The callback must not return
// views, resources or objects borrowing this source. Escaping results use the
// caller's upstream resource, not the temporary allocator passed to consume.
template <class Consume>
decltype(auto) WithMinimalAtomicReference(
    const Mole& molecule, std::span<const std::size_t> center_indices,
    Allocator upstream, std::size_t byte_limit, Consume&& consume) {
  const auto input = molecule.View();
  ArrayRequire(!center_indices.empty(), ArrayErrorCode::kShape);
  std::array<bool, kAtomicReferences.size()> selected{};
  for (std::size_t i = 0; i < center_indices.size(); ++i) {
    const auto center = center_indices[i];
    ArrayRequire(center < input.assignments.size() &&
                     (i == 0 || center_indices[i - 1] < center),
                 ArrayErrorCode::kBounds);
    const auto z = input.assignments[center].element;
    ArrayRequire(z > 0 && z < selected.size(), ArrayErrorCode::kBackend);
    selected[z] = true;
  }
  BudgetAllocator budget(upstream,
                         std::min(byte_limit, molecule.MaxMemoryBytes()));
  const auto allocator = budget.GetAllocator();
  const auto remaining = [&] {
    return budget.Limit() - budget.Stats().live_bytes;
  };
  auto basis = [&] {
    PmrResource resource(allocator);
    auto path = MoleBasisDirectory(&resource);
    const auto& catalog = FindBasis("ano-rcc", 0);
    path.append(catalog.file);
    auto text = ReadBasisText(path.c_str(), allocator, remaining());
    if (!text) {
      throw std::bad_alloc{};
    }
    auto parsed = BasisData::ParseNwchem(
        {text.Value().Data(), text.Value().Size()}, path, allocator);
    if (!parsed) {
      throw std::bad_alloc{};
    }
    ArrayRequire(parsed.Value().View().identity == catalog.Identity(),
                 ArrayErrorCode::kLayout);
    return std::move(parsed).Value();
  }();
  const auto full = basis.View();
  const auto columns = [&](const RadialShell& shell) -> std::string_view {
    return shell.element < selected.size() && selected[shell.element] &&
                   shell.l < 4
               ? kAtomicReferences[shell.element].minao_columns[shell.l]
               : std::string_view{};
  };
  std::size_t shell_count = 0, coefficient_count = 0;
  for (const auto& shell : full.shells) {
    const auto map = columns(shell);
    shell_count = ArraySizeAdd(shell_count, !map.empty());
    coefficient_count =
        ArraySizeAdd(coefficient_count, ArrayMultiply(shell.nprim, map.size()));
  }
  PmrResource resource(allocator);
  std::pmr::vector<RadialShell> shells(shell_count, &resource);
  std::pmr::vector<double> coefficients(coefficient_count, &resource);
  std::size_t si = 0, ci = 0;
  for (auto shell : full.shells) {
    const auto map = columns(shell);
    if (map.empty()) {
      continue;
    }
    auto& out = shells[si++];
    out = shell;
    out.nctr = map.size();
    out.coefficient_offset = ci;
    for (char digit : map) {
      const auto column = static_cast<std::size_t>(
          digit <= '9' ? digit - '0' : digit - 'a' + 10);
      ArrayRequire(column < shell.nctr, ArrayErrorCode::kLayout);
      for (std::size_t p = 0; p < shell.nprim; ++p) {
        coefficients[ci++] = full.coefficients[shell.coefficient_offset +
                                               column * shell.nprim + p];
      }
    }
  }
  BasisView minimal{shells, full.exponents, coefficients, full.identity};
  minimal.identity = IdentifyBasis(minimal);
  std::pmr::vector<CenterBasis> assignments(center_indices.size(), &resource);
  std::pmr::vector<NuclearCenter> nuclei(center_indices.size(), &resource);
  for (std::size_t i = 0; i < center_indices.size(); ++i) {
    const auto center = center_indices[i];
    assignments[i] = {input.assignments[center].element, 0};
    nuclei[i] = input.centers[center];
  }
  const std::array bases{minimal};
  const Mole source(assignments, bases, nuclei, 0, LengthUnit::kBohr, allocator,
                    molecule.MaxMemory());
  return std::forward<Consume>(consume)(source, center_indices, allocator,
                                        remaining());
}

// Isolated center with its original basis and nuclear model; no neighboring
// nuclear potentials. Neutral by default, including a zero-electron ghost.
inline Mole BuildAtomicProblem(const Mole& molecule, std::size_t center,
                               std::int64_t charge = 0) {
  auto input = molecule.View();
  ArrayRequire(center < input.centers.size(), ArrayErrorCode::kBounds);
  input.assignments = input.assignments.subspan(center, 1);
  input.charge = charge;
  return MoleOwner::Snapshot(input, input.centers.subspan(center, 1),
                             LengthUnit::kBohr, molecule.ResourceOwner());
}

// Borrowed-basis counterpart for a scoped numerical preparation. The source
// basis and allocator must outlive the returned atom; no resource is acquired.
inline Mole BuildAtomicProblem(MoleView input, std::size_t center,
                               Allocator allocator, std::int64_t charge = 0) {
  ArrayRequire(
      center < input.centers.size() && center < input.assignments.size(),
      ArrayErrorCode::kBounds);
  return Mole(input.assignments.subspan(center, 1), input.bases,
              input.centers.subspan(center, 1), charge, LengthUnit::kBohr,
              allocator, input.max_memory);
}

template <MolecularEntity entity>
  requires(entity == MolecularEntity::kCenter ||
           entity == MolecularEntity::kAtom)
inline Mole BuildAtomicProblem(const Mole& molecule, MolecularId<entity> center,
                               std::int64_t charge = 0) {
  ValidateMolecularId(molecule.View(), center);
  return BuildAtomicProblem(molecule, center.index, charge);
}

}  // namespace autoqc
#endif  // AUTOQC_MOL_ATOMIC_HPP
