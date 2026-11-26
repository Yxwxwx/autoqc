#ifndef AUTOQC_MP_EQUATIONS_HPP
#define AUTOQC_MP_EQUATIONS_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory_resource>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "cc/equations.hpp"
#include "wick/graph.hpp"
#include "wick/scalar.hpp"
#include "wick/wick.hpp"

namespace autoqc {

enum class MP2Tensor : std::uint8_t {
  kIntegrals,
  kDoubles,
  kOccupiedEnergies,
  kVirtualEnergies,
  kCorrelationEnergy,
  kDoublesResidual,
  kOccupiedBetaEnergies,
  kVirtualBetaEnergies,
  kFockOV,
  kSingles,
  kSinglesEnergy,
  kSinglesResidual,
  kFockOO,
  kFockVV,
  kFockBetaOO,
  kFockBetaVV,
  kOccupiedOwnerEnergies
};
enum class MPOrbitalDomain : std::uint8_t {
  kOccupied = 1,
  kVirtual = 2,
  kOccupiedOwner
};
enum class MP2Block : std::uint8_t {
  kSpinOrbital,
  kRestricted,
  kOppositeSpin,
  kSingles
};

// Host-only, canonical general-spin-orbital MP2 doubles equations. Slots are
// v_ijab=<ij||ab>, t_ijab and real orbital energies; t is antisymmetric in each
// pair. The residual is <Phi_ij^ab|F_N T2 + V_N|Phi>, with T2/4 in full
// indices. Complex V excitation uses conj(v_ijab), not an assumed real s8
// relation. ROHF singles/physical spin-Fock partition and spatial spin-free
// specialization are separate rules, not provided by this canonical doubles
// generator.
inline std::array<TensorEquation, 2> MakeCanonicalMP2Equations(
    std::pmr::memory_resource* resource) {
  const auto index = [](std::uint64_t label, WickOccupation occupation) {
    return WickIndex{label,
                     std::to_underlying(occupation == WickOccupation::kOccupied
                                            ? MPOrbitalDomain::kOccupied
                                            : MPOrbitalDomain::kVirtual),
                     occupation};
  };
  const auto o = [&](std::uint64_t label) {
    return index(label, WickOccupation::kOccupied);
  };
  const auto v = [&](std::uint64_t label) {
    return index(label, WickOccupation::kVirtual);
  };
  const auto id = [](MP2Tensor tensor) { return std::to_underlying(tensor); };
  const std::array external{o(0), o(1), v(2), v(3)};
  const std::array h{o(4), o(5), v(6), v(7)};
  const std::array t{o(8), o(9), v(10), v(11)};
  const std::array projector{
      WickFermion{external[0], WickOperator::kCreation},
      WickFermion{external[1], WickOperator::kCreation},
      WickFermion{external[3], WickOperator::kAnnihilation},
      WickFermion{external[2], WickOperator::kAnnihilation}};
  const std::array excitation{WickFermion{t[2], WickOperator::kCreation},
                              WickFermion{t[3], WickOperator::kCreation},
                              WickFermion{t[1], WickOperator::kAnnihilation},
                              WickFermion{t[0], WickOperator::kAnnihilation}};
  WickTerm energy(resource);
  energy.coefficient = {WickRational{1, 16}, WickRational{}};
  energy.tensors = {{id(MP2Tensor::kIntegrals), h, false, 2},
                    {id(MP2Tensor::kDoubles), t, false, 2}};
  energy.summed_indices.assign(h.begin(), h.end());
  energy.summed_indices.insert(energy.summed_indices.end(), t.begin(), t.end());
  energy.operators = {{h[0], WickOperator::kCreation},
                      {h[1], WickOperator::kCreation},
                      {h[3], WickOperator::kAnnihilation},
                      {h[2], WickOperator::kAnnihilation}};
  energy.operators.insert(energy.operators.end(), excitation.begin(),
                          excitation.end());
  const auto energy_terms = WickVacuumExpectation(energy, resource);

  WickTerm source(resource);
  source.coefficient = {WickRational{1, 4}, WickRational{}};
  source.tensors = {{id(MP2Tensor::kIntegrals), h, true, 2}};
  source.summed_indices.assign(h.begin(), h.end());
  source.operators.assign(projector.begin(), projector.end());
  const std::array h_excitation{WickFermion{h[2], WickOperator::kCreation},
                                WickFermion{h[3], WickOperator::kCreation},
                                WickFermion{h[1], WickOperator::kAnnihilation},
                                WickFermion{h[0], WickOperator::kAnnihilation}};
  source.operators.insert(source.operators.end(), h_excitation.begin(),
                          h_excitation.end());
  auto residual_terms = WickVacuumExpectation(source, resource);
  const std::array occupied_diagonal{o(12)};
  const std::array virtual_diagonal{v(12)};
  for (const auto occupation :
       {WickOccupation::kOccupied, WickOccupation::kVirtual}) {
    const bool occupied = occupation == WickOccupation::kOccupied;
    const auto& diagonal = occupied ? occupied_diagonal : virtual_diagonal;
    const auto k = diagonal[0];
    WickTerm fock(resource);
    fock.coefficient = {WickRational{occupied ? -1 : 1, 4}, WickRational{}};
    fock.tensors = {{id(occupied ? MP2Tensor::kOccupiedEnergies
                                 : MP2Tensor::kVirtualEnergies),
                     diagonal},
                    {id(MP2Tensor::kDoubles), t, false, 2}};
    fock.summed_indices.assign(t.begin(), t.end());
    fock.summed_indices.push_back(k);
    fock.operators.assign(projector.begin(), projector.end());
    fock.operators.push_back(
        {k, occupied ? WickOperator::kAnnihilation : WickOperator::kCreation});
    fock.operators.push_back(
        {k, occupied ? WickOperator::kCreation : WickOperator::kAnnihilation});
    fock.operators.insert(fock.operators.end(), excitation.begin(),
                          excitation.end());
    auto terms = WickVacuumExpectation(fock, resource);
    for (auto& term : terms) {
      residual_terms.push_back(std::move(term));
    }
  }
  return {TensorEquation::FromExpression(
              energy_terms, {id(MP2Tensor::kCorrelationEnergy), {}}, resource),
          TensorEquation::FromExpression(
              residual_terms, {id(MP2Tensor::kDoublesResidual), external},
              resource)};
}

// Spatial closed-shell MP2. Spin-trace the direct/exchange components of
// (1/4) v_ijab t_ijab, retaining the distinct spatial pair symmetry. Integrals
// have chemists axes (i,a,j,b); amplitudes have axes (i,j,a,b), no pair
// weights.
inline std::array<TensorEquation, 2> MakeRestrictedMP2Equations(
    std::pmr::memory_resource* resource, bool owner_tile = false) {
  const WickIndex i{
      0,
      std::to_underlying(owner_tile ? MPOrbitalDomain::kOccupiedOwner
                                    : MPOrbitalDomain::kOccupied),
      WickOccupation::kOccupied};
  const WickIndex j{1, std::to_underlying(MPOrbitalDomain::kOccupied),
                    i.occupation};
  const WickIndex a{2, std::to_underlying(MPOrbitalDomain::kVirtual),
                    WickOccupation::kVirtual};
  const WickIndex b{3, a.space, a.occupation};
  const std::array direct_g{i, a, j, b}, exchange_g{i, b, j, a};
  const std::array direct_t{i, j, a, b}, exchange_t{i, j, b, a};
  const auto id = [](MP2Tensor tensor) { return std::to_underlying(tensor); };
  WickExpression energy(resource), residual(resource);
  // Four explicit spin slots: occupied i/j and virtual a/b. Only terms whose
  // spin Kronecker deltas survive contribute, with exact T2 normalization.
  for (unsigned spin = 0; spin < 16; ++spin) {
    const bool si = (spin & 1U) != 0, sj = (spin & 2U) != 0;
    const bool sa = (spin & 4U) != 0, sb = (spin & 8U) != 0;
    const bool direct = si == sa && sj == sb;
    const bool exchange = si == sb && sj == sa;
    for (unsigned left = 0; left < 2; ++left) {
      for (unsigned right = 0; right < 2; ++right) {
        if (!(left == 0 ? direct : exchange) ||
            !(right == 0 ? direct : exchange)) {
          continue;
        }
        WickTerm term(resource);
        term.coefficient = {WickRational{left == right ? 1 : -1, 4},
                            WickRational{}};
        term.summed_indices.assign(direct_t.begin(), direct_t.end());
        term.tensors = {
            {id(MP2Tensor::kIntegrals), left == 0 ? direct_g : exchange_g},
            {id(MP2Tensor::kDoubles), right == 0 ? direct_t : exchange_t}};
        energy.push_back(std::move(term));
      }
    }
  }
  WickTerm source(resource);
  source.tensors = {{id(MP2Tensor::kIntegrals), direct_g, true}};
  residual.push_back(std::move(source));
  const std::array energy_axes{i, j, a, b};
  for (std::size_t axis = 0; axis < energy_axes.size(); ++axis) {
    WickTerm term(resource);
    term.coefficient = {WickRational{axis < 2 ? -1 : 1}, WickRational{}};
    term.tensors = {
        {id(MP2Tensor::kDoubles), direct_t},
        {id(axis == 0 && owner_tile ? MP2Tensor::kOccupiedOwnerEnergies
            : axis < 2              ? MP2Tensor::kOccupiedEnergies
                                    : MP2Tensor::kVirtualEnergies),
         std::span<const WickIndex>(energy_axes).subspan(axis, 1)}};
    residual.push_back(std::move(term));
  }
  return {TensorEquation::FromExpression(
              energy, {id(MP2Tensor::kCorrelationEnergy), {}}, resource),
          TensorEquation::FromExpression(
              residual, {id(MP2Tensor::kDoublesResidual), direct_t}, resource)};
}

// Opposite-spin UHF block: distinct alpha/beta index domains, even when
// dimensions happen to match. No exchange or extra summation multiplicity.
inline std::array<TensorEquation, 2> MakeOppositeSpinMP2Equations(
    std::pmr::memory_resource* resource) {
  const WickIndex i{0, 1, WickOccupation::kOccupied, WickSpin::kAlpha};
  const WickIndex j{1, 1, WickOccupation::kOccupied, WickSpin::kBeta};
  const WickIndex a{2, 2, WickOccupation::kVirtual, WickSpin::kAlpha};
  const WickIndex b{3, 2, WickOccupation::kVirtual, WickSpin::kBeta};
  const std::array g{i, a, j, b}, t{i, j, a, b};
  const auto id = [](MP2Tensor tensor) { return std::to_underlying(tensor); };
  WickTerm energy(resource);
  energy.tensors = {{id(MP2Tensor::kIntegrals), g},
                    {id(MP2Tensor::kDoubles), t}};
  energy.summed_indices.assign(t.begin(), t.end());
  std::array<WickTerm, 5> residual{WickTerm(resource), WickTerm(resource),
                                   WickTerm(resource), WickTerm(resource),
                                   WickTerm(resource)};
  residual[0].tensors = {{id(MP2Tensor::kIntegrals), g, true}};
  const std::array<std::array<WickIndex, 1>, 4> epsilon_axes{
      {{i}, {j}, {a}, {b}}};
  const std::array epsilon_ids{
      MP2Tensor::kOccupiedEnergies, MP2Tensor::kOccupiedBetaEnergies,
      MP2Tensor::kVirtualEnergies, MP2Tensor::kVirtualBetaEnergies};
  for (std::size_t n = 0; n < 4; ++n) {
    residual[n + 1].coefficient = {WickRational(n < 2 ? -1 : 1),
                                   WickRational{}};
    residual[n + 1].tensors = {{id(epsilon_ids[n]), epsilon_axes[n]},
                               {id(MP2Tensor::kDoubles), t}};
  }
  const std::array<WickTerm, 1> source{std::move(energy)};
  return {TensorEquation::FromExpression(
              source, {id(MP2Tensor::kCorrelationEnergy), {}}, resource),
          TensorEquation::FromExpression(
              residual, {id(MP2Tensor::kDoublesResidual), t}, resource)};
}

inline std::array<TensorEquation, 2> MakeSemiCanonicalMP2SinglesEquations(
    std::pmr::memory_resource* resource) {
  const auto i = WickIndex{0, std::to_underlying(MPOrbitalDomain::kOccupied),
                           WickOccupation::kOccupied};
  const auto a = WickIndex{1, std::to_underlying(MPOrbitalDomain::kVirtual),
                           WickOccupation::kVirtual};
  const std::array axes{i, a};
  const std::array occupied{i}, virtuals{a};
  const auto id = [](MP2Tensor tensor) { return std::to_underlying(tensor); };
  WickTerm energy(resource);
  energy.summed_indices.assign(axes.begin(), axes.end());
  energy.tensors = {{id(MP2Tensor::kFockOV), axes},
                    {id(MP2Tensor::kSingles), axes}};
  std::array<WickTerm, 3> residual{WickTerm(resource), WickTerm(resource),
                                   WickTerm(resource)};
  residual[0].tensors = {{id(MP2Tensor::kFockOV), axes, true}};
  residual[1].coefficient = {WickRational(-1), WickRational{}};
  residual[1].tensors = {{id(MP2Tensor::kSingles), axes},
                         {id(MP2Tensor::kOccupiedEnergies), occupied}};
  residual[2].tensors = {{id(MP2Tensor::kSingles), axes},
                         {id(MP2Tensor::kVirtualEnergies), virtuals}};
  const std::array source{std::move(energy)};
  return {TensorEquation::FromExpression(
              source, {id(MP2Tensor::kSinglesEnergy), {}}, resource),
          TensorEquation::FromExpression(
              residual, {id(MP2Tensor::kSinglesResidual), axes}, resource)};
}

// H0 contains the physical oo/vv Fock blocks; ov stays in V. No
// diagonalization/gauge choice enters the residual or its derivatives.
inline std::array<TensorEquation, 2> MakeBlockFockMP2Equations(
    MP2Block block, std::pmr::memory_resource* resource) {
  ArrayRequire(block <= MP2Block::kSingles, ArrayErrorCode::kExpression);
  ArrayRequire(resource != nullptr, ArrayErrorCode::kWorkspace);
  auto equations = [&] {
    switch (block) {
      case MP2Block::kSpinOrbital:
        return MakeCanonicalMP2Equations(resource);
      case MP2Block::kRestricted:
        return MakeRestrictedMP2Equations(resource);
      case MP2Block::kOppositeSpin:
        return MakeOppositeSpinMP2Equations(resource);
      case MP2Block::kSingles:
        return MakeSemiCanonicalMP2SinglesEquations(resource);
    }
    throw ArrayError{ArrayErrorCode::kExpression};
  }();
  const auto output = equations[1].Output();
  const auto axes = output.indices;
  const auto id = [](MP2Tensor tensor) { return std::to_underlying(tensor); };
  auto residual = TensorEquation::Generate(output, resource, [&](auto emit) {
    std::array<WickIndex, 4> source_axes{};
    std::ranges::copy(axes, source_axes.begin());
    if (block == MP2Block::kRestricted || block == MP2Block::kOppositeSpin) {
      std::swap(source_axes[1], source_axes[2]);
    }
    WickTerm source(resource);
    source.tensors = {{id(block == MP2Block::kSingles ? MP2Tensor::kFockOV
                                                      : MP2Tensor::kIntegrals),
                       std::span(source_axes).first(axes.size()), true}};
    emit(source);
    for (std::size_t axis = 0; axis < axes.size(); ++axis) {
      auto dummy = axes[axis];
      dummy.label = axes.size() + axis;
      const bool occupied = dummy.occupation == WickOccupation::kOccupied;
      const bool beta = dummy.spin == WickSpin::kBeta;
      const auto fock =
          occupied ? (beta ? MP2Tensor::kFockBetaOO : MP2Tensor::kFockOO)
                   : (beta ? MP2Tensor::kFockBetaVV : MP2Tensor::kFockVV);
      std::array<WickIndex, 4> t{};
      std::ranges::copy(axes, t.begin());
      t[axis] = dummy;
      const std::array f = occupied ? std::array{dummy, axes[axis]}
                                    : std::array{axes[axis], dummy};
      WickTerm term(resource);
      term.coefficient = {WickRational{occupied ? -1 : 1}, WickRational{}};
      term.summed_indices = {dummy};
      term.tensors = {{id(fock), f},
                      {id(block == MP2Block::kSingles ? MP2Tensor::kSingles
                                                      : MP2Tensor::kDoubles),
                       std::span(t).first(axes.size())}};
      emit(term);
    }
  });
  return {std::move(equations[0]), std::move(residual)};
}

// Connected cluster coefficients parameterize the intermediate-normalized RS
// wavefunction exp(T(lambda))|Phi>. This is a host algebra backend, not a
// change of the reference family or a truncation of disconnected RS states.
struct MPAmplitudeOrder {
  std::size_t order = 0;
  std::size_t rank = 0;
  bool operator==(const MPAmplitudeOrder&) const = default;
};
enum class MPSeriesTensor : std::uint64_t {
  kAmplitude = 0x5000000000000000ULL,
  kSource = 0x6000000000000000ULL,
  kMoment = 0x7000000000000000ULL,
  kFockAction = 0x8000000000000000ULL
};
enum class MPSeriesMoment : std::uint8_t { kOverlap, kFock, kPerturbation };

// Refine each ephemeral term before the aggregate grows: repeated equivalent
// disconnected products otherwise exhaust metadata before a later Coalesce.
template <class Emit>
inline void EmitMPSeriesTerm(const WickTerm& term,
                             std::span<const WickIndex> output,
                             std::pmr::memory_resource* resource, Emit emit) {
  ArrayRequire(resource != nullptr, ArrayErrorCode::kWorkspace);
  const auto borrow = [&](const TensorEquationTerm& normalized) {
    WickTerm source(resource);
    source.coefficient = normalized.Coefficient();
    source.tensors.assign(normalized.Inputs().begin(),
                          normalized.Inputs().end());
    source.summed_indices.assign(normalized.ReductionIndices().begin(),
                                 normalized.ReductionIndices().end());
    source.summed_indices.insert(source.summed_indices.end(),
                                 normalized.DimensionFactors().begin(),
                                 normalized.DimensionFactors().end());
    source.deltas.assign(normalized.OutputConstraints().begin(),
                         normalized.OutputConstraints().end());
    return source;
  };
  std::optional normalized{WickNormalizeEquationTerm(term, output, resource)};
  if (normalized->Coefficient() == WickExactScalar{}) {
    return;
  }
  for (std::size_t round = 1; round < 8; ++round) {
    const auto source = borrow(*normalized);
    auto next = WickNormalizeEquationTerm(source, output, resource);
    const bool fixed = next.SameForm(*normalized) &&
                       next.Coefficient() == normalized->Coefficient();
    normalized.emplace(std::move(next));
    if (normalized->Coefficient() == WickExactScalar{}) {
      return;
    }
    if (fixed) {
      break;
    }
  }
  emit(borrow(*normalized));
}

constexpr std::uint64_t MPAmplitudeTensor(MPAmplitudeOrder amplitude) {
  const auto [order, rank] = amplitude;
  ArrayRequire(order > 0 && rank > 0 && rank <= ArraySizeAdd(order, 1),
               ArrayErrorCode::kExpression);
  auto a = order - 1, b = ArraySizeAdd(order, 2);
  (a % 2 == 0 ? a : b) /= 2;
  const auto offset = ArraySizeAdd(ArrayMultiply(a, b), rank - 1);
  ArrayRequire(offset < std::to_underlying(MPSeriesTensor::kSource) -
                            std::to_underlying(MPSeriesTensor::kAmplitude),
               ArrayErrorCode::kOverflow);
  return std::to_underlying(MPSeriesTensor::kAmplitude) + offset;
}

// The block-Fock commutator is linear at every perturbation order. Keeping
// this as a generated equation also preserves its complex JVP/VJP boundary.
inline TensorEquation MakeMPFockActionEquation(
    MPAmplitudeOrder amplitude, std::pmr::memory_resource* resource) {
  ArrayRequire(resource != nullptr, ArrayErrorCode::kWorkspace);
  const auto id = MPAmplitudeTensor(amplitude);
  const auto arity = ArrayMultiply(2, amplitude.rank);
  std::pmr::vector<WickIndex> output(resource);
  for (std::size_t p = 0; p < arity; ++p) {
    output.push_back(CCOrbitalIndex(p, p < amplitude.rank));
  }
  return TensorEquation::Generate(
      {std::to_underlying(MPSeriesTensor::kFockAction) + id -
           std::to_underlying(MPSeriesTensor::kAmplitude),
       output},
      resource, [&](auto emit) {
        for (std::size_t p = 0; p < arity; ++p) {
          const bool occupied = p < amplitude.rank;
          const auto dummy = CCOrbitalIndex(arity, occupied);
          std::pmr::vector<WickIndex> axes(output, resource);
          axes[p] = dummy;
          const auto f = occupied ? std::array{dummy, output[p]}
                                  : std::array{output[p], dummy};
          WickTerm term(resource);
          term.coefficient = {WickRational{occupied ? -1 : 1}, WickRational{}};
          term.summed_indices = {dummy};
          term.tensors = {
              {std::to_underlying(CCTensor::kFock) + (occupied ? 0 : 3), f},
              {id, axes, false, amplitude.rank}};
          EmitMPSeriesTerm(term, output, resource, emit);
        }
      });
}

// F0 has only oo/vv blocks: [F0,T] is a pure excitation and commutes with T.
// Hence the order-m equation is [F0,T_m]+[lambda^(m-1)](W exp(T))_connected=0.
// All source operands are lower-order connected amplitudes, never a dense u_m.
inline TensorEquation MakeMPSourceEquation(
    MPAmplitudeOrder amplitude, std::pmr::memory_resource* resource) {
  ArrayRequire(resource != nullptr, ArrayErrorCode::kWorkspace);
  const auto output_id = MPAmplitudeTensor(amplitude) +
                         std::to_underlying(MPSeriesTensor::kSource) -
                         std::to_underlying(MPSeriesTensor::kAmplitude);
  std::pmr::vector<std::size_t> ranks(resource);
  for (std::size_t rank = 1; rank <= amplitude.order; ++rank) {
    ranks.push_back(rank);
  }
  // shortcut: grade filtering follows the finite CC expansion; prune tuples
  // earlier when higher-order preparation exceeds its host budget.
  const auto cc = MakeCanonicalCCEquation(ranks, amplitude.rank, resource);
  return TensorEquation::Generate(
      {output_id, cc.Output().indices}, resource, [&](auto emit) {
        for (const auto& term : cc.Terms()) {
          bool perturbation = false;
          for (const auto& input : term.Inputs()) {
            const auto id = input.tensor;
            perturbation |= (id >= std::to_underlying(CCTensor::kInteraction) &&
                             id < std::to_underlying(CCTensor::kProjected)) ||
                            id == std::to_underlying(CCTensor::kFock) + 1 ||
                            id == std::to_underlying(CCTensor::kFock) + 2;
          }
          if (!perturbation) {
            continue;
          }
          WickTerm source(resource);
          source.coefficient = term.Coefficient();
          source.tensors.assign(term.Inputs().begin(), term.Inputs().end());
          source.summed_indices.assign(term.ReductionIndices().begin(),
                                       term.ReductionIndices().end());
          source.summed_indices.insert(source.summed_indices.end(),
                                       term.DimensionFactors().begin(),
                                       term.DimensionFactors().end());
          source.deltas.assign(term.OutputConstraints().begin(),
                               term.OutputConstraints().end());
          const auto grade = [&](auto&& self, std::size_t at,
                                 std::size_t remaining) -> void {
            if (at == source.tensors.size()) {
              if (!remaining) {
                EmitMPSeriesTerm(source, cc.Output().indices, resource, emit);
              }
              return;
            }
            const auto original = term.Inputs()[at].tensor;
            if (original >= std::to_underlying(CCTensor::kFock)) {
              self(self, at + 1, remaining);
              return;
            }
            ArrayRequire(original > std::to_underlying(CCTensor::kCluster),
                         ArrayErrorCode::kExpression);
            const auto rank = original - std::to_underlying(CCTensor::kCluster);
            for (std::size_t order = std::max(1UZ, rank - 1);
                 order <= remaining; ++order) {
              source.tensors[at].tensor = MPAmplitudeTensor({order, rank});
              self(self, at + 1, remaining - order);
            }
          };
          grade(grade, 0, amplitude.order - 1);
        }
      });
}

// Moments of factored u_a=[lambda^a]exp(T(lambda))|Phi>. Expanding the
// operator products at build time retains disconnected contributions without
// materializing a full high-rank wavefunction tensor in numerical execution.
inline TensorEquation MakeMPMomentEquation(
    MPSeriesMoment moment, std::size_t bra_order, std::size_t ket_order,
    std::pmr::memory_resource* resource) {
  ArrayRequire(resource != nullptr && bra_order > 0 && ket_order > 0,
               ArrayErrorCode::kExpression);
  ArrayRequire(moment <= MPSeriesMoment::kPerturbation,
               ArrayErrorCode::kExpression);
  (void)MPAmplitudeTensor({std::max(bra_order, ket_order), 1});
  const auto products = [&](std::size_t order, auto emit) {
    std::pmr::vector<MPAmplitudeOrder> factors(resource);
    const auto choose = [&](auto&& self, std::size_t remaining,
                            MPAmplitudeOrder first,
                            WickRational weight) -> void {
      if (!remaining) {
        emit(std::span<const MPAmplitudeOrder>(factors), weight);
        return;
      }
      for (std::size_t grade = first.order; grade <= remaining; ++grade) {
        for (std::size_t rank = grade == first.order ? first.rank : 1;
             rank <= grade + 1; ++rank) {
          const MPAmplitudeOrder next{grade, rank};
          std::size_t multiplicity = 1;
          for (auto i = factors.size(); i > 0 && factors[i - 1] == next; --i) {
            ++multiplicity;
          }
          factors.push_back(next);
          self(self, remaining - grade, next,
               weight / WickRational(static_cast<std::int64_t>(multiplicity)));
          factors.pop_back();
        }
      }
    };
    choose(choose, order, {1, 1}, WickRational{1});
  };
  return TensorEquation::Generate(
      {std::to_underlying(MPSeriesTensor::kMoment) + std::to_underlying(moment),
       {}},
      resource, [&](auto emit) {
        products(bra_order, [&](auto bra, auto bra_weight) {
          products(ket_order, [&](auto ket, auto ket_weight) {
            std::size_t bra_rank = 0, ket_rank = 0;
            for (const auto f : bra) {
              bra_rank = ArraySizeAdd(bra_rank, f.rank);
            }
            for (const auto f : ket) {
              ket_rank = ArraySizeAdd(ket_rank, f.rank);
            }
            const auto first_body =
                moment == MPSeriesMoment::kOverlap ? 0UZ : 1UZ;
            const auto last_body =
                moment == MPSeriesMoment::kPerturbation ? 2UZ : first_body;
            for (auto body = first_body; body <= last_body; ++body) {
              for (std::size_t block = 0; block < (1UZ << (2 * body));
                   ++block) {
                if (body == 1 && ((moment == MPSeriesMoment::kFock) !=
                                  (block == 0 || block == 3))) {
                  continue;
                }
                const auto arity = 2 * body;
                std::size_t creators = 0;
                for (std::size_t p = 0; p < arity; ++p) {
                  const bool occupied = !(block & (1UZ << p));
                  creators += (p < body) != occupied;
                }
                if (ArraySizeAdd(ArrayMultiply(ket_rank, 2), creators) !=
                    ArraySizeAdd(ArrayMultiply(bra_rank, 2),
                                 arity - creators)) {
                  continue;
                }
                WickTerm term(resource);
                term.coefficient = {bra_weight * ket_weight, WickRational{}};
                std::pmr::vector<WickIndex> indices(resource);
                indices.reserve(ArraySizeAdd(
                    ArrayMultiply(ArraySizeAdd(bra_rank, ket_rank), 2), arity));
                std::pmr::vector<WickFermion> word(resource);
                std::pmr::vector<std::size_t> owners(resource);
                const auto append = [&](MPAmplitudeOrder f, bool adjoint,
                                        std::size_t owner) {
                  const auto begin = indices.size();
                  for (std::size_t p = 0; p < 2 * f.rank; ++p) {
                    indices.push_back(
                        CCOrbitalIndex(indices.size(), p < f.rank));
                  }
                  const auto axes = std::span<const WickIndex>(indices).subspan(
                      begin, 2 * f.rank);
                  term.tensors.push_back(
                      {MPAmplitudeTensor(f), axes, adjoint, f.rank});
                  for (std::size_t p = 1; p <= f.rank; ++p) {
                    const auto factor =
                        WickRational(static_cast<std::int64_t>(p));
                    term.coefficient.real =
                        term.coefficient.real / factor / factor;
                  }
                  for (std::size_t p = 0; p < f.rank; ++p) {
                    word.push_back({axes[p + (adjoint ? 0 : f.rank)],
                                    WickOperator::kCreation});
                    owners.push_back(owner);
                  }
                  for (std::size_t p = f.rank; p-- > 0;) {
                    word.push_back({axes[p + (adjoint ? f.rank : 0)],
                                    WickOperator::kAnnihilation});
                    owners.push_back(owner);
                  }
                };
                std::size_t owner = 0;
                for (auto i = bra.size(); i-- > 0;) {
                  append(bra[i], true, ++owner);
                }
                if (body) {
                  const auto begin = indices.size();
                  for (std::size_t p = 0; p < arity; ++p) {
                    indices.push_back(
                        CCOrbitalIndex(indices.size(), !(block & (1UZ << p))));
                  }
                  const auto axes =
                      std::span<const WickIndex>(indices).subspan(begin, arity);
                  const bool pairs = body == 2 &&
                                     WickSameDomain(axes[0], axes[1]) &&
                                     WickSameDomain(axes[2], axes[3]);
                  term.tensors.push_back(
                      {std::to_underlying(body == 1 ? CCTensor::kFock
                                                    : CCTensor::kInteraction) +
                           block,
                       axes, false, pairs ? 2UZ : 0UZ});
                  std::pmr::vector<WickFermion> root(resource);
                  for (std::size_t p = 0; p < body; ++p) {
                    root.push_back({axes[p], WickOperator::kCreation});
                  }
                  for (auto p = arity; p-- > body;) {
                    root.push_back({axes[p], WickOperator::kAnnihilation});
                  }
                  int sign = 1;
                  for (std::size_t p = 1; p < root.size(); ++p) {
                    for (auto q = p;
                         q > 0 && root[q].IsQuasiparticleCreator() &&
                         !root[q - 1].IsQuasiparticleCreator();
                         --q) {
                      std::swap(root[q], root[q - 1]);
                      sign = -sign;
                    }
                  }
                  term.coefficient.real = term.coefficient.real *
                                          WickRational(sign, body == 2 ? 4 : 1);
                  word.insert(word.end(), root.begin(), root.end());
                  owners.insert(owners.end(), root.size(), 0);
                }
                for (const auto f : ket) {
                  append(f, false, ++owner);
                }
                term.summed_indices.assign(indices.begin(), indices.end());
                std::pmr::vector<std::uint8_t> used(word.size(), 0, resource);
                const auto pair = [&](auto&& self, int sign,
                                      WickExactScalar weight) -> void {
                  auto a = 0UZ;
                  while (a < word.size() && used[a]) {
                    ++a;
                  }
                  if (a == word.size()) {
                    term.coefficient = sign == 1 ? weight : -weight;
                    EmitMPSeriesTerm(term, {}, resource, emit);
                    return;
                  }
                  if (word[a].IsQuasiparticleCreator()) {
                    return;
                  }
                  for (auto b = a + 1; b < word.size(); ++b) {
                    if (used[b] || !WickCanContract(word[a], word[b])) {
                      continue;
                    }
                    auto equivalent = 1UZ;
                    if (owners[b]) {
                      equivalent = 0;
                      auto first = b;
                      for (auto p = a + 1; p < word.size(); ++p) {
                        if (!used[p] && owners[p] == owners[b] &&
                            word[p].kind == word[b].kind &&
                            WickSameDomain(word[p].index, word[b].index)) {
                          first = std::min(first, p);
                          ++equivalent;
                        }
                      }
                      if (first != b) {
                        continue;
                      }
                    }
                    auto parity = sign;
                    for (auto p = a + 1; p < b; ++p) {
                      if (!used[p]) {
                        parity = -parity;
                      }
                    }
                    used[a] = used[b] = 1;
                    term.deltas.push_back({word[a].index, word[b].index});
                    // CAR and (possibly conjugated) T antisymmetry cancel
                    // for exchanges within this one unpaired endpoint group.
                    self(self, parity,
                         weight * WickExactScalar{
                                      WickRational(static_cast<std::int64_t>(
                                          equivalent)),
                                      WickRational{}});
                    term.deltas.pop_back();
                    used[a] = used[b] = 0;
                  }
                };
                pair(pair, 1, term.coefficient);
              }
            }
          });
        });
      });
}
}  // namespace autoqc
#endif  // AUTOQC_MP_EQUATIONS_HPP
