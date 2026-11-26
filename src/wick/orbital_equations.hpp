#ifndef AUTOQC_WICK_ORBITAL_EQUATIONS_HPP
#define AUTOQC_WICK_ORBITAL_EQUATIONS_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory_resource>
#include <span>
#include <utility>

#include "wick/graph.hpp"

namespace autoqc {

enum class CorrelatedOrbitalTensor : std::uint8_t {
  kCore,
  kCoefficients,
  kOneBody,
  kCoulomb,
  kOppositeCoulomb,
  kOccupation,
  kOppositeOccupation,
  kFock,
  kClassical,
  kReferenceEnergy
};
enum class CorrelatedFockKind : std::uint8_t {
  kSpinOrbital,
  kClosedShell,
  kCollinear
};

// Numerical AO/MO domains, without fermionic operators. Occupation tags only
// guide the existing planner's size heuristic; the explicit n vector fixes N.
inline TensorEquation MakeCorrelatedOneBodyEquation(
    std::pmr::memory_resource* resource) {
  ArrayRequire(resource != nullptr, ArrayErrorCode::kWorkspace);
  const WickIndex mu{0, 1, WickOccupation::kOccupied},
      nu{1, 1, WickOccupation::kOccupied}, p{2, 2, WickOccupation::kVirtual},
      q{3, 2, WickOccupation::kVirtual};
  const std::array left{mu, p}, core{mu, nu}, right{nu, q}, out{p, q};
  const auto id = [](CorrelatedOrbitalTensor t) {
    return std::to_underlying(t);
  };
  WickTerm term(resource);
  term.summed_indices = {mu, nu};
  term.tensors = {{id(CorrelatedOrbitalTensor::kCoefficients), left, true},
                  {id(CorrelatedOrbitalTensor::kCore), core},
                  {id(CorrelatedOrbitalTensor::kCoefficients), right}};
  return TensorEquation::FromExpression(
      std::span(&term, 1), {id(CorrelatedOrbitalTensor::kOneBody), out},
      resource);
}

inline TensorEquation MakeCorrelatedFockEquation(
    CorrelatedFockKind kind, std::pmr::memory_resource* resource) {
  ArrayRequire(resource != nullptr, ArrayErrorCode::kWorkspace);
  ArrayRequire(kind <= CorrelatedFockKind::kCollinear,
               ArrayErrorCode::kExpression);
  const WickIndex p{0, 2, WickOccupation::kVirtual},
      q{1, 2, WickOccupation::kVirtual}, i{2, 2, WickOccupation::kVirtual};
  const std::array matrix{p, q};
  const std::array direct{p, q, i, i}, exchange{p, i, i, q};
  const std::array occ{i};
  const auto id = [](CorrelatedOrbitalTensor t) {
    return std::to_underlying(t);
  };
  return TensorEquation::Generate(
      {id(CorrelatedOrbitalTensor::kFock), matrix}, resource, [&](auto emit) {
        WickTerm h(resource);
        h.tensors = {{id(CorrelatedOrbitalTensor::kOneBody), matrix}};
        emit(h);
        for (std::size_t term = 0;
             term < (kind == CorrelatedFockKind::kCollinear ? 3UZ : 2UZ);
             ++term) {
          WickTerm jk(resource);
          jk.coefficient = {
              WickRational{term == 1 ? -1 : 1,
                           term == 1 && kind == CorrelatedFockKind::kClosedShell
                               ? 2
                               : 1},
              WickRational{}};
          jk.summed_indices = {i};
          jk.tensors = {
              {id(term == 2 ? CorrelatedOrbitalTensor::kOppositeCoulomb
                            : CorrelatedOrbitalTensor::kCoulomb),
               term == 1 ? exchange : direct},
              {id(term == 2 ? CorrelatedOrbitalTensor::kOppositeOccupation
                            : CorrelatedOrbitalTensor::kOccupation),
               occ}};
          emit(jk);
        }
      });
}

inline TensorEquation MakeCorrelatedReferenceEnergyEquation(
    std::pmr::memory_resource* resource) {
  ArrayRequire(resource != nullptr, ArrayErrorCode::kWorkspace);
  const WickIndex i{0, 2, WickOccupation::kVirtual};
  const std::array diagonal{i, i};
  const std::array occ{i};
  const auto id = [](CorrelatedOrbitalTensor t) {
    return std::to_underlying(t);
  };
  return TensorEquation::Generate(
      {id(CorrelatedOrbitalTensor::kReferenceEnergy), {}}, resource,
      [&](auto emit) {
        WickTerm classical(resource);
        classical.tensors = {{id(CorrelatedOrbitalTensor::kClassical), {}}};
        emit(classical);
        for (auto field : {CorrelatedOrbitalTensor::kOneBody,
                           CorrelatedOrbitalTensor::kFock}) {
          WickTerm trace(resource);
          trace.coefficient = {WickRational{1, 2}, WickRational{}};
          trace.summed_indices = {i};
          trace.tensors = {{id(field), diagonal},
                           {id(CorrelatedOrbitalTensor::kOccupation), occ}};
          emit(trace);
        }
      });
}

}  // namespace autoqc
#endif  // AUTOQC_WICK_ORBITAL_EQUATIONS_HPP
