#ifndef AUTOQC_SCF_PRECOMPILED_HPP
#define AUTOQC_SCF_PRECOMPILED_HPP

#include "scf/rhf.hpp"  // IWYU pragma: keep
#include "scf/uhf.hpp"  // IWYU pragma: keep

namespace autoqc {

// Build this header as an isolated provider; ordinary headers remain complete.
template SCFResult<double> HartreeFock<RHF, double>::Run<
    NonrelativisticOneBody>(const NonrelativisticOneBody&) const;
template SCFResult<double>
HartreeFock<RHF, double>::Run<NonrelativisticOneBody>(
    ExecutionContext&, const NonrelativisticOneBody&) const;
template SCFResult<double> HartreeFock<UHF, double>::Run<
    NonrelativisticOneBody>(const NonrelativisticOneBody&) const;
template SCFResult<double>
HartreeFock<UHF, double>::Run<NonrelativisticOneBody>(
    ExecutionContext&, const NonrelativisticOneBody&) const;

}  // namespace autoqc
#endif  // AUTOQC_SCF_PRECOMPILED_HPP
