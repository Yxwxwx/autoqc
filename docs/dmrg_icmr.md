# Native DMRG references for multireference correlation

`DMRGReference(solver, cas)` binds the accepted MPS from a DMRG-SCF
calculation to the same NEVPT2, CASPT2, and FIC-MRCISD drivers used by
determinant references. The binding borrows the solver and accepted MCSCF
result. Keep both alive, together with the execution context and native
scratch directories, through the correlation call. A new accepted MPS or
orbital frame requires a new binding.

## Build and run

Build and install Block2 separately as a native C++ shared library with SU2,
SGF, and complex support. The compiler and C++/BLAS ABI, OpenMP runtime, and
MPI mode must match AutoQC. Set `-DAUTOQC_ENABLE_BLOCK2=ON` and
`-Dblock2_DIR=<installed-prefix>/share/cmake/block2` when configuring AutoQC.
Use the serial Block2 install for `build/` and the MPI install for
`build-mpi/`. The Block2 Python extension and executable are unnecessary.

The [scalar](../examples/16_mr_dmrg.cpp) and [two-component spinor](../examples/17_mr_spinor_dmrg.cpp)
examples each run all three correlation methods and use the libcint backend.
Configure AutoQC with `-DAUTOQC_ENABLE_LIBCINT=ON` for these examples. With
the matching installed AutoQC SDK, make the Block2 prefix discoverable via
`CMAKE_PREFIX_PATH` and set `AUTOQC_DMRG_SCRATCH` to a new path on the shared
filesystem before running `autoqc run examples/16_mr_dmrg.cpp`. CMake
consumers can request the `dmrg` component and link `autoqc::dmrg`. For multiple ranks, build
the example with the MPI-enabled SDK, set `AUTOQC_DMRG_MPI=1`, and launch
the built executable within the allocated rank and thread budget.

## Representation and exactness

| Reference | Canonical ranks 0–4 | Symmetry |
| --- | --- | --- |
| Real spin-adapted SU2 | Dense ranks 1–3. Fully or partially packed rank 4 groups simultaneously permuted creation/annihilation pairs. | No symmetry and supported Abelian spatial point groups. Spin-free transitions preserve total spin. |
| Complex SGF | Strict colex creation and annihilation tuples, with dense and creation-only packed layouts also available. | General spinors and supported Abelian subgroups of double groups. Kramers reuse requires audited monomial active-space and model-space sewing. |
| Collinear SZ | Existing low-rank interface. | No native rank-3/4 ICMR binding. |

Rank zero is the overlap. Ranks above the active particle number are zero.
Packed sorting uses native symbol-free NPDM fragments and writes one
canonical representative per output coordinate. Physical states may be
linear combinations of native rows. State rotations combine their transition
RDMs, and selecting a model subset preserves the parent ensemble density.
Single-state NEVPT2 and CASPT2 build the state-specific Fock from the
selected state's density when no external density is supplied.
For an adjacent monomial Kramers orbital action, the solver may construct the
physical partner MPS by an exact refactorization of the conjugated state.
Failed eligibility checks disable automatic Kramers reuse or reject a forced
request. `ICAuditTimeReversal` exposes the orbital, Hamiltonian, Fock, model
sewing, and ensemble-weight checks. NEVPT2 reports whether RDM or derived
operator reuse actually ran.

The RDMs are exact for the accepted MPS at its achieved bond dimension.
Finite-bond wavefunctions can retain active Hamiltonian residual even when
sweep energy changes and discarded weights are small. Review the MCSCF
sweep diagnostics, projected reference Hamiltonian and the correlation
method's metric and residual reports. These checks retain the determinant
workflow's numerical acceptance conditions.

For scalar OpenMolcas IPEA, the native RDMs used to build the contracted
metric obey the fixed-particle-number trace identities through the highest
available rank. The implementation verifies the independently swept lower
ranks before applying the exact trace relations. The IPEA physical-space
overlap check uses its existing tolerance.

## Memory and MPI

Every rank on the bound communicator enters the same NPDM sequence from its
context-owning thread. One rank owns each canonical payload. Block2 scratch
fragments are local to the ranks, and accepted MPS files use the shared
scratch path. A native reference has one live Block2 frame per process.
Rank-local density fragments and partitions are removed when their sweep
ends. Solver release clears the temporary MPS snapshots used by density and
sewing operations and preserves the accepted-state files.

The admitted workspace must cover the packed pair and the largest
uncompressed native fragment together. Native tensor intermediates and
MPS copies also consume memory outside the AutoQC payload allocator. Report
the native stack reservation and process RSS separately from the packed
payload. The HDF5 path can cache canonical ranks and spill derived class
data. HDF5-off installations support resident calculations subject to their
memory limit. The implementation has no general sub-pair consumer for a
canonical tensor larger than available RAM.

The correlation method's Wick workspace limit applies separately during
contraction planning. If a spinor FIC-MRCISD sigma plan exceeds its limit,
`MRCIOptions::workspace_limit` can be set explicitly within the available
memory budget.

`ICReference::source->Profile()` reports native requests by rank, sweep and
sort time, fragment sizes, the renormalized operator stack bound, model
assembly and rotation time, and cache use. Generated payload bytes, raw
fragment payload bytes read and HDF5 bytes are separate rank-local counters.
Raw fragment counts exclude file headers and I/O buffering. The
fragment reduction time is part of the sort time. The correlation results
include the source snapshot as `profile.native_rdm`, alongside Wick, metric,
solver and derived storage costs. A fresh method façade call may prepare
a new reference and cache.
