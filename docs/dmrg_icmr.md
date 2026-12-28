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

The hybrid examples use water in STO-3G with a [spin-free reference](../examples/18_mps_nevpt2.cpp) and a [two-component X2C1e spinor reference](../examples/19_mps_spinor_nevpt2.cpp). Both run `Prepare().Run()`, check the rank-4 request counter, and print the two uncontracted class couplings and physical response residuals.

Set `AUTOQC_NEVPT2_BIG_SITE=1` to use the fused-endpoint strategy in either example. For this mode, point the corresponding serial or MPI AutoQC build at an independent Block2 install configured with `USE_BIG_SITE=ON`. The reader, solver, and accepted reference share the existing native frame.

## Uncontracted BigSite methods

The [scalar](../examples/20_bigsite_nevpt2.cpp) and [spinor](../examples/21_bigsite_spinor_nevpt2.cpp) examples call `BigSiteNEVPT2` and `BigSiteMRCISD` with the same accepted `DMRGReference`. Build the examples with BigSite-enabled native Block2 and `-DAUTOQC_ENABLE_LIBCINT=ON`. The NEVPT2 driver exposes its [all-eight-sector contract](nevpt2.md#all-eight-sector-uncontracted-response). The CI driver takes `BigSiteMRCISDOptions` and optionally a subset of seed states from one compatible native charge, spin and irrep block.

CI optimizes the full CAS and every allowed sector with at most two inactive holes **and** at most two external particles. The physical Hamiltonian couples these sectors. Seed overlaps refer to the selected model, while the Davidson weights refer to the full CAS. Each reported root carries the variational energy, projected residual, forbidden occupation leakage, CAS weight, and relaxed CAS energy. A separate selected-model weight tracks the seed subspace. The solver checks the final rotated MPS against the projected Hamiltonian and retains its native files for the lifetime of the result. Reloading the files requires the matching live native context and accepted generation.

Let $E$ be the variational energy, $w$ the full-CAS weight, and $E_{\mathrm{CAS}}$ the Hamiltonian expectation of the normalized CAS component of the root. The relaxed-reference Davidson correction is $(1-w)(E-E_{\mathrm{CAS}})$ and the renormalized correction divides this by $w$. Both corrected energies are reported. The corrections are undefined below the configured CAS weight floor and are returned as NaN. The corrected energies carry no variational bound.

CI uses rank-2 reference preparation and RDM-free sweeps. Its external four-index integrals can reside in memory or spill to HDF5. The result reports native reservation, controlled peaks, packed external integral size and I/O bytes separately. The last-sweep stack and partition I/O counters cover the final Block2 sweep. The native MPI counter covers communication and wait across the CI sweeps on the reporting rank. For a multi-node launch, use a [shared MPS path with coherent file updates](mcscf.md). AutoQC checks path visibility before the native collective solve.

The spinor example accepts `AUTOQC_MRCI_SPILL=1` to force HDF5 storage. During the rank-local Block2 MPO construction, a helper runs the integral callbacks while the owning thread services their bounded reads through the HDF5 adapter. MPI operations remain on the context-owning thread.

With HDF5, `MRCIMPSCheckpoint::Save(scratch, allocator, result.states)` publishes the Ritz states and the native state-averaged sweep position in one checkpoint. Load it with `MRCIMPSCheckpoint::Load(scratch, allocator, path)` and pass the lease to `ci.Restart(context, prior, options)`. Keep the same native Block2 build, Hamiltonian, orbital ordering, selected model and accepted DMRG states. The binding checks the original orbital coefficients and accepted tensor data. The continued sweep starts in the saved direction and rechecks the Ritz energies and projected residuals. The scalar example accepts `AUTOQC_MRCI_SAVE=1` to print the checkpoint path and `AUTOQC_MRCI_RESTART=<path>` to resume in a new run.

CI projects the accepted model into the shared starting MPS gauge. When the projection loses an independent direction there, CI keeps the corresponding Block2-initialized direction and orthogonalizes it against the earlier centers. `projected_seeds` counts the model directions retained at startup. CI uses Block2's reduced perturbative noise when the sweep budget leaves two tight, noise-free sweeps. `MRCIMPSOptions::initial_noise` controls the startup amplitude. Every reported root must satisfy the global projected residual and leakage tolerances. Inspect the CAS weight before interpreting +Qr, which divides the Davidson correction by that weight.

For a new solve, the default is two-site sweeps. Set `options.solver.two_site_sweeps` to a positive count below the total sweep limit to finish with one-site sweeps. The switch requires at least three native sites. A restart begins in the saved sweep layout and direction. `one_site_sweeps` reports how many one-site sweeps ran in the current call.

The one-site phase starts a fresh energy history at the saved MultiMPS center and uses the remaining noise and Davidson schedule. At a BigSite turning point, the solver saves the optimized multi-root center in its current fused form. The return sweep splits it toward the interior. This avoids forming a redundant outer density matrix whose dimension can exceed 65,535 even at moderate bond dimension.

Each CI root reports the largest retained bond dimension after the Ritz rotation. The exact linear combination can grow beyond the bond dimension used during the native sweep.

`reference_overlaps` stores the complex overlaps ⟨model j|CI i⟩ in row-major order. The square norm of each row is the selected-model weight. `Clusters()` groups adjacent Ritz energies whose gap is at most the larger of the sweep tolerance and the sum of the two projected residual norms. Each group gives the combined residual norm and the trace of the selected-model projector in that subspace. These aggregate quantities avoid dependence on individual root rotations within an exactly degenerate eigenspace.

When constructing a point-group MPO, the streamed integral adapter supplies exact zeros for symmetry-forbidden terms. It rejects any requested forbidden coefficient above `1e-10` Eh, using the maximum because Block2 can request a coefficient more than once.

The projected audits for both methods factor large transfer panels by independent blocks of exactly nonzero entries. Block QR preserves the Gram matrix without a numerical screening threshold. A fully connected panel or an insufficient block workspace uses the existing dense QR within the same allocator budget.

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

Hybrid NEVPT2 reads only exact ranks 0–3. Its native response session copies
the accepted tensors into a private scratch directory before any mutable
operation. It measures the shifted response residual by contracting the MPS
and MPO tensors with a streamed QR, and releases its copy and response files
when the session ends. The prepared handle checks the accepted MPS generation
again at execution. For two ranks on one node, compatible multistate
columns can be solved by separate owners within the existing per-process
frames. Temporary response files carry column-specific tags, and rank zero
uses those files for cross-column contractions after all owners finish.
See the [NEVPT2 method contract](nevpt2.md) for the two occupation sectors
and the MS and QD effective Hamiltonians.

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
