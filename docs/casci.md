# CASCI and native block2

`CASCI(hf, reference, CASCIOrbitals{active, inactive})` binds a converged
RHF, ROHF, UHF, GHF, X2C or DHF reference and owns the ordered selection. With
UHF, pass an array of two selections for independent alpha and beta
orbitals and query the counts and columns by spin. For relativistic HF,
pass the bound Hamiltonian method that generated the reference.
`ActiveSpaceDimension()` gives the determinant dimension before imposing
point-group or total-spin constraints. UHF uses the reference alpha and
beta electron counts.

RHF and ROHF use one spatial orbital set. To use common unrestricted
natural orbitals from UHF, pass `CASCI(hf, reference, uno, orbitals)` with
`uno = MakeUNOs(reference)` and keep `uno` alive while using CASCI.
For ROHF, freeze only doubly occupied columns and include every other
occupied column in the active space. For UNO, the caller uses the
natural occupations to select the active and inactive columns. CASCI
assigns occupations of two to the selected inactive columns and zero to
the external columns.
The active electron count is the molecular electron count minus twice
the frozen orbital count. These spatial pathways also accept a bound
spin-free `SFX2C1e` Hamiltonian.

`WithFCISolver(context, callback)` provides an `FCISolver` for the duration
of the callback. With common spatial orbitals, use
`WithFCISolver<FixedSz>` for the α/β determinant basis or
`WithFCISolver<FixedTotalSpin>` for spin-adapted CSFs. The unqualified
entry preserves the full interleaved total-N basis for RHF and ROHF.
Independent UHF orbitals use fixed Sz. With a point-group RHF or ROHF
reference, `WithFCISolver<SymmetrySpec<Group, FixedSz>>` and
`WithFCISolver<SymmetrySpec<Group, FixedTotalSpin>>` apply the same
certified integral projection as `WithHamiltonian`. A symmetry specification
can also select a certified relativistic double group.

`SolveInto(context, solver, energies)` passes the complete chemists'
integrals to an active-space solver such as `DMRGSolver`. Spatial references
use the SCF Coulomb and exchange response for frozen-core contributions and
transform the active ERIs with the libcint shell provider. The root's
active integrals are broadcast to the ranks of the execution context.
The four-component preparation accepts positive-energy orbitals.

For a symmetry-adapted RHF or ROHF reference,
`WithHamiltonian<SymmetrySpec<Group>>(context, callback, trial)` prepares
integrals in the certified point group. Pass the same `Group` used for
the reference. Forbidden entries within the integral roundoff tolerance
are set to exact zero, and a larger violation fails validation. The
callback can prepare several sectors from this same Hamiltonian and
evaluate transition densities. Use `solver.Prepare` to select CSF Graph
for fixed total spin or BinSim for determinant sectors. See
[exact CI selection](fcisolver.md#exact-solver-selection) for explicit STP
and distributed jobs. Pass the final
`CITrialOrbitals` from MCSCF to use its accepted orbital frame. Omitting
the symmetry template argument retains the ordinary unfiltered integral
interface.

`DMRGSolver` uses block2's native C++ API and `block2::ElemOpTypes`.
`DMRGSolver<>` defaults to `SU2` with spatial restricted integrals.
Use `DMRGOptions::twice_spin` to select the active total spin `2S`
for RHF, ROHF or UNO orbitals in this mode.
`DMRGSolver<block2::ElemOpTypes::SZ>` accepts restricted integrals or alpha
and beta one-body matrices with all three unrestricted two-body blocks.
`DMRGSolver<block2::ElemOpTypes::SGF>` uses real general spin orbitals.
CASCI validates that the GHF integrals are real within roundoff before
passing them to this solver. UHF mode needs equal alpha and beta active
orbital counts, and its `DMRGOptions::twice_spin` selects
`N_alpha - N_beta` for the active electrons.
`DMRGSolver<block2::ElemOpTypes::SGF, std::complex<double>>` selects
complex spinor integrals (SGFCPX). Native block2 classes partition the terms
across MPI ranks and build the MPO with `FastBipartite` in every mode.
The spinor solver uses
native complex density matrices for bond truncation and the native
two-site density calculation. `DMRGSector` accepts ordinary point-group
orbital labels for `SU2` and `SZ` and optional root weights within one sector.
The spinor solver uses the identity sector. The HF model can use
double-group symmetry when obtaining the spinors and integrals.
[block2 Hamiltonian tutorial](https://block2.readthedocs.io/en/latest/tutorial/qc-hamiltonians.html)

`DMRGOptions::bond_dimensions`, `noises`, and `davidson_thresholds`
accept one value per sweep starting at sweep zero. The solver copies
these arrays during construction. Short arrays repeat their last value.
If any array is supplied, block2 executes all `sweeps` so the requested
refinement stages run. An omitted array then uses `bond_dimension`,
zero noise, or `davidson_tolerance`, respectively. A zero scalar
Davidson tolerance derives the final threshold from the sweep energy
tolerance. With no explicit arrays, AutoQC uses the double-precision
`block2main` default schedule for direct FCIDUMP input, starting at bond
dimension 250 and increasing to 500. The default 30-sweep limit uses
energy tolerance `1e-5`, truncation cutoff `1e-14`, and Davidson
soft and hard iteration limits of 4000 and 5000. The final stage turns
noise off and uses Davidson threshold `1e-6`.
Set `initial_bond_dimension` and `bond_dimension` to control the ramp.
By default, real-valued solvers switch to one-site updates two sweeps
into the final stage. Set `two_site_only` for a real-valued two-site run.
Explicit schedules and the complex spinor solver use two-site updates.
[block2main](https://github.com/block-hczhai/block2-preview/blob/master/pyblock2/driver/block2main)
[Default schedule](https://github.com/block-hczhai/block2-preview/blob/master/pyblock2/driver/parser.py)

```cpp
constexpr std::array<block2::ubond_t, 4> bonds{250, 500, 1000, 1000};
constexpr std::array noise{1e-4, 1e-5, 1e-6, 0.0};
constexpr std::array davidson{1e-6, 1e-7, 1e-8, 1e-10};
autoqc::DMRGOptions options{
    .sweeps = 10,
    .twice_spin = 1,
    .bond_dimensions = bonds,
    .noises = noise,
    .davidson_thresholds = davidson,
};
```

Install a matching block2 C++ shared library and enable
`AUTOQC_ENABLE_BLOCK2`. Set `block2_DIR` to the installed
`block2Config.cmake` directory. Configure the library with
`BUILD_CLIB=ON`, `BUILD_LIB=OFF`, `USE_SU2SZ=ON`, `USE_DMRG=ON`,
`USE_SG=ON`, `USE_COMPLEX=ON`, and `USE_GLOBAL_VARIABLE=ON`.
The library and AutoQC builds must agree on MPI, BLAS integer width
and OpenMP runtime. Use `autoqc::dmrg` in the build tree or request
the `dmrg` component from an enabled AutoQC installation.
The target provides `AUTOQC_USE_BLOCK2=1` and links the upstream dynamic
C++ library. `ci/casci.hpp` and the exact FCI solver are available in
builds with block2 disabled.
[block2 CMake options](https://github.com/block-hczhai/block2-preview/blob/master/CMakeLists.txt)

Provide a separate scratch directory for each calculation. By default this
directory holds both the MPS and the operator intermediates, so it must be
visible to every rank in the supplied `ExecutionContext`. For multi-node
runs, set `DMRGOptions::mps_directory` to an existing shared directory
with coherent visibility of completed MPS file updates. The constructor's
scratch path can then be rank-local for the operator intermediates. Keep
the context alive through destruction of the solver. All ranks use the
same random seed.

```cpp
autoqc::DMRGOptions options{.mps_directory = shared_mps_path};
autoqc::DMRGSolver<> solver(rank_local_scratch, allocator, byte_limit,
                           options, &context);
```

A seed of zero selects the default seed of 1234. The block2 stack and internal
allocations are third-party memory. The stack is checked against the
supplied memory limit. block2 also uses external storage for the MPO,
MPS and density intermediates, including temporary files in scratch.

On the tested Slurm nodes, native block2 read stale MPS files from the
shared NFS export. A job-private directory on rank zero's local disk
passed two-node tests when mounted at the same path on the peer node
through SSHFS with directory, attribute, and data caching disabled.
The maintained fixtures accept the shared path through
`AUTOQC_DMRG_TEST_SCRATCH`. Set `AUTOQC_DMRG_TEST_OPERATOR_SCRATCH`
for the native DMRG fixture to place operator intermediates on each
worker's local disk.

For SGF and SGFCPX, `RawRDMInto<k>(bra_root, ket_root, output)` uses
the [raw SGF convention](fcisolver.md#state-and-transition-densities).
The caller allocates the dense output on the receiving rank. The solver
keeps the MPS and native frame while densities are formed.
