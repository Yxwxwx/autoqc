# Exact full configuration interaction

Use `CISolver(h, backend, spin)` with an active Hamiltonian and a
`CILocalBackend`. The solver borrows the integral views and molecule.
Keep them alive through the last use of a prepared operator. The compact
entry uses the existing `Method` bindings and Davidson solver.

## Exact solver selection

Use `solver.Prepare(...)` to select an action for the requested basis. Inspect
`op.Action()` to see the choice. The action changes how σ = H C is evaluated.
The sector, row order, phases, density conventions and Davidson machinery
are shared with the existing exact solvers.

| Binding | Default action |
| --- | --- |
| `SpinOrbitalFCI` at fixed total N | BinSim |
| `SpatialFCI` at fixed Nα and Nβ | BinSim, with a real common-orbital fast path |
| `SpinorFCI`, including double groups and Kramers sectors | BinSim |
| `SpinCSFFCI` at fixed total spin | CSF Graph |

For a common spatial Hamiltonian use `FixedSz{}` for a determinant sector or
`FixedTotalSpin{}` for spin-adapted CSFs. Use `NoSymmetry{}` on a C1 spinor
Hamiltonian. A full `SymmetrySpec<Group, Spin, Antiunitary>{}` carries the
point group and time reversal treatment. For example, the following two
operator choices use the same fixed projection and orbital ordering.

```cpp
const auto sz = CISolver(h_spatial, backend, FixedSz{});
const CISpatialSectorSelection sector{n_alpha};
auto op = sz.Prepare(sector);  // BinSim
// To use STP instead, construct op with sz.PrepareSTP(sector).
```

`FixedSz` fixes Nα and Nβ without constraining S². For a fixed total spin,
pass `CISpinCSFSelection{twice_spin}` to the corresponding solver. Its
`PrepareSTP` uses the hybrid CSF expansion and determinant STP action.
The lower-level `Method<CIHamiltonianView<T>, SpinOrbitalFCI>::Bind` also
supports the full total-N basis. On spatial input this includes all spin
occupations with interleaved modes `2*i + spin`.

STP and [DMRG](casci.md) require explicit selection. Adding MPI ranks,
changing the orbital count or reducing the budget never selects another
solver. BinSim can shrink its vector batch to fit. A distributed BinSim
action charges the replicated working panels to each rank, including the
underlying subgroup basis for coupled representations. If the minimum
workspace cannot fit, preparation reports a workspace error. Use
`PrepareSTP` for a distributed exact solve with removal panels.

```cpp
const auto solver = CISolver(h_ci, backend, NoSymmetry{});
const auto m = h_ci.Modes();
const std::array widths{m / 2, m - m / 2};  // m >= 2
auto op = solver.Prepare(widths, {.roots = 3}, &ctx);
WithCISTPEigenstates(op, backend, ctx, options,
                     [](auto&, auto, auto energies, auto) {
                       msg::println("Ground state {:.12f} Eh", energies[0]);
                     });
```

The existing `WithCISTPEigenstates` callback works with all three actions.
The low-level `CISTPOperator` constructor retains its original STP default.
The solver's named preparation methods set the action for the caller.

## Spinor inputs

The local C1 spinor entry uses `SpinorFCI` and complex scalar storage.
`CIX2CCorrInput` reuses the molecular-projector X2C preparation and its RKB
lift. It validates the active and inactive coefficient metric, and records the
projection and frozen columns. The provider returns an inactive-vacuum
Hamiltonian with the core energy and core contribution to the one-body term
already included.

For native two-component Coulomb input, use
`CINativeSpinorInput(problem, reference, inactive, active, local_context)`
with the bound spinor SCF method. The adapter combines the reference's
`Hcore()` with the native two-component Coulomb integrals and the bound
model's Coulomb coefficient and classical energy. The same coefficient
scales both the active ERIs and the inactive-density contribution. For
`X2C1e`, this gives the one-electron X2C Hamiltonian with native Coulomb.
`CIX2CCorrInput` is the separate molecular-projector Hamiltonian with
electron–electron picture change. Select retained SCF columns, and assign
every occupied column to the active or inactive list. Each inactive column
has unit occupation. The [relativistic example](../examples/08_casci_relativistic.cpp)
uses `WithFCISolver<SymmetrySpec<D2hStar>>` to prepare the H₂ X2C1e
sector. In this callback `Prepare` selects BinSim and `PrepareSTP` selects
STP on the same double-group rows.

For native four-component input, bind the Dirac electronic Hamiltonian to
a DHF reference and pass its converged SCF result to
`CIDiracInput(problem, reference, inactive, active, local_context)`.
The two ordered lists refer to columns of the original SCF result, including
in symmetry-sorted output. The adapter checks them against the electronic
branch of the rest-energy-shifted DHF spectrum, with its gap at `-c²`.
Every occupied column belongs to the active or inactive list. Each inactive
column has unit occupation. The orbital projector is determined by this
specific DHF result, and its active-space identity includes the selected
coefficients, source Hamiltonian and molecular state.

`CIDiracInput::View()` supplies the same `CIHamiltonianView` used by the
X2C solver binding. The adapter owns the dense, raw chemists' integrals
and uses the reference `Hcore()` and the bound Dirac model's Coulomb,
magnetic and classical terms. Frozen-core normal ordering is performed
once. References with energy-only corrections are rejected. Preparation
uses a caller-supplied local context. The 4C part of the same example uses
`WithFCISolver` on four positive-energy spinors in C1.

The direct native 2C, 4C and X2C molecular-projector adapters accumulate
chemists' integrals into their owned row-major output using bounded shell
pair panels. This removes a second active-orbital fourth-power tensor.
For native 2C and 4C, pass `SpinorMOIntegralLayout::kCanonicalPairs` after
the local context to keep a dense matrix of `<pq||rs>`. For
`CIX2CCorrInput`, pass the layout after the active selection. An optional
pointer to a caller-owned local context can follow the layout. The pair
matrix has `C(K,2)`
rows and columns, with `p<q` indexed by `q*(q-1)/2+p` in the active
spinor order. The direct transform forms
the exchange difference in each shell block. The returned view provides
`pair_integrals`, and the solver applies time-reversal checks with the
two-creation/two-annihilation phase. Orbital and frozen-core validation
apply to both storage choices.

With HDF5 enabled, native 2C, molecular-projector X2C and RKB 4C inputs can
write bounded canonical row blocks to `CIPairScratch<T>`. Register a temporary file in a rank-local
`ScratchSession`, construct `CIPairScratch` with the active spinor count and
row capacity, then pass `storage.Target()` after `kCanonicalPairs` when
constructing `CINativeSpinorInput` or `CIDiracInput`. For `CIX2CCorrInput`,
pass it after the local execution context pointer. Release the operator,
input, and storage owner in that order before finishing the session. Use
`Prepare` or `PrepareSTP` and the existing Davidson entry points with the returned view.
Set `AUTOQC_FCI_PAIR_STORAGE=1` in the Dirac or X2C SDK example to exercise
this workflow.

Every rank writes its own scratch file. The writer validates the full
Hermitian generation in bounded blocks and flushes it before the solver can
borrow it. The prepared view keeps the pair diagonal and two row pages.
Double-group swap and time-reversal checks read each pair row together with
its symmetry partner. The checks copy one row into temporary operator
workspace because the partner read may invalidate the first view. The
workspace is released after validation. With a budget too tight for that
row, preparation validates the same entries through scalar access.
BinSim consumes each borrowed row before the next read and retains its
selected coefficients. STP can instead stream rows into a GEMM panel.
Read failures propagate through the existing collective stages.
In the general direct transform, each output row block traverses the
shells and the scratch file stores `C(K,2)²` coefficients per rank. Native
double-group bindings can partition both the AO shell work and the output by
symmetry. This is temporary storage for a live solve. The regular CI
resource budget must also cover the eigenvector bank and any requested
density arrays.
[Spinor integral workspace](scf.md) · [Typed native preparation](#compile-time-spinor-integral-storage)

## Input and resource contract

The canonical input borrows an immutable one-body matrix, raw chemists'
integrals or canonical spin-orbital pairs, and ordered orbital columns.
Canonical pairs may be resident or supplied by a prepared row provider. The
input carries the source Hamiltonian and
orbital coefficient family revisions, the AO frame, the active electron count,
and the scalar energy shift. Use `ValidateCIOrbitals` when selecting columns
from an orthonormalized SCF frame. Advance the revisions when their data change.
The bare one-body operator comes from `Hcore()` in the RHF example.
Its transform and the nuclear repulsion are supplied separately.

The matrix element multiplying `a†p a†q a_s a_r` for canonical pairs
`p<q`, `r<s` is `(pr|qs) - (ps|qr)`. The input validation checks
Hermiticity of the one-body matrix, particle exchange and simultaneous
conjugate pair reversal for raw integrals, and Hermiticity for a canonical
pair matrix. Spatial input is lifted
during access with matching spin deltas. Input views and their allocator
owners must outlive the solver and its prepared operator.

`solver.Plan(options).Bytes()` gives a conservative bound for local
`Solve`. It prepares and releases a temporary BinSim operator and adds its
peak to the diagonal, Davidson workspace and retained results. Calling
`Plan` before `Solve` is optional. The static `CIWorkspacePlan::Prepare`
estimate describes the Slater–Condon table and common solver storage.
The Mole owner accounts for its already-live allocations. Set
`CILocalBackend::memory_limit` to the available increment after reserving any
borrowed or external capacity outside the Mole budget. The owning CI result
retains the Mole resource owner. Davidson accepts caller-supplied start
vectors in the determinant address order. Addresses use combinadic colex for
occupied modes when `N≤K/2` and colex for holes otherwise. Fermionic phase
always follows the increasing mode order.

The spinor binding normally uses the electron count of the reference
molecule. `CILocalBackend::fixed_projector_electrons` selects an explicit
total count for ionization or attachment in the same fixed spinor
Hamiltonian. The active count plus the closed spinor count must equal it.

The process-wide `AUTOQC_MEMORY` ceiling defaults to 256 MiB and also
bounds Mole allocations. Set it before constructing the first Runtime
or Mole for a large CI calculation. Allow for the live SCF result and
integrals, CI factors and the Davidson workspace together.

## Operator and result

```cpp
auto op = solver.Prepare();
op.ApplyBlock(x.AsConst(), y);
op.DiagonalInto(diagonal);
const auto result = solver.Solve(initial.AsConst(), options);
op.RDM1Into(result.State(0), result.State(0), density);
op.RDM2Into(result.State(0), result.State(1), transition);
```

The Into operations overwrite their outputs and reject aliasing. A prepared
operator reuses its scratch. Concurrent callers require separate operators.
`Prepare()` and `Solve(initial, options)` both use the full colex basis.
`PrepareOperator()` retains the explicit Slater–Condon reference in that
basis. The eigensolver is the shared Hermitian block Davidson implementation
with a diagonal preconditioner.
Set `options.restart_cluster_gap` to an absolute Ritz gap in hartree to keep
restart clusters whole. `kRestartCapacity` and `restart_required_keep` report
when a cluster containing a requested root exceeds the planned capacity.
Inspect `result.Roots()` and `result.report` for per-root verification,
available roots, residuals and convergence. As with any iterative method,
convergence also depends on overlap of the search space with the requested
states.

The density conventions are
`D[p,q] = <bra|a†q a_p|ket>` and
`G[p,q,r,s] = <bra|a†r a†s a_q a_p|ket>`.
For a normalized state the traces are `N` and `N(N-1)`.
A transition density uses the ordered bra and ket supplied by the caller.

## Distributed Davidson workspace

For the lowest roots, the distributed BinSim and STP operators apply a
positive floor of at least 0.01 Eh to Davidson denominators. With mixed
starting vectors a signed correction can be nearly parallel to the seed
and converge to an excited state while missing a lower one. The floor only
affects search directions. Energies and residuals use the original Hamiltonian.

CSF Graph keeps its signed preconditioner. The automatic cold start embeds
the lowest diagonal CSFs and seeds the remaining entries with a small,
deterministic component indexed by global CSF address and root. A single
diagonal CSF can lie entirely in a higher invariant subspace, for example
in a C₁ calculation on C₂. The additional component stays within the chosen
spin and spatial symmetry sector. Explicit `SolveWithCSFGuessInto` calls
still default to the pure projected guess. User-provided seeds are unchanged.
Insufficient memory during CSF Graph or BinSim preparation reports
`ArrayErrorCode::kWorkspace` both locally and across ranks. WMK can then
release optional data before retrying. Explicit STP keeps its existing
allocator error behavior.

`GlobalArraySpace<T>` uses a balanced contiguous basis interval on each rank.
A bank stores one GA tile per nonempty interval, with the vectors physically
adjacent in column-major order. Each space matches a caller-supplied
scientific basis identity. Cross-space banks, mismatched ranks' solve options,
and overlapping solver storage fail validation.

The prepare phase admits the layout, the input and output banks, and the
solver workspace. `LayoutBytes`, `BankRequirements`, and
`EigenWorkspace` report their respective allocations. Prepare slot zero's
GA descriptor with `workspace.PrepareVectorBank(allocator, metadata_limit)`
after collectively checking the local backing allocation and construction.
That descriptor borrows the live slot, so admission counts the payload once.
Keep the execution context alive through the space, plans, banks, and
workspace. `Bind`, `Column`, and `Slice` are local and allocation-free.

Davidson reduces owner-local complex Gram matrices and stable norms,
diagonalizes the projected Hermitian matrix on rank zero, and shares its
Ritz rotations. The distributed CGS2 path sums a full projection each pass.
An operator with `ApplyBlock` also receives a block of roots for final
residual recomputation when the full block fits the remaining matvec budget.
Distributed callbacks must coordinate their own internal communication
stages. Before the next solver phase, the solver agrees on callback failure
and monitor stops. Layout and workspace errors at collective entry are
reported on all participating ranks.

With a threaded BLAS backend, set `options.execution.max_threads` to the
number of physical cores assigned to each rank. It defaults to one. This
setting covers Davidson's BLAS operations and the dense STP panel
contractions invoked by the solve. A standalone `ApplyBlock` uses the
caller's BLAS scope. Bind ranks and workers to disjoint physical cores
and keep the per-rank thread count within the scheduler allocation and
`context.ThreadLimit()` when a node thread budget is configured.

## Spinor BinSim

Split the ordered spinors into consecutive strings A and B at ⌊K/2⌋.
For FixedSz the cut separates the α and β orbitals. A block of the
coefficient matrix has left population k and charge g. Its right population
is N−k and its right charge is the active target times the dual of g. Only
compatible blocks exist. C1 partition widths define the public address
order independently of this internal cut.

Each canonical monomial uses its directed one-body coefficient or
`<pq||rs>` once. Let c and a count creators and annihilators on A. Acting
on an initial k-electron A string gives the cross-string sign
`(-1)^((c+a)*(k+a))`. The target population is k+c−a. Transfers of one
and two electrons in both directions are essential for general spinors.
Within each string the links include the occupation parity. Complex
integrals keep both directions, without assuming independent real pair
reversals. The scalar shift contributes once.

For each transfer charge, gather incoming edges of one string. When
several spectators give the same source, sum their signed weights in
worker scratch and pack that source once. Multiply a bounded window by
the weight matrix and scatter through the other string's links.
Large blocks use `Wᵀ X`. If the complete three-column sector fits within
256 lanes, keep the original channel order and use `Xᵀ W` without sorting.
Both layouts use an ordinary transpose. For complex products with each
dimension at most 32 and at most 256 multiply-adds, the native kernel
avoids general BLAS packing and dispatch overhead.
A projected basis applies the ket map U on input and U† on output. Pure
single-string terms can share a dense matrix when it fits in the space of
their sparse edges and there is more than one spectator. There is no
joint edge list or complete Hamiltonian in the product kernel.

For unprojected spin-orbital strings that fit in a single 64-bit word,
preparation saves `h_pp` and `<pq||pq>` in a small triangle. Workers then
sum the occupied entries in Slater–Condon order for their local diagonal.
Longer strings keep general addressing. Projected diagonals retain the
cross terms between symmetry partners.

Each worker owns disjoint output rows along the current axis. With MPI,
the public vectors stay owner-local. Ranks combine the selected product
input, compute disjoint contributions, then sum the image before projecting
back. The scratch planner reduces the root batch and panel width to fit.
`Bytes()` and `PeakBytes()` include controlled operator storage. This is
separate from user vectors, solver banks and vendor workspace. Reprepare
when any general spinor input changes. The refresh interface below applies
to the real common-orbital specialization.

## STP contraction and distributed C1 solve

`solver.PrepareSTP(widths, options)` prepares the local block operator.
Passing an `ExecutionContext*` enables its GA block views and
`SolveInto` for the same C1 determinant Hamiltonians. Partition widths
count modes in their original creation order. Vectors use STP category
addresses and the last string index varies fastest.

Spin-orbital and spinor `SolveInto` and `SolveSparseInto` precondition the
lowest roots with
`max(D_i - E, 0.01 Eh, numerical_floor)`, where `D_i` is the determinant
diagonal and `E` is the current Ritz energy. The positive denominator lets
the search expand when a dense initial vector spans diagonals on both sides
of `E`. Convergence still uses a fresh full Hamiltonian residual.

The operator uses all `N−1` strings for the one-body term and all `N−2`
strings for the two-body term. Each bounded spectator page supplies signed
removal links. For the two-body term, a column of the gathered panel contains
the coefficients of `a_q a_p` applied to one trial vector, with `p<q`.
The kernel contracts canonical pair rows against `<pq||rs>` and scatters with
the same signs. This folds the four permutations of the
antisymmetric tensor into the canonical pair. A raw input forms the
exchange difference at use. Spin-orbital input may supply the pair matrix
directly.

For three or more electrons, the cached determinant operator can fold the
one-body Hamiltonian into the canonical pair matrix. Each exterior pair
carries the one-body action on both electrons divided by `N−1`. The
Hamiltonian action then uses only the `N−2` panels. The original one-body
matrix and links still supply the diagonal and 1-RDM. C1 uses this path for
resident integrals when every rank can cache the effective matrix. Abelian
sectors prepare same-charge effective blocks and can read their input from
pair-row storage. Tight budgets use the separate one- and two-body panels.

For a C1 string product with two partitions of at most eight modes each,
a compile-time table ranks each occupied byte within its population. A
local majority uses the complementary byte. The first partition's count of the global minority
species fixes the category, so the address needs no binary search. Wider or
more numerous partitions use the general colex ranking with the same order.

An unlabelled complex spinor sector on a single rank can process independent
spectator pages with OpenMP when the effective pair matrix and links are
resident. The remaining `cached_link_bytes` allowance bounds the root
batch, GEMM panels and private sigma vectors for every worker. Workers
combine disjoint row ranges in fixed lane order. A small page count or
insufficient remaining space uses the ordinary panel algorithm. Multistate
native spinor MCSCF offers this cache up to 16 MiB and retries uncached
if the solve needs that space.

The contraction dispatch uses the exact support of each gathered panel.
Empty panels skip contraction and scatter. For very sparse panels, indexed
contraction evaluates every nonzero input and still updates every connected
output determinant. Other panels use GEMM. The dispatch works on the
assembled panel in MPI and preserves row ownership.
Both paths use bounded workspace allocated during preparation. Davidson
coefficient banks retain their dense layout and the residual uses the full
Hamiltonian.

With a prepared distributed STP sector, `WithCISTPEigenstates` admits and
allocates the initial bank, Ritz bank, Davidson workspace and reports. The
callback borrows the converged vectors for energy, state or transition
density evaluation. It may also receive the remaining workspace budget.
An optional seed callback writes the owner-local initial coefficients.

`CISTPOptions` bounds the spectator page, integral row tile, and vector
batch. The prepare phase admits the catalogs, links, panel buffers, and GA
layout within the operator budget. Set `cached_link_bytes` to retain
owner-local removal links across actions. The operator selects paging if the
cache exceeds that cap or the remaining memory. `CachedLinkBytes()` reports
the actual link allocation. Cached determinant links are contiguous within
each spectator page and removal channel. A prefix offset table gives the
range for each channel, preserving the link visit order of the contraction.
Fixed-${M_s}$ spatial links use eight bytes per entry when the owner-local
row index fits in 32 bits and the spectator index within a page fits in
16 bits. Spatial, symmetry-blocked spin-orbital, and symmetry-blocked
spinor operators can use the remaining cache allowance for immutable
integral blocks shared by several spectator pages. During symmetry
validation, STP fills resident integral blocks from the pair-row provider
when they fit the allowance left after planning the links. Integral blocks
can remain resident while removal links are generated per page. Uncached
blocks use the bounded row
reader. Cached pair rows index the destination when they absorb the
one-body term, preserving its complex matrix-element orientation. GEMM reads
consecutive channel rows directly from a cached block. For an odd-electron
quaternion double-group row, exact pair swap covariance can let all
file-backed blocks fit when dense blocks exceed the remaining allowance.
The cache stores one row per pair-swap orbit and restores the column
permutation and antisymmetric signs as it packs a tile. All intermediate
spectator states still participate in the contraction. The total allocation
reported by `Bytes()` includes the blocks. MPI ranks hold replicated input
integrals and combine
one bounded coefficient removal panel at a time. For sparse trial blocks,
ranks exchange exact nonzero entries as indexed records when the records fit
the existing coefficient-tile scratch and transfer budget. Record counts and
failures are agreed in the same preflight, and globally empty panels need no
numeric payload. A sparse sweep across nodes agrees on the scratch descriptor
once, then checks panel length and exact support together. The same bounded
records and dense fallback apply. Compressed input can schedule only the
spectator pages reached by its removal records. Ranks agree on the union
in bounded windows, then scatter each retained page to all connected output
rows. Small catalogs and blocks likely to reach most pages use the full
schedule. For a dense sweep across several nodes, each occupied
spectator-channel coordinate has one determinant preimage. Quaternion
double-group rows use this property with unitary symmetry alone.
Even-electron sectors can map the two determinants of an orbit to the same
coefficient. Their packets also store the normalization of each removal
link. Odd-electron quaternion rows, complex Abelian double-group sectors,
and general complex determinant spaces use signed links. The cached links
of even-electron quaternion sectors use an exact signed weight code.
These weighted links and cached complex links of unit magnitude use eight
bytes when the owner-local coefficient address and page-local spectator
address fit in 32 and 16 bits. Larger addresses use full-width fields.
When the remaining link-cache allowance can store a packet schedule with
substantial reuse, MPI exchanges each distinct coefficient once per
packet and root. On
multiple nodes with contiguous rank groups, each owner writes its part of
the packet. A node leader gathers a slice locally only when another rank
on that node owns part of the slice. Leaders exchange the owned values
and broadcast each completed slice on multi-rank nodes. With one rank per
node the owners exchange directly on the context communicator. Each
preflight verifies that the owned ranges cover the packet exactly.
Interleaved rank layouts use the grouped sum. Ranks restore the exact
removal signs, normalization and structural zeros as they expand each page
before contraction. An initial link traversal counts the distinct rows per symmetry
charge at successively doubled widths. The candidate widths start at 32
pages and reach 512 for complex sectors and 256 for real sectors. The
planner minimizes the total number of requested rows by choosing a width for
each charge. All charges share one staging buffer sized for the largest
packet, and the schedule fits the common cache and workspace allowance.
Every packet covers a strict subset of the coefficient rows. Contraction
uses the caller's spectator page size. Packet preparation records the
spectators that can scatter to an owned coefficient row. Each rank
compacts its local contraction to those spectators and scatters the
results through the same removal links. The support map uses one byte
per spectator and counts toward the packet cache allowance. For complex
packets with two columns, both columns reuse each encoded coefficient
address and phase. The complex packet GEMM writes consecutive spectator
values for each output channel, matching the scatter traversal.
For other dense sweeps, the remaining link-cache allowance can store a
channel mask for each spectator. A removed
orbital must be vacant in that spectator, so its occupied channels require
no payload. Ranks restore the corresponding exact zeros before contraction.
All ranks use full panels if any rank cannot admit the masks. With further
cache allowance, the operator records which nodes own links to each
spectator. A spectator with links on multiple nodes uses the group
reduction, and one with links on just one node reduces only on that node.
With multiple nodes and multiple ranks on a node, the group reduction
sums within each node, exchanges the shared slices among node leaders,
and broadcasts the result within each node. With one rank per node, the
context communicator exchanges the shared slices directly.
The ranks choose a packet width of up to 32 adjacent pages from the
common cache and workspace budgets.
The pages share one pair of reduction buffers and retain their original
links for every root tile, including a shorter final tile. Each root
accumulates pages in the original order. The transfer limit still applies
to each MPI slice. If the cache admits only one page, the operator reduces
page by page.
The ranks agree on the schedule before the sweep. Consecutive packets
with only node-local payloads complete without a whole-group preflight.
Any preparation failure agrees within its node, then propagates at the
next shared page or at sweep completion. The schedule, temporary
ownership map and two-part staging panel are budgeted.
If the ownership plan does not fit, all ranks use the same masked reduction.
Each rank assembles the
panel, contracts the pair rows that contribute to its local output, and
scatters directly into that output. A final check follows the last
contraction. Vectors and σ stay row-distributed.

With multiple ranks, any rank with more than 64 nonzero trial coefficients
selects the dense exchange for the group. On one node the ranks reduce full
panels, and across nodes they can use the cached masks or owner packets
described above. Smaller supports use the exact-zero exchange. In both
cases the runtime agrees on the scalar type and transfer bound once for the
sweep. Each panel checks its length and preparation errors before exchange.
Ranks finish the previous contraction before packing the next panel into
the same buffer.

The caller allocates initial and output banks, the owner-local diagonal, and
the Davidson plan and workspace from the remaining budget. The prepared
operator supplies the scientific basis identity and exposes
`DistributedSpace()` for creating these banks. The H₂ example demonstrates
the complete prepare and solve sequence, with all six roots compared to the
reference spectrum.

### Checkpointing converged roots

With HDF5 enabled, include `ci/checkpoint.hpp` to save and restore converged
STP eigenstates from an operator prepared with an execution context. Call
`SaveFCICheckpoint(session, op, space.ReadOnly(states), roots, options,
allocator)` collectively on the session's context. The state block may be
a slice of a larger bank. Each rank writes its own coefficient interval in
the logical `[root, coefficient]` order. The file includes the Hamiltonian
and coefficient basis identity, Davidson parameters, energies and verified
residuals. The existing checkpoint transaction publishes the generation
after all datasets are complete. Finish the session with
`ScratchRetention::kKeep` when the file will be used in a later run.

Prepare the same Hamiltonian and coefficient ordering on the destination
context, make a bank for the saved root count, and call
`LoadFCICheckpoint(op, path, states, roots, allocator, storage_policy)`.
The function checks the scientific identity before reading coefficients
into the new owners' intervals. Imported Hamiltonians must supply an
updated data revision when their integral values change. The MPI rank
count, STP page sizes, and I/O buffer size can change. Shared files support
Parallel HDF5 or an explicitly
selected `HdfBackend::kRootStreaming` policy. Both use bounded I/O buffers.
The returned options record the original numerical settings. The caller
chooses the execution policy for the new run. Use the loaded bank as the
initial block to `SolveInto` to measure fresh residuals. A failed load
leaves the coefficient contents unspecified if it has begun reading them.

Local and one-rank Davidson use the same CGS2 projection kernels.
The real projection uses the local Gram kernel, and the complex projection
uses conjugated dot products. On multiple ranks, the local projection
coefficients are computed as a block and reduced together.

Davidson retains the projected Hamiltonian on the current search basis.
After adding directions, it projects only the new columns and the remaining
new rows. Long complex Gram products accumulate bounded row tiles to reduce
roundoff in the inner sums. MPI reduces both blocks in one buffer. The solver
measures the two orientations independently before Hermitian averaging, including
for packed Hamiltonian images. A restart rebuilds the projection on the changed
basis. The projection and its temporary buffer reuse the existing workspace.

Multi-rank Davidson also reduces the residual, Hamiltonian-image and Ritz
vector norms of a root block together. The first reduction finds a safe
scale for each vector and the second sums its scaled squares. The solver
reuses the residual norms when deciding which directions to expand. Final
verification applies the complete Hamiltonian again and measures the new
residual block. `EigenWorkspace` includes six real scalars per requested
root for the two reduction buffers in a distributed solve.

### Sparse input columns

`CISparseBlockView<T>` borrows compressed columns in the prepared operator's
address order. Start `column_offsets` at zero and end it at the number of
stored entries. Each column uses strictly increasing row indices and stores
every nonzero coefficient, including arbitrarily small values. A column with
equal start and end offsets is empty. With MPI, indices are relative to
`DistributedSpace().LocalBegin()` and each rank supplies its own columns.

`SparseWorkspaceEntries(input)` gives a rank-local capacity bound for
caller-owned `SparseEntry` scratch. `ApplySparseBlock(input, output, scratch)`
generates removal records from the stored coordinates and overwrites the
complete dense output, including rows outside the input support. The output
can be a local matrix or a bound MPI bank. MPI can skip globally empty
panels before constructing output links. Entries and scratch must be
disjoint from the output. A workspace admission failure is reported before
any output rows are changed. Removal scratch grows with the stored support
and, for CSFs, the number of contributing determinants. `ApplyBlock` remains
the dense path when this expansion is too large.

For example, this applies one unit coefficient to a local output with one
column. In MPI, coordinate scratch allocation with the execution context
before entering the collective application.

```cpp
const std::array<std::size_t, 2> offsets{0, 1};
const std::array<std::size_t, 1> rows{0};
const std::array<double, 1> coefficients{1.};
const auto input = autoqc::CISparseBlockView<double>{offsets, rows, coefficients};
auto scratch = autoqc::AllocateSolverBuffer<decltype(op)::SparseEntry>(
    allocator, op.SparseWorkspaceEntries(input));
op.ApplySparseBlock(input, output, scratch.Span());
```

### Compressed Davidson applications

`SolveSparseInto` accepts a local `NDArraySpace` or the operator's
`DistributedSpace()`, the usual Davidson workspace, and four caller-owned
spans in `SparseDavidsonWorkspace`. They hold column offsets, row addresses,
nonzero coefficients, and removal scratch. Each rank may supply a different
capacity. If any rank cannot admit an exact compressed block, all ranks use
the ordinary action for that block.

The optional `image_columns` and `image_rows` spans enable exact packed
Hamiltonian images in the initial subspace. Supply at least
`min(Dimension(), max_subspace)` descriptors and a bounded, rank-local
index span. Ranks agree whether the mode is enabled and may have different
index capacities. Packed image columns use the front of their reserved
solver slots. The projection and Ritz combination read those values and the
corresponding row indices. Columns with higher support or insufficient
index capacity use the dense format. A thick restart restores the packed
columns before rotation. A restart from the original guesses discards the
old descriptors. Subsequent images use the dense format.
The workspace plan reserves the dense image bank and the caller also
admits both metadata spans. `local_packed_images` and `peak_image_indices`
report local use.

To limit the dense reservation, set `dense_image_slots` in
`SparseDavidsonWorkspace` and supply an `image_values` span.
Allocate the workspace with
`CISTPOperator::SparseDavidsonPlan(space, options, initial_columns, dense_image_slots)`.
The plan reserves the specified dense slots and one staging block for
incoming and restarted images. Each rank budgets its image indices and
values separately. Images that cannot fit in packed storage use a dense
slot. Projection and Ritz formation read both representations, and restart
reuses the bank after forming the retained images. `peak_dense_image_slots`
reports the high-water mark. When any rank runs out of space, the solve
terminates with `kImageCapacity` and checks any available Ritz candidates
with the full operator subject to the usual verification budget.

To also bound the search basis, set `SparseDavidsonWorkspace::trials`
with its own descriptors, row indices, values and dense slot count.
Use `CISTPOperator::SparseDavidsonBasisPlan(space, options, initial_columns,
dense_trial_slots, dense_image_slots)`. Omit the last argument for the
ordinary image reservation. Supply at least
`min(Dimension(), max_subspace)` trial descriptors per rank. Rank-local
row and value capacities may differ, and the dense slot count is common.
The plan admits the dense trial slots and a staging block sized for the
initial directions, expansion or restart. Include both banks' caller-owned
spans when checking the total budget.

The solver stores the exact support after orthogonalization. Columns use a
dense slot when their packed form would cost more or the packed buffers
cannot hold them. Orthogonalization and Ritz combinations use the stored
coordinates. Projection gathers dense image entries at the trial indices
or intersects the two sorted index lists when both columns are packed.
Restart rotates the retained directions into staging
before reusing the trial slots. The report exposes `local_packed_trials`,
`peak_trial_indices` and `peak_dense_trial_slots`. If any rank exhausts
its storage, `kTrialCapacity` terminates the solve and available Ritz
candidates are eligible for verification subject to the usual budget.

Set `SparseCapacityPolicy::kRestart` in `SparseDavidsonWorkspace` and
pass it as the final argument to the corresponding workspace planner to
enable an early thick restart. The solver checks whether any owner lacks
dense slots for the next expansion and rotates the retained trial vectors
and their Hamiltonian images together. Each bounded bank must reserve
enough dense slots for the configured retained subspace and one expansion
block. Orthogonalization, the projected eigenproblem, and final residual
verification still cover the full CI space. Earlier restarts can change
the iteration count. The default policy stops at capacity, and either
policy reports an initial block that cannot be admitted.

An optional `relative_drop` in `[0,1]` zeros entries of a preconditioned
search direction whose magnitude is below that fraction of its largest
magnitude. The maximum is global in MPI. Filtering occurs before
orthogonalization, and the solver preserves every nonzero created by
orthogonalization. If a filtered direction is rejected, the solver disables
filtering and retries that direction in the full space. Filtering also stops
if the full projected residual fails to improve by 25% within eight
iterations or the roots reach their estimated tolerance. When filtering ends,
the solver restores the original starting space before accepting convergence.
For stalled iterations it retains current Ritz vectors when the restart
capacity accommodates both. Apparent convergence while filtering triggers
a restart from the original guesses alone.
Output Ritz vectors use full vectors. Final verification reapplies the
original STP operator.
The report records the application routes, verification calls, local drop
count and whether the retry disabled filtering.

### State and transition densities

For spin-free determinant RDMs, use
`CISpinFreeRDMPlan::Prepare<T>(n, alpha, beta, rank, transition, packed, owner)`
from `ci/rdm_layout.hpp` to query the same layout at compile time or at run time.
`peak_bytes` covers construction and use of the removal links, the packed column
map and the phase-reused workspace. Equal spin populations share a link table.
Count the borrowed CI coefficients and caller's RDM output separately. The
`owner` flag distinguishes the rank responsible for the final density.

`CISTPOperator::RawRDMInto<k>(bra, ket, output)` writes the active
spin-orbital 1–4 RDM in the raw SGF order used by socutils MRPT.
Axes are the creators followed by the annihilators in operator order.
For example, element `[p,q,s,r]` at degree two is
`<bra|C[p] C[q] D[s] D[r]|ket>`.
Pass the same vector for a state density, or distinct bra and ket vectors
for a transition density. The MPI overload takes owner-distributed
vectors and a receiving rank. Only that rank supplies writable output.
The other-sector overload checks that the active orbital frames match.

Higher densities group exact determinant removals by the common spectator
occupation and contract their coefficient panels. They use caller-owned
output and charge the removal links and compact Gram workspace to the CI
operator budget. The dense output has `K^(2*k)` values for `K` active modes.

`RDM1Into(bra, ket, output)` and `RDM2Into(bra, ket, output)` take two
vectors in the same prepared basis. Pass the same vector for a state
density. Reusing the same local view or distributed bank column with the
same operator gathers and reduces one removal panel, whose conjugate
supplies the bra in the contraction. State contractions visit one triangle
of each channel block. The receiving rank completes the conjugate entries
after the last page. Two-body contractions accumulate canonical pairs and
write their signed permutations once at completion. The density contraction can pack up to eight
existing link pages into each packet, within a 16 MiB temporary panel
cap. If the larger allocation is unavailable on any owner, all ranks
use one link page per packet. This uses the same removal links and
spectator order. The output axes use the active spin-orbital mode order,
with α orbitals followed by β orbitals for spatial determinant and fixed-spin
CSF operators. Frozen orbitals are represented by the input Hamiltonian's
core term. The caller supplies a writable, nonaliasing matrix or rank-four
tensor with one extent per active mode on each axis.

For states in different prepared sectors, call
`bra_op.RDM1Into(bra, ket_op, ket, output)` or the corresponding
`RDM2Into` overload. The operators use the same specialization, active
orbital ordering and version, electron count and inactive vacuum. The
bra and ket may have different irreps, double-group rows, or fixed spin
sectors. The kernel matches removal channels by the irrep and, for
α/β products, the remaining α and β counts of the intermediate.
C1 string-product partitions may differ between the two operators.
The H₂ example checks the cross-spin and cross-inversion density between
the gerade ground singlet and the ungerade stretched triplet.

For the spin-summed spatial tensors, use
`bra_op.SpinFreeRDMInto(bra, ket_op, ket, one, two)` with native CSF graph
operators prepared in the same active frame. The
[typed CASCI preparation](casci.md) supplies exact forbidden zeros for
an ordinary point group on certified RHF or ROHF orbitals.

The MPI overloads take bank columns and an optional receiving rank
(default 0). Each vector comes from its own operator's distributed space.
Both operators use the same execution context. All ranks participate,
and only the receiving rank supplies a populated output descriptor.
Removal panels are reduced to that rank in one sweep. The root contracts the
previous panel before the buffer is reused. With multiple nodes and
multiple ranks on at least one node, a sweep with at least 64 KiB of panel
workspace reduces within nodes, then across their representatives. The
receiving rank represents its own node. A single agreement per step
checks the next panel length and errors from contraction or packing, including
errors from consuming the final panel. The bra operator's budget covers
temporary storage bounded by the common spectator page width and channel
counts. Exact double-group σ folding
uses scalar Hamiltonian covariance. Density evaluation visits both
spectator partners to recover individual spinor components.

## Abelian point-group sectors

Bind `Method<CIHamiltonianView<T>, SpinOrbitalFCI, SymmetrySpec<Group>>`
with an ordinary `PointGroupTable`. For the X2C spinor binding, use
`SpinorFCI` with a one-dimensional `DoublePointGroupTable`, such as
`DoublePointGroupTable<PointGroup::kC2>`. Call
`solver.Prepare(widths, CISTPSectorSelection{labels, total_irrep, frozen_labels},
options, context)`. Each label describes a mode in the supplied orbital frame,
with both spin modes labeled for interleaved spatial input. Frozen labels follow
the order of `input.identity.frozen_columns`. The active irrep is the total irrep
times the dual of the frozen determinant irrep, exposed as `ActiveIrrep()`.
Double-group preparation checks the fermion central sign on every spinor and the
electron-number parity of the active sector.

Supply orbital labels in AutoQC's group convention and a frame that realizes
those one-dimensional representations. Preparation checks exact zeros in the
forbidden one-body and antisymmetrized two-body entries used by the active
electron count. It rejects any nonzero forbidden entry. The orbital labels and
their association with the underlying molecular orbitals are supplied by the
caller.

Sector vectors use compact colex addresses. `Dimension()` and `UnrankInto()`
on the prepared operator describe this order independently of the supplied mode
partition. Each removal-panel block uses a single orbital or pair irrep
\(\lambda\). Its spectator catalog is the full \(N-1\) or \(N-2\) sector
with irrep \(\Gamma_\mathrm{active}\,\lambda^*\). The same signed links
serve all requested roots. MPI gathers bounded panels of compatible channels
and scatters into the owned rows of the target sector.

The N₂ example derives the frozen and active labels from symmetry-adapted
RHF orbitals and compares the D2h Ag and full C1 ground energies.
[N₂ SDK input](../examples/07_casci_symmetry.cpp)
[X2C SDK input](../examples/08_casci_relativistic.cpp)

## Spatial α/β determinants

Bind `Method<CISpatialHamiltonianView<T>, SpatialFCI,
SymmetrySpec<Group, FixedSz>>` for a spin-conserving Hamiltonian. Use
`PointGroupTable<PointGroup::kC1>` for an explicit spin sector without
point-group reduction. `solver.Prepare({n_alpha}, options, context)`
selects the active α count in C1. The active β count is
`input.electrons - n_alpha`. With a point group, supply the symmetry
selection as the second member of `CISpatialSectorSelection`. The existing
total-electron determinant bindings cover general spin-orbital and spinor
Hamiltonians.

`CISpatialHamiltonianView<T>::Restricted(input)` borrows common spatial
integral views. An unrestricted input supplies separate α and β frames,
selected columns, one-body matrices, and same-spin tensors, plus the mixed
`(αα|ββ)` chemists' tensor. The mixed shape is
`{K_alpha, K_alpha, K_beta, K_beta}`; the two active orbital spaces can have
different dimensions. The input carries the core energy and any frozen
contributions to the one-body matrices. Mode labels and occupation bits use
all α modes followed by all β modes. If present, frozen labels use the same
spin-block order.

The coefficient address is the α-irrep block followed by the product of
the two compact colex string addresses, with β varying fastest. In STP,
one-body panels separate the two spins. Two-body panels use αα, αβ and ββ removal
channels, with exchange only in the same-spin blocks. Each panel selects
the compatible spectator spin counts and irrep. The prepared operator
uses the same local `ApplyBlock` and distributed `SolveInto` entry points
as the determinant STP path.

### Refreshable real spatial BinSim

`solver.Prepare(sector)` selects the general FixedSz interface. For shared
real spatial orbitals, `PrepareBinSim(sector)` exposes the local refreshable
specialization with the same coefficient order. For C1 use `{n_alpha}`. For
a point group repeat both the active and the frozen labels in spin-block
order. The total irrep includes the frozen orbitals. A fixed spin projection
can contain several total spins.

The [single-file N₂ example](../examples/07_casci_symmetry.cpp) builds
STO-3G CAS(6e,6o) with four doubly occupied inactive orbitals. The C1
FixedSz space has 400 rows, the D2h Ag sector has 56 and an interleaved
total-N calculation would have 924. Inside `CASCI::WithHamiltonian` the
local solve is

```cpp
const auto hs = CISpatialHamiltonianView<double>::Restricted(h_ci);
const auto solver = Method<decltype(hs), SpatialFCI,
                           SymmetrySpec<D2h, FixedSz>>::Bind(hs, backend);
const CISpatialSectorSelection sector{3, {spin_active, kAg, spin_frozen}};
auto op = solver.PrepareBinSim(sector, {.threads = 4});
EigenSolverOptions options{};
options.nroots = options.block_size = 3;
options.max_subspace = 64;
options.tolerance = {.absolute = 1e-11, .relative = 0};
const auto result = solver.Solve(op, options);
ArrayRequire(result.report.converged_roots == options.nroots,
             ArrayErrorCode::kNumeric);
const auto energy = result.Values()[0];
const auto state = result.State(0);
```

`Solve` uses local Davidson with the cached diagonal and deterministic
perturbed lowest-diagonal starts. Supply a full initial block as the third
argument to reuse trial vectors. The result owns its columns and orbital
identifiers. Check the report before using a root. The example solves for
one and three roots and evaluates each residual. `CIBinSimOptions::threads`
sets the operator's worker cap. `options.execution.max_threads` separately
controls the solver's vector operations. Run the installed SDK
example with `autoqc run examples/07_casci_symmetry.cpp` in a libcint-enabled
build. This specialization only needs the real active-space input.

- Use FP64, one common real spatial frame, a spin-free one-body term and
  eightfold-symmetric Coulomb integrals in chemists' order. Preparation
  requires matching orbital and frozen identities and shared integral views,
  as produced by `Restricted`. It checks the individual pair swaps as well
  as pair exchange, and requires structural zeros between forbidden charges.
  Supported groups have real one-dimensional Abelian irreps. Independent
  spin frames, complex or spinor integrals and CSFs cannot use this action.
- `op.Dimension()` is the full selected sector size D. `op(x, y)` handles a
  single vector. `op.ApplyBlock(x, y)` overwrites disjoint local
  `[D,nvec]` arrays, including strided views, and accepts zero columns.
  `op.DiagonalInto(d)` writes D values. Each worker owns a disjoint range of
  output α rows. MPI builds support these local calls on complete inputs.
  Distributed STP remains available for owner-local vector fragments.
- Preparation borrows the source only while reading it. The operator retains
  the molecular resource owner, copies the selection and stores numerical
  factors. The columns in `op.Identity()` and the span returned by
  `op.Diagonal()` borrow operator storage. Copy the diagonal with
  `DiagonalInto` to retain it across updates.
  Call `op.Refresh(next_hs, sector)` after updating data versions.
  The one-argument form keeps the same labels. The frame, columns, occupations
  and symmetry must match. All allowed edges survive zero coefficients.
  Use a new operator for structural changes. Calls on the same operator
  require exclusive access to its scratch and weights.
- `CIBinSimOptions` defaults to one worker, a window of 256 β source strings
  and up to three columns per panel. Wider blocks are processed in batches.
  `Threads()` reports the admitted team cap. `Bytes()` includes
  `WorkspaceBytes()` for all workers. `PeakBytes()` also accounts for
  temporary addressing tables. Before enumerating any transitions, the
  planner checks that the selected diagonal can fit. An empty sector needs
  no edges or panels. The planner shrinks panels to fit the local budget
  and rejects a budget below the minimum. Davidson additionally admits
  the retained result, optional starts and its solver workspace. Caller
  inputs and BLAS/OpenMP internal allocations have separate lifetimes.
  The byte queries count dynamic buffer payloads. Each spin irrep must fit
  a 32-bit string count. Preparation limits the sum of squared channel
  counts to 2³¹−1, leaving one bit in each 32-bit key for the fermion sign.

The implementation uses the shared spin-string factorization described by
[Li et al.](https://arxiv.org/abs/2612.32130) and the separation of topology
and numerical updates in the
[BinSim DGEMM reference](https://github.com/halili138/BinSim/tree/eb2f848cbb013abd7be605669e9b4cb7b4f90507/dgemm).
It computes real factors analytically in AutoQC. No external solver, Pauli
expansion or numerical SVD is needed.

The diagonal includes the supplied core once, occupied one-body terms,
same-spin \(J-K\) pairs and opposite-spin \(J\). A single hop uses its
fermion sign, the one-body and same-spin \(J-K\) weight and the other
string's Coulomb field. The two-occupied to two-vacant substitution
\(r<s\to p<q\) uses \((pr|qs)-(ps|qr)\) with the sign of
\(a_p^\dagger a_q^\dagger a_s a_r\). Sparse rows use single-spin links.
Dense enough rows use bounded slabs of those weights for GEMM.

For distinct orbitals \(u=(p,q),p<q\), let
\(T^u=a_p^\dagger a_q+a_q^\dagger a_p\).
For compatible transfer irreps the mixed action is
\(\sum_{u,v}(pq|rs)T^u_\alpha C(T^v_\beta)^\mathsf{T}\), including
\(u=v\) with unit multiplicity. For a fixed output α string, a signed
weight gather and a GEMM contract the allowed α hops against a window
of source β strings and roots. The signed β hops consume that panel
immediately. The two axes share tables for equal occupations. The
`SingleEdges()` and `DoubleEdges()` counts are stored directed single-spin
links, independent of the number of roots. No joint edge list, C1
expansion of a selected sector, or full Hamiltonian is materialized.

## Fixed-total-spin CSFs

Bind `Method<CIHamiltonianView<T>, SpinCSFFCI,
SymmetrySpec<Group, FixedTotalSpin>>` with a spin-free, interleaved
spatial Hamiltonian in a common orbital frame. Call
`solver.Prepare(CISpinCSFSelection{twice_spin, symmetry}, options, context)`.
The spin label is `2S` and the operator uses the highest-weight component
`M_S = S`. The input electron count is for the active space. A frozen
spatial orbital is doubly occupied and contributes the square of its irrep
to the frozen determinant. For an ordinary point group, pass one irrep
label per active or frozen spatial orbital in the matching column order.
This is also the frozen-label convention for interleaved spatial input to
the spin-orbital determinant solver.

`FreezeRestrictedCIInto(full, effective_one)` prepares a closed-shell
frozen core from canonical restricted MO integrals. In `full`, list the
selected active orbitals first and the doubly occupied frozen orbitals
last. Frame columns may be noncontiguous. The size of the caller-owned
effective one-body matrix selects the active prefix. The result retains
both column maps, folds the frozen core into the effective one-body
matrix and scalar energy, and borrows the active ERI slice from the
original integrals. The source column list and ERIs and the effective
one-body matrix must remain alive while using the result. With already
normal-ordered integrals, pass the active and frozen maps directly on
`CIHamiltonianView`. RDMs describe the active orbitals.

The distinct row table (DRT) counts the complete paths through electron
number, intermediate spin and point-group irrep. `BasisPathInto` returns
the orbital steps for a CSF address. `ForBasisDeterminants` visits its
normalized determinant expansion in alpha-then-beta creation order. The
determinant callback uses caller-provided scratch valid for the visit.

`ForBasisGenerator(ket, p, q, destination, callback)` enumerates the matrix
elements of the spin-free generator `E_pq = Σσ a†(pσ) a(qσ)` directly in
the DRT. The destination may be a different irrep of the same orbital and
spin space. The operator charge selects that sector. Diagonal generators
return the orbital occupation. For a substitution, the bra and ket share
their steps outside the endpoints and differ in prefix spin by one-half
between them. Each surviving branch carries one reduced spin amplitude.
The endpoint factors, spectator recoupling factors and fermion phase give
its signed link weight. The decoded ket records the next occupied site
and runs of raising or lowering steps among the singly occupied sites. The
walker jumps across empty spectators and rejects two single-occupation
endpoints in the same segment because their relative spin cannot close.
All channels reuse this row scratch. The call is rank-local and returns
global destination basis addresses through a synchronous callback.

For the spin-summed two-body operator, use
`e_(pq,rs) = E_pq E_rs - δ_qr E_ps`. Its first term joins
`E_rs |ket⟩` and `E_qp |bra⟩` at a common intermediate DRT row.
An intermediate row has the same electron number and total spin as both
states, and its irrep is fixed by the applied generator. The join and
the one-body correction use CSF links throughout.

With the graph operator, `CSFProjectedMatrixInto` takes sorted global CSF
addresses and builds the Hamiltonian block directly from these links. For
each excitation charge it joins links at the same intermediate CSF address,
contracts the two channel indices with the corrected integral matrix, and
adds the core energy on the diagonal. Each MPI rank supplies the same
addresses and receives the small projected matrix. The same gather,
contract and scatter steps apply the Hamiltonian to the full sector
without storing the CSF Hamiltonian.

Molpro's MULTI routines `cmlist`, `mugamd`, and `csfc` reuse coupling
matrices grouped by orbital configuration and contract by excitation
symmetry. MULTI factors a substitution through an \(N-1\)-electron
configuration. AutoQC evaluates the complete substitution along the
\(N\)-electron, fixed-spin DRT. The Molpro FCI command uses the
Knowles–Handy determinant solver. The MULTI comparison uses
`src/multi/mucsf.F` from the Molpro 2010.1 source archive.
[Molpro FCI manual](https://www.molpro.com/manual/doku.php?id=the_full_ci_program)

For singlet N₂ CAS(10e,14o) in Cᵢ, the Molpro MULTI wavefunction record was
mapped to all 501,368 DRT paths using its orbital occupations and
Yamanouchi spin-coupling order. Applying the AutoQC graph operator to the
two imported eigenvectors gave complete residuals of
\(1.71\times10^{-9}\) and \(5.23\times10^{-9}\) Eh in local and two-node
four-rank runs. The spin-coupling order is defined in `src/mrci/cicon.F`
in the same Molpro source archive.

The Hamiltonian diagonal uses the occupations and prefix spins of each DRT
path. The exchange contribution between singly occupied sites follows
`P_pq = 1/2 + 2 s_p·s_q`. Projecting a site spin successively onto the
coupled prefix spin gives all exchange terms in quadratic orbital work.

The hybrid σ transforms only the determinants referenced by the current
removal panel. It reuses each transformed coefficient across the channels
of that panel, applies the existing spatial integral contraction, and
projects back by the adjoint spin transform. MPI owns CSF coefficients
and reduces only the bounded removal panel.

For fixed total spin, `solver.Prepare(sector)` and the ordinary graph
CASSCF solve give signed links up to half the remaining operator budget.
The smallest allowance across ranks sets the limit. To choose a fixed
cap, pass `CISTPOptions{.cached_link_bytes = bytes}`. An explicit
`CISTPOptions{}` or zero cap keeps the on-demand generator. Use
`kMaxAllocation` for automatic sizing when setting other options.
`PrepareSTP` retains its own defaults.

The native graph groups
`E_pq` by excitation irrep and visits the corresponding full intermediate
DRT at the same electron number and total spin. For each intermediate
page it gathers a block of roots through native links, contracts the
integrals with GEMM, and scatters through the same links with the adjoint
orientation. A corrected integral matrix that fits in packing scratch
can be reused across pages of a symmetry block. The optional larger scratch is
bounded by one intermediate panel and the remaining operator budget. The
GEMM row tile still follows `pair_rows`. Blocks that exceed the available
scratch are packed a tile at a time on each page.
The graph folds the one-body correction
`h'_(pq) = h_(pq) - Σ_r (p r | r q)/2` into the channel matrix using the
number operator. Vacuum contributes only the scalar core. The option
applies to both dense and exact compressed input to `ApplyBlock` and
`ApplySparseBlock`. For small compressed blocks, the graph uses forward
generator links from the stored coefficients, marks reached pages in a
bounded window and combines those marks across ranks. Only reached pages
are contracted. Every rank scatters to all connected rows it owns,
including rows outside the input support. Larger compressed blocks use
the dense page schedule with exact coefficient lookup.

The cache budget counts complete pages of owner-local signed links. When
the intermediate row and the combined owner row and channel each fit in
32 bits, a cached link stores those two fields and its full double-precision
weight. Larger graphs retain full-width addresses. Later pages are regenerated
exactly. For compact indices, self-dual orbital irreps, at most 64 orbitals
and at most 48 possible single occupations, preparation can share a graph
of paired DRT prefixes. An open substitution records the first endpoint
and the signs of the electron and twice-spin differences. At closure the
remaining suffixes have identical ranks, so one edge supplies an interval
of links with one recoupling weight. A rank counts a fully owned prefix
from its stored multiplicity and expands only prefixes crossing an ownership
boundary. Workers count and fill disjoint intermediate rows. The
prefix graph and fill cursors use temporary space in the cache budget.

When that scratch does not fit, the row generator remains available.
Distributed row counting uses the adjoint relation to count all excitation
irreps from each owned row. A partial cache always ends at a complete page.
A row-indexed cache stores each intermediate CSF address once as a link
range. When the cache covers a complete symmetry bin and the owner holds
at most a third as many rows as that bin, preparation can generate the
weighted links directly from the owned CSFs and group them by intermediate
address. The temporary records for one bin must fit alongside the cache
within the link budget. In the shared-weight layout, a staged record with a
16-bit channel stores the intermediate address, channel and weight code.
One record per source CSF supplies its link count. The inverse generator
can populate partial bins without staging space. Each link stores its
packed owner address and channel with the original double-precision weight.
`CachedLinkBytes()` includes the offsets. The planner uses row indexing when
it retains more links in budget or saves space for a dense owner slice. Sparse
owner slices can use flat storage to scan links directly. Gather and scatter
reuse the same cached page ranges.
For larger row-indexed caches, separate arrays store a 32-bit owner address
and channel field and a 16-bit weight index, for six bytes per link. A bounded
table stores both signs of each distinct magnitude at full double precision.
The table is charged to the link budget.
Even when the budget would allow more than 32 bits of offsets, a graph
whose links fit in the compact index range remains eligible.
If the table fills or the compact layout cannot be admitted, preparation
uses the original weight storage.
Each decoded path supplies the prefix
address and fermion parity for every channel. The generator follows the
DRT between its two endpoints and adds the unchanged suffix rank in the
intermediate irrep. When the irrep changes, decoding the source path counts
preceding edges in the destination sector during the same traversal.
At each site the generator descends through edges with the required
occupation, adding the suffix counts of earlier edges to the address.
Between endpoints each DRT branch carries one reduced
rank-1/2 spin amplitude. Singly occupied spectators update the amplitude
with a tabulated recoupling factor, while empty and doubly occupied
spectators leave it unchanged. Empty spectator edges have zero address
offset. The closing endpoint must restore the ket's electron count and
prefix spin, leaving at most one compatible bra edge for each branch.
The generator adds the counts of edges preceding it and the unchanged
suffix rank, then contracts both spin components to give the spin-free
generator link. The recoupling table uses linear storage in the largest
intermediate twice-spin. Each rank uses DRT suffix counts to skip branches
outside its owned coefficient interval.
Every substitution leaves the prefix before its first endpoint intact. In
the destination DRT, the reachable addresses of successive intact prefixes
are nested intervals. A bounded walk can skip every channel whose first
endpoint follows a prefix that misses the requested address interval.
MPI sums the bounded intermediate panels
and writes only owner-local output rows. Use `PrepareSTP` with default options for hybrid σ.

If both orbital pairs of the two-electron integrals have exact exchange
symmetry, the corrected one-electron matrix is exactly symmetric, and each
pair lies in the same excitation irrep as its transpose, native graph σ
uses one channel for both directions of each off-diagonal pair. Gather
adds the two generator contributions, and scatter uses their shared
contracted value. Dense, sparse-input, and projected actions share this
layout. Preparation agrees on the layout across ranks and falls back to
directed channels if any rank cannot use it. State and transition RDMs
retain directed generators.

With a complete native graph link cache locally or on every MPI rank, σ
batches more intermediate rows when an application uses fewer roots than the prepared
panel can hold. It reuses the existing panel buffers and preserves the
configured transfer limit for each MPI slice. The cross-node reduction omits
channels that the intermediate row's occupations and spin steps rule out.
For singly occupied endpoints coupled in the same direction, an opposite
spin step must occur between them. Every rank derives the same mask from
the DRT and restores zeros before contraction.
Without a mask cache, the cross-node reduction builds masks in the
contraction buffer. Cache preparation and page fallback use the configured
`spectators` size.

For complete local caches, workers process disjoint intermediate rows
with single-threaded BLAS. The first worker accumulates into the output.
Each extra worker owns a panel pair, packed coefficients and a partial
sum for up to two columns of the local CI coefficients. A row-wise
reduction combines partial sums. These buffers count toward `op.Bytes()`
separately from `CachedLinkBytes()`. The planner limits extra storage to
half the link bytes and half the remaining scratch allowance. It uses
fewer workers when needed. The thread limit follows `options.threads`
and the execution policy. The serial path handles partial caches and
backends without concurrent single-threaded BLAS calls.

The graph can cache bit masks for the intermediate rows using spare link
cache budget. With a complete link cache on all ranks, it uses this cache
across nodes, or on one node when a full work panel exceeds the configured
transfer slice. The operator's memory budget includes the masks. The
packed panel is still split at the caller's transfer limit.

With one rank per node and a complete graph link cache, spare cache budget
can also retain the ownership of each intermediate row. A row whose gather
and scatter links belong to one node already has its full input there. The
reduction sends only shared rows, using the same channel masks and transfer
limit. Ownership is computed from cached addresses during preparation.
When the masks are cached, the action packs through the full existing
work panel and checks its packed length once. MPI splits the packed
payload at the configured transfer limit and keeps up to four slices
outstanding on the context communicator.

On one node, a complete C₁ graph with shared weights can partition the
intermediate CSF rows. The intermediate and coefficient spaces coincide
and the CSF generators obey `E_pqᵀ = E_qp`, even with complex integral
coefficients. Transposing the link index and exchanging p and q lets each
rank contract both factors of the same middle rows. Each root then needs
two vector sums. The core energy is added once on the output owner.
The index costs six bytes per link plus 32-bit row offsets. The two
vectors and worker reductions are charged separately. The original
directional links remain available for RDMs. This route currently requires
at least 1024 rows per rank and at most 32768 CSFs. A width or memory
limit on any rank keeps the original panel strategy on all ranks.

On a single MPI node, a complete cached graph with more CSFs than elements
in a work panel can gather into a shared MPI window. Each rank sums and
contracts a disjoint slice of complete intermediate rows. The shared
result holds the contracted panel, which each rank scatters to its local
CSF coefficients. For a large excitation irrep, each shared batch draws
rows from separated intervals of that irrep to balance the owner-local
link work before publishing the panel. One- and two-root link traversal
uses fixed loop bounds. The shared batch can hold up to eight work panels.
Workers scatter the previous batch and gather the next in the same team,
then contract the rank's slice in tiles that fit their private panels.
Only the calling thread enters MPI. The budget reserves one shared batch
per rank and one additional batch on rank zero. Rank zero alternates its
two buffers so the sum can start in place while the previous result is
still available to all readers. If any rank cannot admit the window, the graph
tries progressively smaller batches before using the ordinary panel
reduction with the configured transfer limit. A graph eligible for the
shared window reserves the fallback mask buffer during preparation if the
budget admits it. It fills that buffer the first time the fallback needs it.

Large cached graph actions on several MPI nodes can group the panel
preflight and sum by shared-memory node. Only node leaders exchange
between nodes, and each node broadcasts the result of each slice. The
graph requests this path when the support masks fill at least one
intermediate work panel in bytes, to amortize setup across many pages.
On this path the graph batches additional rows up to the work panel and
BLAS limits. A complete cached graph can reserve four times its original
panel capacity when the masks still cover that capacity in bytes and all
ranks can admit the larger scratch. One preflight covers the packed panel,
which MPI then reduces in slices bounded by the configured transfer limit. For a
multi-slice panel, node leaders can keep up to four inter-node sums
outstanding. Each batch completes before broadcasting its results.
When cached row ownership fits the budget, these panels carry shared
rows first and node-private rows last. Each node reduces its entire
panel, and its leader exchanges only the shared prefix. Preflight checks
the total length within each node and the shared length across nodes.

The caller can raise `ExecutionPolicy::transfer_bytes` to reduce the number
of slices in each panel. On the N₂ singlet sector with 85,092 CSFs
and four ranks across two nodes, setting it to 1 MiB reduced the
verified two-root Davidson median from 5.76 to 3.84 s. The graph
allocation and complete residuals were the same.

For a complete cached graph with contiguous rank groups on each node,
preparation can reserve a mask of reachable channels per rank. The
planner compares the number of values each node would send with the
packed reduction length, including duplicate rank contributions and
node-private rows in the estimate. When every node sends fewer values
and the workspace fits, the owner gather exchanges each rank's exact
channel contributions. The receiver sums overlapping contributions
before contracting the panel and scattering to its owned CSFs.

With complete indexed links and an admitted weight-code cache, the
graph can also exchange the distinct CSF coefficients needed by a
group of intermediate rows. This route requires at least a twofold
reduction in the number of values sent relative to the channel
packets. The owner gather uses disjoint rank segments. The receiver
reconstructs each needed intermediate row from the exact cached
weights and scatters only its owned coefficients. Every packet covers
a strict subset of the CI addresses. Row offsets delimit each rank's
links. Each link stores a 32-bit coefficient and channel address and
a 16-bit weight-table code. The receiver can skip intermediate rows
without local scatter links directly from the offsets. The plan charges
the cached links, offsets, and peak preparation and numeric workspace
to the operator budget and the requested cache allowance. The packed
weight codes admit groups of up to eight ranks.

When the sector has at least as many rows as the work panel has elements,
paged graph actions can batch up to two pages across nodes if every owner
has sufficient staging scratch for its uncached links. A batch that crosses
an owner's cache boundary reuses the resident prefix and stages the remaining
rows. Each batch packs structurally supported channels and respects the
transfer slice limit. With one rank per node the batch uses ordinary MPI reduction.
Layouts with multiple ranks per node group reductions by node even when
the staging budget limits the action to one page. If an unusually dense
row fills the scratch, the remaining links are regenerated in order.

Paged actions can also use node ownership. Preparation marks each base page
from the owner-local cached or regenerated links in that page. A merged
panel uses the ownership of each constituent base page. The operator
retains one byte per base page and channel masks for only the active panel.
The metadata and temporary ownership tags fit within the remaining operator
budget and are capped by the configured page link staging allowance.

Set `CISTPOptions::csf_page_link_bytes` to reserve bounded scratch for a
native graph σ page during operator preparation. The scratch uses the same
address-width check and full-precision weights as the resident link cache.
Gather and scatter share the retained links across root batches. If a row
would exceed the scratch capacity, the graph regenerates that entire row and
subsequent rows on demand in their original order. The scratch defaults to
zero and is included in `Bytes()`. Use `cached_link_bytes` to retain links
across separate σ applications.

`SolveWithCSFGuessInto(space, selected_count, initial, values, output, roots,
options, workspace, owner_diagonal)` selects the lowest diagonal CSFs in the
prepared graph sector. Equal entries are ordered by global CSF address. The
initial bank is overwritten with `options.nroots` trial columns. Each MPI
rank starts with its own diagonal and exchanges bounded candidate lists. The
same diagonal is used by Davidson. `CSFGuessWorkspaceBytes(selected_count)`
gives the temporary operator-budget requirement per rank. Leave this much
headroom after admitting integral/link storage and count the caller's
coefficient banks, diagonal and Davidson workspace separately.

Pass `CISpinCSFPreconditioner::kPSpace` as the final argument to reuse the
small eigensystem during Davidson. The correction solves the shifted P-space
block in that eigenbasis and uses the usual diagonal inverse on the remaining
coordinates. Both parts apply the sign-preserving denominator floor and
report its use. MPI only exchanges the selected residual entries when the
P-space rows span ranks. Query the workspace with the same preconditioner
mode. The eigensystem and two short vectors remain live during iteration, and
the projection panel is released before the first iteration. The default
is `kDiagonal`.

To supply your own P-space addresses, call
`CSFProjectedMatrixInto(selected, matrix, panel)` on a native graph operator.
`selected` holds strictly increasing global CSF addresses and `matrix` is a
contiguous row-major square array in that order. The block includes the core
energy. `CSFProjectedWorkspaceElements(selected.size())` gives the number of
scalars in the caller-owned panel. The panel holds the selected columns of
one intermediate page. Budget it together with the small matrix and the
eigensolver workspace. The graph marks pages reached by the selected
CSFs in a fixed-size window. Within a reached page it packs only the
intermediate rows with generator links, using the existing panel storage.
All MPI ranks pass the same addresses, contract disjoint pages, and receive
the same reduced matrix.

Diagonalize this block with `EighInto` locally or `DistributedSpace().ProjectedEigh`
collectively. Embed the selected eigenvectors at their global CSF addresses,
with zero coefficients elsewhere. In MPI, use `LocalBegin()` and `LocalRows()`
to embed only the owned rows. This supplies trial columns to the existing
Davidson entry points, which still apply the full Hamiltonian and recompute
the full-space residuals.

With native graph operators, `SpinFreeRDMInto(bra, ket, one, two)` fills
the active spatial 1- and 2-RDMs in caller-owned arrays of shape
`{K,K}` and `{K,K,K,K}`. The index order is the same as in the
spin-orbital RDMs, with the spin of `p` summed with `q` in the 1-RDM
and the spins paired as `(p,r)` and `(q,s)` in the 2-RDM. Pass a ket
operator after `bra` for a transition between sectors in the same orbital
frame. The graph joins intermediate pages of the same irrep and contracts
the generator panels as `Q_bra† Q_ket`, then subtracts the one-body
normal-ordering term. When both vectors use the same prepared graph, each
page traverses its generator links once. A state uses one panel for both
sides of the contraction. It reflects one triangle of the generator Gram
matrix before the normal-ordering correction. When the panel workspace
has spare capacity, each irrep's Gram block accumulates across pages
before writing the density tensors. Local state and transition densities
within one fully cached graph can reuse the worker panels for private Gram
blocks. Smaller workspaces accumulate the density one page at a time.
Different total spins give zero. MPI reduces each symmetry block in a panel sweep to the root,
which supplies both output views. Across nodes, both resident and paged
graphs batch intermediate rows in the existing panel workspace. The
planner first reserves the Gram block when it fits alongside a base page
and its masks. Larger packets use the remaining panel capacity, and MPI
splits each packed packet at the context's `ExecutionPolicy::transfer_bytes`
limit. A batch that straddles the resident prefix reuses those links and
generates the rest.
The reduction packs each panel using its occupation mask when the workspace
can hold the masks. A transition within the same prepared graph reuses one
mask for both panels of a symmetry block. The planner counts its storage
once. The root restores the structural zeros before contracting the density.
For a block spanning several panels across nodes with multiple ranks,
each node first reduces its local contributions. Its representative then
participates in a reduction across nodes. The requested output rank serves
as the representative of its node and receives the complete panel directly.
`RDM1Into` and `RDM2Into` give spin-orbital densities through the removal
panels, including spin-changing transitions.

[N₂ SDK input](../examples/07_casci_symmetry.cpp)

## Non-Abelian spinor double groups

The complex spinor binding accepts `SymmetrySpec<DoublePointGroupTable<G>>`
with `G` equal to `kD2`, `kC2v` or `kD2h`. For this binding, call
`solver.Prepare(widths, CIDoubleGroupSelection{doublets, irrep, row,
frozen_doublets}, options, context)`. The selected orbital frame must
contain complete doublets, each in adjacent row-0, row-1 order in the
parent table's gauge. Use `CIDoubletLabelsInto` for checking and extracting
these labels from X2C or DHF point-group metadata. Any
frozen columns form fully occupied doublets with total irrep identity.

The exterior-power action of a diagonal half-turn, the central element,
and the other half-turn or reflection fixes the parent irrep. Odd-electron
coefficients occupy one row of a two-dimensional irrep. The multiplicity
ordering is shared across rows, with the partner phases fixed by the
parent group matrices. Even-electron basis vectors are fixed determinants
or normalized, signed combinations of two partner determinants.
`BasisComponentsInto` returns the occupations and weights, and
`Dimension()` gives the multiplicity at the selected row.

Preparation checks that the one- and two-body matrices obey the diagonal
selection rules and commute with the partner swap to floating-point
roundoff. Weighted removal links evaluate the full projected action in
the compact basis and include the paired off-diagonal term in its diagonal.
For one-dimensional parent irreps with exact swap covariance, the one-body
path keeps one of each pair of exchanged channel irreps. The two-body path
keeps one representative from each spectator orbit. A two-member orbit
contributes twice through the two adjoint link weights, and a fixed
spectator contributes once. The two terms make this decision separately.
Terms with swap covariance only to roundoff keep all their swap partners.
In an odd-electron sector the swap exchanges the two target rows.
For sectors with at least three electrons, STP can absorb the
one-body operator into the same-charge two-body blocks. If the pair
contraction folds spectator orbits, the one-body operator must also have
exact swap covariance. In an exterior pair, the one-body operator acts on
each of the two electrons with the
identity on the other. Scaling this pair contribution by (1/(N-1))
counts each electron once. When every rank can reserve the complete
effective pair blocks from its remaining link-cache allowance, the
Hamiltonian action needs only the (N-2) panels. The (N-1) links
remain available for the orbital 1-RDM, and the stored input integrals
keep their original conventions. Smaller caches use the separate
one- and two-body contractions. MPI communicates bounded panels with
owner-local multiplicity coefficients.
For dense cross-node actions with paged odd-electron links, each page
records the removal channels that are vacant in its spectators. The
reduction sends only those entries, and the contracted panel restores
the occupied channels as exact zeros. The page can use spare removal-link
and root-lane capacity to process more spectators from the same symmetry
bin in one reduction. The mask uses one page of budgeted scratch and
serves every root tile of that page. If any rank cannot reserve the mask,
the operator uses the ordinary page transport. When multiple ranks share
a node and the sector has at least as many rows as the work panel has
elements, the reduction also groups ranks by node.
[X2C SDK input](../examples/08_casci_relativistic.cpp)

### Kramers real arithmetic

For D₂*, C₂v* and D₂h*, bind
`Method<CIHamiltonianView<std::complex<double>>, SpinorFCI,
SymmetrySpec<Group, NoSpinRestriction, RequireTimeReversal>>`. Prepare
the chosen sector with `CIDoubleGroupKramersSelection{sector, active, frozen}`.
The last two fields are the one-particle antiunitary actions of the selected
columns. The standard gauge is `Theta e[2i] = e[2i+1]` and
`Theta e[2i+1] = -e[2i]`. `CIDoubletKramersActionInto` obtains this action
from an SCF state prepared with time reversal, using caller-owned scratch.
Frozen columns must also form complete Kramers pairs.

Preparation checks time-reversal covariance of raw `h` and `g`, the
unitary group rules, and the reality of each retained contraction block
to numerical roundoff. Both actions use real Davidson vectors and MPI
banks. The explicit STP action uses real panels and GEMM. The generalized determinant occupations
and row multiplicity are those of the unitary double-group basis. For
even electron counts Theta preserves the row. For odd counts it exchanges
the two quaternionic rows, so the Schur multiplicity matrix is real
in this gauge and the two rows account for the Kramers degeneracy.
Broken time reversal is rejected by this binding. The ordinary complex
binding remains available for that Hamiltonian.
[Kramers basis and operator checks](../unit_test/ci/double_group_fci_test.cpp)

For an odd-electron quaternion-group irrep, solve one row and use
`op.CopyPartnerRowInto(coefficients, partner, output)` to write the same
multiplicity coefficients into the other prepared row. Both operators use
the same active frame and Hamiltonian. Each row's exterior-power phases
are already encoded in its basis. Distributed copies keep each coefficient
on its owner. Apply the partner operator to check the transferred roots'
full residual, including any roundoff in the integral covariance.

Independent irreps can solve concurrently on node-local subcommunicators
created with `ExecutionContext::Split`. Supply a color for each assigned
node and prepare that irrep's operator and coefficient banks on the child
context. The Davidson and partner checks then communicate within the child.
Cross-sector transition densities require both states on a common context.

The N₂⁺ Dirac–Coulomb comparison used the positive-energy projector of
neutral N₂ at 1.10 Å. Freezing the three lowest Kramers doublets left seven
electrons in fourteen spinors. The calculation used STP explicitly to
solve one row of each fermionic D₂h* irrep and checked the residuals
of both Kramers partners. It compared the combined dimension and three
lowest pairs with an independent determinant diagonalization using PySCF
orbitals and checked the state and transition densities.

### Compile-time spinor integral storage

`CIDenseSpinorInput<Rkb4C, Symmetry>` and
`CIDenseSpinorInput<Spinor2C, Symmetry>` write canonical antisymmetric pairs
for an explicit double group. `CIDenseSpinorInput input(problem, reference,
inactive, active, local)` deduces the representation and symmetry from a
compile-time double-group SCF binding. `CISpinorIntegralScalar<Symmetry>`
selects the following scalar types with `RequireTimeReversal` in the verified
SCF convention.

| Double group | Scalar | A/B parity of nonzero quartets | Inversion parity of nonzero quartets |
|---|---|---|---|
| C₁* | `std::complex<double>` | Either | — |
| Cᵢ* | `std::complex<double>` | Either | Even |
| C₂*, Cₛ* | `std::complex<double>` | Even | — |
| C₂h* | `std::complex<double>` | Even | Even |
| C₂v*, D₂* | `double` | Even | — |
| D₂h* | `double` | Even | Even |

The general spinor adapters and bindings without certified time reversal
retain complex integrals.

For a double-group X2C molecular-projector reference, call
`CIDenseSpinorInput<Spinor2C, Symmetry>::PrepareMolecularProjector` with the
bound SCF method, its result, the bound `X2CMP` projector, the two column
selections, and the execution context. The adapter checks the projector
against the reference and lifts only the selected columns. It contracts the
physical RKB one- and two-electron operators, including the projector's
Coulomb, Gaunt, or Breit model and one frozen-core contribution. The active
Hamiltonian retains the original two-component frame, column addresses, and
`kX2CMolecularProjector` identity. It uses the scalar and charge rules in
the table. The optional typed row target supports bounded HDF5 output.
A multi-rank context splits the two-electron AO shell work. A certified
time-reversal binding also accepts `Transform::kKramersPacked`.

Preparation verifies the SCF convention and complete active and frozen
doublets where required. The one-body matrix connects equal diagonal
charges. A pair charge is the product of its two spinor charges. When the
double-group binding matches the verified SCF model, the AO contraction
computes only same-charge pair blocks. The canonical output supplies
exact zeros between charges. Other symmetry-adapted bindings validate those
entries against roundoff after contraction. This enforces the even A/B selection
where a diagonal half-turn is present, and inversion parity where the
group includes inversion. Direct antisymmetrized contraction and the one-body
transform check the imaginary component before storing a real entry. The same
selection rules apply to Coulomb, Gaunt, and Breit.
[Zhang and Liu, Supporting Information sections 1.1–1.2](https://arxiv.org/html/2407.10479v2#A1)

Native canonical preparation checks the Hermitian relations and, when the SCF
binding certifies them, the signed doublet exchange or time-reversal
relations. It averages symmetry-related entries when the discrepancy exceeds
the canonical validation tolerance but remains within the native contraction
roundoff envelope of `1e-11 * max(1, abs(a), abs(b))`. Larger discrepancies
fail preparation. This also applies to native rows sealed by
`CIPairScratch`. Imported canonical integrals keep the strict validation
tolerance.

The canonical output uses the selected type both in memory and through a
`CIPairRowsTarget<Scalar>`. When the model certifies multiple pair charges,
resident output stores the nonempty same-charge blocks in column-major order
as `CIHamiltonianView::pair_blocks`. Its `CanonicalPair` accessor gives zero
between charges. `CIPairScratch` writes one dataset per nonempty charge and
reconstructs canonical rows in their global order using bounded row pages.
Both representations store `sum_g P_g²` values for `P_g` pairs of charge
`g`. `CIPairScratch::StoredBytes()` measures the logical payload after
sealing, and `Stats()` reports transferred bytes including validation and
roundoff repair. Targets that expose only the canonical row callbacks
receive dense rows.

STP borrows resident blocks when their channel order and scalar type match
its contraction. The STP operator and Davidson keep real arithmetic with
the real Kramers binding.

AO-to-MO contraction uses bounded complex staging. For a charge partition
the conversion tile is bounded by the largest charge block width. All
charge blocks for a tile share one AO shell sweep and the first sweep also
builds the inactive-core contribution. Multiple canonical row tiles can
require multiple sweeps.

For a certified Kramers binding, pass the adapter's
`Transform::kKramersPacked` after the optional row target to select the
raw-integral representation of SI §1.1. This path groups ordered densities
by charge, identifies their signed Kramers partners, and contracts one
representative per exchange and conjugation orbit. Coulomb and magnetic
contributions have separate representative matrices in a shared shell
sweep. The rectangles for one operator component share the ordered density
panels and their first contraction for each AO shell quartet. Coulomb,
Gaunt, and Breit terms with identical operators on the two density legs
evaluate each unordered pair of AO shell pairs once. For distinct shell
pairs, the same raw block feeds both orientations. The magnetic `LSSL`
quartets also supply `SLLS` through electron interchange. In C₂v*, D₂*,
and D₂h* with certified time reversal, the second contraction projects onto
the real component with DGEMM and stores one `double` per raw representative.
Complex bindings accumulate both components. Output rectangles of up to
eight entries use a native contraction, and larger rectangles use ZGEMM.
The real path uses the signed Kramers relations and simultaneous reversal
of both density pairs under Hermitian conjugation. The adapter reconstructs
the two chemists' terms of each antisymmetrized pair and emits canonical
resident or HDF5 output. The
representative matrices are temporary resident allocations and count
toward the phase memory limit. The real transform uses compensated
partial sums when the remaining local workspace admits them. Each
compensated representative uses one scratch double and one float.
When the workspace admits an extra bra and ket buffer, the packed
transform retains two recent density panels on each side within the shell
sweep. This reuses panels across electron-interchanged shell pairs.
The default uses direct antisymmetrized pair contraction.

For native 2C or 4C pairs, `CIDenseSpinorInput::PrepareKramersPackedCollective`
uses the certified Kramers transform across the supplied context. All ranks
supply the same converged SCF frame and ordered inactive and active columns.
Each rank visits a disjoint cyclic sequence of raw shell tasks, preserving
the Kramers and electron-interchange reuse of each task. Rank zero adds
the bare one-electron and nuclear terms. The context sums the partial
active one-body matrix, typed raw representatives of each operator component,
and frozen-core energy. The real kernel merges batches of 64 double-precision
contraction updates with a double running sum and a float residual per
representative. It rounds the residual to float after recovering the
addition error in double. The native complex 4C Gaunt and Breit
contractions merge batches of 128 updates into extended-precision running
sums. The representatives retain their complex double-precision type.
Preparation releases the contraction workspace before the collective
reduction and row reconstruction. Each rank
reconstructs antisymmetrized rows from the complete representatives and
checks numerical covariance. With an optional
rank-local row target, each rank writes and seals its own HDF5 data in bounded
tiles, using one dataset per occupied charge when the pairs have multiple
charges. The temporary packed representatives are resident on each rank.
The target callbacks run locally, and the target owner must outlive the view.
The resident result owns its canonical blocks and can outlive the originating
SCF result.

Use `CIDenseSpinorInput::PrepareCanonicalRowsCollective` with a rank-local row
target to prepare a certified double group under a smaller memory budget.
The context agrees on the smallest writer capacity and on a contraction
tile height admitted by every rank. A contraction tile can cover several
writer tiles. Each rank contracts its AO shell shard into the same-charge
antisymmetric blocks of the current tile. The context sums the tile before
each rank writes it in chunks that fit its writer. The first sweep also
supplies the inactive-core contribution. Subsequent contraction tiles
require additional shell sweeps. The shell walker reuses electron-exchanged
AO blocks. Where one shell block represents both orientations, the
antisymmetrized transform combines them in the bra wedge before contraction.
The direct contraction uses complex spinor panels. The real binding
merges batches of those contractions in extended precision for the current
tile. Completed rows are projected into the symmetry-selected scalar before
storage. Pass an optional AO cache limit in bytes after the row target to
reuse the start of each rank's shell stream across contraction tiles. The
workspace caps the cache at the remaining preparation budget after choosing
the contraction tile. A zero cache limit evaluates each visited shell block
directly.

### Time reversal in Abelian double groups

For C₂*, Cₛ* and C₂h*, use the same `RequireTimeReversal` binding with
`CIAbelianKramersSelection{sector, active, frozen}`. `CIKramersActionInto`
extracts the partners and signs from the selected SCF columns, including when
partners are separated in orbital order. Explicit actions can also supply
quarter-turn phases. Each active and frozen pair must span conjugate orbital
labels, and the raw integrals must satisfy time reversal.

For odd electron counts, `Prepare` prepares one of the two conjugate CI
irreps. Solve the representative with complex Davidson. `TimeReversedActiveIrrep()`
identifies the partner, and `TimeReverseInto(source, partner, output)` writes
the antisymmetrized antiunitary image in the partner's determinant order. Both
states have the same energy. Prepare the partner with the same Hamiltonian and
orbital frame. Its ordinary complex symmetry binding suffices for export or
subsequent use. With MPI, the map is collective and writes only owner-local
rows. It reads needed remote coefficients in bounded batches from the source
bank. The source and destination coefficient views must be disjoint.

For even electron counts, use `PrepareKramersReal` for a self-dual irrep.
Use `PrepareKramersRealSTP` to force the STP action.
Each determinant pair supplies a normalized sum and a phase-weighted
difference. Each fixed determinant supplies one phase-adjusted coordinate.
`BasisComponentsInto` exposes their coefficients in the original orbital
order. The full determinant dimension is preserved, with real coefficients,
Davidson work vectors and distributed banks. The STP contraction uses bounded
complex integral panels. It folds conjugate charges and spectator orbits when
the corresponding integral covariance is exact, and retains every panel when
covariance holds to roundoff. State and transition densities use the complete
spectator space and return complex tensors in the original spinor frame.
[Abelian Kramers sector checks](../unit_test/ci/double_group_fci_test.cpp)

## Relativistic performance acceptance

The X2C FCI solver must be faster than ChronusQ STP-DAS and the PySCF
and socutils spinor FCI solvers. The four-component FCI solver must be
faster than BAGEL RelFCI and the PySCF and socutils spinor FCI solvers.
For each comparison, match the active Hamiltonian and CI space, requested
roots, complete residual tolerance, and physical CPU budget. Report cold CI
time through residual verification, with separate timings for operator
preparation, prepared Hamiltonian action, and the solve. Report SCF and
AO-to-MO time separately for native workflows. Identify the determinant or
symmetry sector and distinguish solver comparisons from MPI layout studies.

The fixed-integral N₂ and N₂⁺ acceptance cases use complete C₁ spaces and
verify the two lowest roots by reapplying the Hamiltonian. These are
representative cold CI measurements on matched physical cores.

| Model | Determinants | Cores | AutoQC (s) | Reference (s) |
| --- | ---: | ---: | ---: | --- |
| X2C | 230,230 | 1 | 10.57 | ChronusQ STP-DAS 69.22 |
| X2C | 7,315 | 1 | 0.240 | PySCF 71.02, socutils 173.47 |
| 4C | 7,315 | 1 | 0.254 | PySCF 76.77, socutils 216.33 |

The 4C Dirac–Coulomb case with 657,800 determinants uses active integrals
exported by BAGEL. AutoQC takes 77.86 s on one core and 49.37 s on four
cores, including preparation and residual verification. BAGEL takes
350.98 s and 115.31 s for the solve, followed by 7.89 s and 2.19 s for
independent residual verification. The two solvers reach the same
complete residual target of 2.44e-9 Eh.

## Native block2 active solve

With block2 enabled, `DMRGSolver` accepts `DMRGSector` at `SolveInto`.
In SU(2) and (S_z), give the site irreps in AutoQC's XOR convention and
the target irrep in that same convention. The sites follow the integral
tensor's orbital order. An empty site list selects C1. For multiple roots,
`root_weights` sets the relative weights of a single state-averaged MPS.
An empty weight list selects equal weights. `SpinFreeRDMInto` returns both
densities on the specified receiving rank in AutoQC's `D[p,q]` and
`G[p,q,r,s]` convention. `SweepReport` gives the sweep count, final discarded
weight, and last energy change when two comparable sweeps are available.

`DMRGSolveMode::kTrial` rebuilds the MPO from the supplied Hamiltonian and
starts from a copy of the accepted MPS. The site order, particle count,
symmetry sector and weights must match. Density and sweep queries then read
the trial until `AcceptTrial()` or `RejectTrial()`. The solver uses two MPS
tags within the supplied scratch lifetime. SGF/SGFCPX accepts the C1 sector.

## Implementation scope

| Stage | Scope |
| --- | --- |
| CI-00–03 | Local C1 spin-orbital determinant foundation, canonical integrals, multiword addressing, σ and independent finite-space tests |
| CI-04 | Local Davidson, cluster-preserving restart, complete residual and state/transition densities. H₂ full spectrum compared with PySCF using identical basis coefficients |
| CI-05 | Native two-component Coulomb, X2C molecular-projector and RKB Dirac no-pair adapters, with inactive cores and complex spinor references. All three support resident canonical pairs and bounded HDF5-to-STP pair rows |
| CI-06 | GA-backed Davidson geometry validated on one and two ranks, including unequal and empty intervals, complex remote action and coordinated failures |
| CI-07 | Complete STP catalog, signed removal links, bounded pair GEMM, and owner-local σ. Cached dense cross-node sweeps reduce each spectator over the group or within its owning node and agree on a page schedule |
| CI-08 | Fixed-Mₛ α/β determinant products, restricted and unequal UHF orbital spaces, Abelian point-group blocks, and spin-separated batched σ |
| BinSim | Default exact determinant action, complex spinors, projected sectors and a refreshable common-orbital specialization |
| CI-09a | Complete fixed-spin DRT basis, native spin-free generator links and diagonal, explicit restricted frozen cores, local or MPI hybrid and native graph CSF σ, and graph-native spatial state and transition 1-/2-RDMs. Spin-orbital densities reuse the removal panels |
| CI-09b | Abelian and D₂*/C₂v*/D₂h* spinor sectors, row and multiplicity addressing, even-electron spectator folding, and cached quaternion-group σ with exact one-body absorption and weighted coefficient packets. Abelian groups support real self-dual sectors and odd-electron dual-sector reconstruction. Quaternion-group Kramers arithmetic uses the standard gauge |
| CI-10 | Compressed coefficient input and indexed MPI exchange, opt-in bounded exact trial and Hamiltonian image banks, capacity-triggered thick restart, direction dropping, and fresh residual verification |

The primary STP reference is ChronusQ. The C1 product catalog enumerates
every allowed occupation category and uses mixed-radix string addresses.
For Abelian sectors, the current spinor code addresses symmetry-filtered
strings by prefix counts. Quaternion double groups use the exterior and CG
basis. The determinant kernels batch spectator strings and trial vectors in
the gather–GEMM–scatter contraction. In MPI, AutoQC reduces bounded
intermediate panels and each output row has one owner. A benchmark of ChronusQ's
double-buffer schedule on this dataflow found higher cross-node solve time.
The dense exchange reuses one gather buffer. The hierarchical transport
can queue several disjoint slices among the node leaders before broadcasting
the result within each node.
[ChronusQ category addresses](https://github.com/xsligroup/chronusq_public/blob/52ddf3c1cd191bb58a72d01bf54adf8d821a3ef8/include/detfactory/determinants/detscategory.hpp),
[batched σ](https://github.com/xsligroup/chronusq_public/blob/52ddf3c1cd191bb58a72d01bf54adf8d821a3ef8/include/newcibuilder/dascibuilder/knowleshandy.hpp),
[MPI σ](https://github.com/xsligroup/chronusq_public/blob/52ddf3c1cd191bb58a72d01bf54adf8d821a3ef8/include/newcibuilder/impl.hpp)

For large dense row packets, set `ExecutionPolicy::transfer_bytes` when
constructing the context. In a complex X2C C₂h* sector with 1,345,184
determinants, increasing the slice limit from 1 MiB to 16 MiB reduced the
four-node, eight-rank solve from a 43.17 s median to 36.75 s in the
initial sweep. Two repeat runs at 16 MiB took 36.75 and 37.03 s.
The Hamiltonian, action count, and verified residuals were the same.

BAGEL is the primary relativistic CI reference. Its RelFCI enumerates all
allowed A/B occupation sectors and uses one- and two-electron removal
intermediates for the spinor σ, including couplings between different
occupations. AutoQC uses that factorization with bounded panels in the
requested symmetry sector. Comparisons of σ and solver performance require
identical active integrals to isolate the effect of BAGEL's integral
factorization.
[BAGEL sector catalog](https://github.com/qsimulate-open/bagel/blob/ad8c7c89ef206dc3d39176b3c2abfcf021d643c4/src/ci/zfci/relspace.cc),
[relativistic σ](https://github.com/qsimulate-open/bagel/blob/ad8c7c89ef206dc3d39176b3c2abfcf021d643c4/src/ci/zfci/zharrison_compute.cc)

Molpro and PySCF inform the spatial paths. DIRAC supplies an additional
complex spinor and no-pair comparison. LUCIAREL uses explicit group
products and inverses to find compatible strings. DIRRCI combines an
Abelian determinant graph with signed excitation links. QCMaquis
maintains separate multiplication and adjoint tables for the double-group
part of each charge. AutoQC likewise keeps explicit charge products and
duals in its Abelian spinor sectors. The quaternion-group sectors use
the exterior-power basis described above.
[LUCIAREL symmetry](https://gitlab.com/dirac/dirac/-/blob/v26.1/src/luciarel/ciinfo_r.F),
[DIRRCI excitation graph](https://gitlab.com/dirac/dirac/-/blob/v26.1/src/dirrci/cidirr.F),
[QCMaquis charge tables](https://github.com/qcscine/qcmaquis/blob/v4.0.0/src/framework/dmrg/block_matrix/symmetry/nu1dg.h)

The local source audit (`plan/ci/AutoQC_FCI_source_audit.md`) records the
applicable CFOUR and MRCC references.
