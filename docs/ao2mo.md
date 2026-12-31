# AO→MO

Exact spherical Coulomb transforms support real packed incore execution and
bounded integral-fed outcore execution, including explicit alpha/beta complex
spinor coefficients, MPI half redistribution and owner-local native HDF5
output. Local dense four-quarter transforms, small-space partial-JK adapters,
shared-bra request groups and supplied-factor transforms are also available.
The current performance acceptance covers spherical incore/outcore versus
PySCF and explicit alpha/beta spinor incore/outcore versus socutils; it excludes
DF/CD/PBC expansion. Automatic strategy/group planning, external output
interoperability and the full original molecular/periodic capability matrix
remain unfinished. See `plan/ao2mo/` for that broader scope and `tmp/ao2mo/`
for the working capability ledger and measured case-specific results.

The internal convention is chemists' ordering:

`g[p,q,r,s] = sum conj(C1[mu,p]) C2[nu,q] conj(C3[k,r]) C4[l,s] g[mu,nu,k,l]`.

Each coefficient slot retains its scalar type, AO frame, family identity,
revision, spin channel and ordered column list. Real/complex dtype does not
select a spin representation. Rectangular and nonorthogonal coefficients are
valid; no overlap inverse or normalization is applied. A complex MO result
does not inherit independent real AO pair swaps.

## Coefficient preparation

Include `ao2mo/plan.hpp` for the local descriptors. `AO2MOSelection<T>` borrows
a const NDArray and a column span; both must remain alive. Empty columns mean
an empty output dimension, and repeated columns are preserved. `PackInto`
copies logical selected values (including conjugated/strided views) into a
caller-owned nonoverlapping matrix. It performs no allocation. Shape, index,
alias and finite-value failures are detected before writing. Packing does not
apply the additional slot-0/slot-2 conjugations in the transform formula.

`GeneralAO2MO(c1,c2,c3,c4)` forms a four-slot request. `Validate(source_frames)`
checks all four scientific AO identities, rather than just dimensions.
`PackingBytes()` reports the coefficient payload only: output, metadata,
worker scratch, I/O, external library memory and allocator backing are separate.
It is not the complete transformation memory requirement.

Include `ao2mo.hpp` and the chosen SCF method for `AO2MOReference<T>`.
Construction copies the shared SCF result handle, so its payload outlives the
original result and method. `Select(columns, channel)` restricts indices to
`Report().rank`, excluding unused capacity. Returned selections borrow from
the reference and from the caller's column span; neither may be destroyed
while selections are used. Creating a selection from a temporary reference
is prohibited. RKB column selection is explicit; this adapter does not select
a no-pair subspace or apply small-component scales. Use the existing
`ElectronicOrbitals`/`ElectronicOrbitalsInto` contracts when preparing it.

`AO2MODataVersion` separates scientific family/source identity from numerical
revision. Revision zero is invalid. Callers must advance the revision after
in-place changes; pointer equality and SCF physical identity are insufficient.
No persistent coefficient or half cache is implemented in this increment.

## Collective preparation

Include `ao2mo/distributed.hpp` explicitly. `MatchAO2MORequest` uses the caller's
ExecutionContext and matches source and coefficient versions, all AO frame
fields, scalar types, channels and the complete ordered selections. It uses
bounded stack metadata and coordinates local validation failures before any
matching calls. Source identity must cover operator parameters/components,
geometry/basis, approximation and encoding. Matching declarations does not
certify that each rank supplied identical numerical payloads.

There is no communication in `PackInto`, no implicit
gather, and no new MPI runtime. Enter the collective on all ranks after SCF
`Run(context)` returns, never inside its root-only JK callback.

## Small-space direct transform

`AO2MODirectBuffers<T>` in `ao2mo/kernels.hpp` copies four selected coefficient
matrices into explicitly allocated preparation storage, preserving logical
values and promoting to T. Its `Query` returns a TensorMemoryPlan for coefficient
packs, one general transfer density, one partial J, projection temporary,
projected bra pairs and owner receive staging. `Bytes()` includes the buffer
object and these numerical buffers; JK/provider/output resources are separate.
Prepared packs are immutable snapshots: new orbitals require new preparation.

`ExecuteAO2MODirectInto(context, plan, work, buffers, output)` uses the matching
JKPlan/JKWorkspace binding with one RHS and the direct algorithm. Call
`MatchAO2MORequest` collectively before constructing the buffers. Keep the
plan, workspace, molecular data and resource origins alive until execution
finishes. This expert entry does not construct or initialize a runtime.

For each ket pair it builds `D[i,j]=C4[i,s]*conj(C3[j,r])`, computes rank-local
partial J using cyclic JKTaskRange, projects `C1† J C2`, then reduces only the
MO row segments to their unique owners. The output is a complete GlobalArray
pair matrix with row tiles and one column tile. Block/cyclic owners, tails and
empty owners are supported; replicated output and split column tiles are
rejected before writes. Every ket J is reused for all bra rows. The projection
uses an explicit serial BLAS policy; JK may use its prepared OpenMP context.

Execution does not allocate AutoQC buffers. Preflight checks aggregate prepared
JK bytes (including its external estimate), projection storage and local GA
payload/metadata against context/plan limits. Caller-owned SCF data and other
live objects remain charged to their resource origins. Third-party internal
allocations are not controlled by this numerical scratch query.

Successful execution overwrites every output element. A backend/worker failure
may leave partial results, which must be considered invalid. The returned
JKReport contains local accumulated provider counts and execution wall time;
it is not a network-byte or global critical-path report. This one-RHS bridge
revisits AO tasks for each ket pair and is **not** the full-space O(N⁵) path.
Include `ao2mo/relativistic.hpp` for the RkbJKPlan/RkbJKWorkspace overload.
It uses `TaskCount(level)` and passes the same level to Compute. The default
is kSSSS (all terms retained by the prepared Hamiltonian). Level, light speed,
interaction, SSSS policy and scalar/full Coulomb policy are matched across ranks.
RKB physical coefficients and small-component scales are applied only by the
existing workspace; AO2MO does not rescale them. Explicit MO selections retain
responsibility for no-pair restriction. Direct batching remains unimplemented.

## Local dense four-quarter transform

Include `ao2mo/kernels.hpp` and prepare
`AO2MODenseWorkspace<T>(frames, request, allocator, byte_limit, panel_rows)`.
`T` must retain the source and every coefficient dtype (use
`decltype(request)::Scalar<Source>`). `Query` reports the numerical layout;
`Bytes()` adds the owning workspace object. Input/output payloads and caller
objects are separate live memory. A budget failure happens before allocation.

`workspace.ExecuteInto(source, output, execution)` borrows rank-four local
NDArray views. Source axes must denote the frames declared at preparation;
raw views cannot validate scientific identity themselves. Four independent
ordered selections are copied once, with conjugation on slots 0 and 2.
The original overload uses a coefficient snapshot. The overload
`workspace.ExecuteInto(source, current_request, output, execution)` validates the
prepared AO identities and MO dimensions, then repacks all four current C views.
It performs no allocation or numeric cache lookup and explicitly replaces the
workspace packs; subsequent snapshot calls use those latest packs. Callers advance
numerical revisions and retain their borrowed data. All predictable layout,
alias and selected finite-value checks precede output writes. Source numerical values
are read anew each call. Real sources may produce complex results; complex
sources cannot be narrowed to real. Strided/conjugated sources and coefficient
views and strided outputs are supported. Conjugated writable outputs and
input/output/workspace aliases are rejected. Empty AO contraction domains
produce zero output; empty MO selections produce an empty result.

Four single-axis contractions rotate the leading contracted axis to the end,
restoring `(p,q,r,s)` after the fourth step. Full equal-sized spaces cost O(N⁵),
without a Kronecker coefficient matrix or pair-density fallback. Two resident
intermediate buffers alternate; steps one and three reuse the larger of their
required capacities. Contiguous source/resident intermediates use transposed
matrix views and a large GEMM per quarter when BLAS integer limits allow;
real-source/complex-coefficient multiplication uses the existing mixed GEMM.
Other layouts pack at most `panel_rows` rows; the final strided write uses a
separate bounded panel. Work buffers use the existing overwrite allocation:
every consumed element is assigned first; complex construction retains the
allocator's existing initialization rules. Preparation checks capacity,
overflow and BLAS integer ranges. Execute uses the supplied numerical policy,
requests no additional AutoQC memory, and overwrites output. Concurrent calls
require separate workspaces. Backend failures may invalidate partial output.

This first incore implementation fixes contraction order to 0,1,2,3 and promotes
packed values to T. It does not yet select cheaper orders or preserve real
intermediates before a complex slot. Resident intermediates can be O(N⁴):
this is **not** the bounded outcore implementation. It introduces no MPI/I/O.

## Real s4 incore batches

`AO2MORealPackedWorkspace(source, request, allocator, byte_limit, rows, policy)`
in `ao2mo/kernels.hpp` prepares real `double` coefficients and an
`AO2MOArraySource<double, AO2MOPacking::kS4>`. Bra and ket AO spaces may differ;
each pair must identify the same space internally. Pair exchange is not
required. The payload contains unweighted canonical values with the pair order
stated above. Source and output must be contiguous; coefficient selections may
be strided or repeated and are frozen at preparation.

`ExecuteInto(source, output)` restores bounded `nAO*nAO*rows` panels and uses
the existing einsum planner for two single-index contractions in each half.
The resident half stores canonical remaining-AO pairs and dense MO bra pairs.
Tail padding, coefficient packs, both plans' metadata and their shared maximum
scratch are charged to the supplied allocator and byte limit; `Bytes()` includes
the workspace object. Source/output and third-party BLAS memory are separate.
This is an incore strategy. It does not restore the full AO s1 tensor or infer
symmetry between different MO coefficient sets.

Independent row blocks can run on an outer OpenMP team when the backend
allows concurrent calls. Each worker has its own unpack panel and einsum
scratch. A barrier separates the two passes over the common half transform.
Only the last output block uses the tail buffer. Preparation reserves the
first panel before admitting extra workers, so tight budgets can keep the
single-panel plan. The block order within each contraction stays fixed.

Each execution rereads source values; no numerical cache is keyed by an address.
Plan policy is frozen at preparation. Calls allocate no AutoQC memory, overwrite
the entire output, and reject layout/frame/alias errors before writes. Empty AO
domains produce zeros. Each concurrent call needs a separate workspace. The
allocator must outlive it, and input/output views retain caller-owned lifetimes.

## Bounded half relay

`AO2MOStreamLayout<T>::Query` in `ao2mo/distributed.hpp` combines the two
prepared pair workspaces, one producer/transfer backing, GA payload and
metadata, and optional owner-resident half. `backing_bytes` counts actual
allocator-backed capacities including TensorMemoryPlan padding;
`object_bytes` separately counts the retained layout/workspace/owner objects.
`ControlledBytes()` adds these once. Half logical bytes are reported locally
and globally even when the half resides on disk.

`Select` is collective and reduces the contraction tile and producer width
until every rank fits both its supplied limit and ExecutionContext limit.
All ranks use the same dimensions; row ownership and the explicit
resident/outcore choice are preserved. It rejects an insufficient minimum
configuration before allocation. This is a deterministic budget heuristic,
not a measured time-cost optimizer. Scientific source/selection matching still
belongs to `MatchAO2MORequest`.

The caller must supply `other_controlled_bytes` for all other live source,
output, IOPlan, scratch-session and metadata allocations, and `external_bytes`
for library/cache headroom. `admitted_bytes` includes both; do not add the
reported half bytes again for a resident half. The query itself allocates and
reserves nothing and creates no new pool. Context topology already bounds
per-rank node memory. Global half bytes are payload only; file metadata and
disk-space admission remain separate. Tests compare queried backing exactly
with live BudgetAllocator bytes for real/complex and resident/outcore modes,
including empty owners, exact-fit budgets and one-byte-short rejection.

`AO2MOStreamWorkspace<T>` is the prepared streaming executor using that
selection. Construction collectively matches source/frame/ordered coefficient
identities, copies selected C values, selects the core layout and allocates
both pair workspaces, relay, panels and optionally the owner-local half.
The final constructor argument `resident_half=false` omits that half allocation.
Wrapper object
overhead is included in admission without counting core objects twice. It must
be destroyed before its borrowed ExecutionContext closes; it is not copyable.

`Execute(source_version, generation, read, write, policy)` reads AO rectangles
with `(ordered_ket_pair, mu_begin, nu_begin, panel)` and writes owned final MO
tiles with `(global_bra_pair, r_begin, s_begin, tile)`. It needs no new controlled
allocation during execution. C changes after preparation do not alter its
snapshots; prepare another workspace for new orbitals. The source callback's
resources must remain alive during the call and agree with the declared source
version. Source mismatch and invalid policy/generation reject before writes;
the requested thread count must fit ExecutionContext's node-local thread limit.
Callbacks cannot retain views or alias workspace; the output callback is local
and cannot enter collectives. On backend/callback failure any partial output is
invalid, but a coordinated source failure permits a later retry.

The returned `AO2MOHalfRelayReport` describes the relay phase, not total
four-quarter wall time. Resident execution emits zeros for empty AO contraction
domains and performs no callbacks for an empty MO result. `Execute` requires
resident-half preparation; outcore uses `ExecuteAO2MOOutcore` below. Storage
mode is explicit, with no silent spill or change of scientific approximation.
The Mole-resource convenience entry and automatically queried source/output/I/O
budgets remain pending; callers must still declare other live bytes explicitly.

`RelayAO2MOHalfInto` in `ao2mo/distributed.hpp` accepts an already prepared
cyclic Complete GA of shape `[L, nranks * B_A]`, with row tiles and a single
column tile, a caller-owned contiguous `[L, B_A]` producer panel and transfer
scratch. Use existing `GlobalArray::Query` and explicit allocator/workspace
facilities for preparation. No new pool or tensor type is introduced.

The producer callback `(ao_begin, panel)` fills only valid columns. After a
synchronized Put phase, each owner receives callbacks
`(global_row, compact_local_row, ao_begin, block)` for its valid pieces. Local
row offsets compact cyclic row ownership in increasing tile order. Consumers
may write RankLocal dataset blocks; collective file creation/flush/close must
remain outside the callbacks. Callbacks are synchronous, must not retain
borrowed views, and must not enter shared collectives. Producer local work is
coordinated with `CollectivePhase`; consumer work is coordinated with Validate.

A single RMA window is opened and explicitly closed for the call. Rounds use
a common stripe width, including empty producers/owners and short final panels.
The MPI relay groups unit-stride row panels within each owner tile. A transfer
uses at most two temporary MPI vector descriptors and the context's per-transfer
payload limit. The report counts actual fragments and flushes. Padding is never
consumed. Local Put failures are coordinated after Sync;
coordinated production/consumption failures explicitly close the window before
rethrowing. Backend transport failures retain the runtime's fail-fast contract.
A failed generation may have partial consumer output and must be discarded.
Only successful return sets `report.complete`; this is not a durable HDF5
commit or a scientific identity check. Match source/coefficient identity first.
Zero rows or AO columns return without opening a window or invoking callbacks.

Preflight rejects layout, alias, generation and relay-budget mismatches before
callbacks. The byte limit covers producer/transfer storage and local GA
payload/metadata; caller-owned source, persistent half and I/O buffers must be
admitted separately through their existing resource budgets. No AutoQC
allocation occurs inside the relay itself. Callbacks retain their own resource
contracts. MPI windows, vector descriptors and any internal packing are
third-party memory.

The AO2MO integration test connects this consumer to a RankLocal HDF5 half,
closes the dataset/file after the relay window, then reopens read-only and
checks generation, shape and every value using bounded reads. It covers real
and complex data, uneven row tiles, tail panels and zero-row owners with a
64-byte IOPlan. This test validates routing/storage with synthetic panels;
the integral-fed expert composition is described below. Automatic scientific
planning remains unfinished.
The reopened half also feeds the bounded second-half executor below, with
owner-local results checked against an independent direct sum.

Reports contain per-rank logical/self/remote bytes, Put calls, transfer-fragment
counts, MPI Put/flush counts and phase wall times. The current GA backend splits
at row boundaries and transfer capacity; these counts describe that existing
implementation, not physical network bytes. It still scans owner tiles and
flushes every fragment, including self-MPI. No communication-speed claim is made.

## Real AO to complex spinor incore

`AO2MOSpinorWorkspace` in `ao2mo/relativistic.hpp` takes the scalar spherical
AO frame, two `GeneralAO2MO` requests for the alpha/beta coefficient blocks,
an explicit allocator and byte limit. Both requests have identical MO extents;
each slot may have its own columns, version and complex coefficients.
Split GHF rows or convert j-spinor coefficients before constructing the
requests. Dtype alone does not identify a spin representation.

The optional final constructor/Query argument `AO2MOPacking::kS4` selects a
trusted real AO pair matrix `[n(n+1)/2, n(n+1)/2]`, as produced by
`GtoPlan(..., GtoSymmetry::kS4, ...)`. Supply this rank-2 source to ExecuteInto.
Pair order is `i*(i+1)/2+j`, `i>=j`; raw values carry no weights. Both AO pairs
must be symmetric, while exchange of the two pairs need not be a symmetry.
This declaration is a caller promise, not a repeated numerical validation.
The default `kS1` accepts a dense rank-4 real AO source without pair assumptions.

`ExecuteInto(real_ao, complex_mo, policy)` performs two single-index bra
contractions per spin into one shared half, then two ket contractions per spin
into the same output. It implements the sum over both independent spin indices,
with conjugation on slots 0 and 2. It reuses `MatmulInto`, including its mixed
real/complex multiplication, rather than constructing a coefficient Kronecker
product. Full-space cost remains O(N⁵); no real-MO s4/s8 relation is inferred.

For s4, a real AO panel serves concatenated alpha/beta coefficients in one
mixed GEMM. A local quarter is packed along `(spin,AO)` before the second
contraction. The remaining-AO half retains ordinary symmetric pair packing,
including complex values without conjugating mirrors. Only a local quarter
and one complex AO panel are restored; no full AO s1 tensor or resident
`nAO³*nMO` quarter is needed. The packed half is resident and budgeted, so this
is an incore strategy, not an outcore implementation. The dense strategy
retains its full resident quarter/half layout.

This path requires contiguous AO/output arrays. Selected coefficients may be
strided or conjugated and are copied at preparation; subsequent mutations do
not alter the workspace. Query/Bytes include coefficient packs, the reusable
quarter, shared half, alignment and object; the caller admits resident AO,
output and third-party BLAS allocations separately. Execution does not allocate
AutoQC buffers. Zero AO dimension overwrites with zeros, empty output is a
no-op, and preflight errors leave output unchanged. Backend failure invalidates
output. Concurrent calls require separate workspaces and outputs. This is a
local scalar-spin-independent path, not a native-spinor/RKB/Gaunt replacement.

## Bounded pair contractions

`AO2MOPairWorkspace<T>` prepares snapshots of two selections. For the second
half these are the third and fourth
coefficient selections and computes `G[row,r,s] = sum_kl conj(C3[k,r]) *
H[row,k,l] * C4[l,s]`. `Execute(rows, read, write, policy)` obtains rectangular
`H` panels through `read(row,k_begin,l_begin,panel)` and delivers output tiles
through `write(row,r_begin,s_begin,block)`. Callbacks are synchronous, cannot
retain panels or alias the workspace, and must perform their own source/sink
identity, lifetime and resource admission checks. The kernel has no MPI or
storage dependency; packed-half decoding belongs in the reader.

For tile width B the controlled payload is the two selected C packs, two B²
panels and `min(B,nr)*nAO4` third-quarter values, plus the reported object and
alignment overhead. There is no resident nAO² half row. Two GEMMs perform the
two remaining single-index contractions, preserving O(N⁵) full-space work.
Each r tile rereads the half; Execute returns the number of logical source
elements read (`rows*nAO3*nAO4*ceil(nr/B)` for nonempty output). This is an
explicit I/O tradeoff, not an unmeasured speed claim. Zero AO contraction
dimensions emit zeros, empty output makes no callbacks, and repeated calls
reuse the prepared storage. Callback/backend failures may leave partial output.
Separate workspace objects are required for concurrent execution.

The same workspace implements the first half using C1/C2: the reader's row is
the ordered remaining AO pair `(kappa,lambda)`, and the output callback places
`G[ket,p,q]` into the producer's `H[pq,ket]` panel. No separate first-half
contraction implementation or coefficient-product matrix is needed.

## Integral-panel source

`GtoEngine::ComputeTasksInto` accepts bounded ordered shell quartets against
an existing compact whole-molecule binding. It supports noncanonical Coulomb
pairs and native spinor/component kernels without constructing O(nshell⁴)
metadata. This is the source primitive for complete AO panels. Libcint is validated here;
mdgint dispatch is available but has not been built/tested in this configuration.

`ao2mo/gto.hpp` adds `AO2MOGtoPanelElements` and `ReadAO2MOGtoPanelInto` for an
already prepared whole-molecule s1 GtoPlan/Engine binding. A fixed ordered ket
AO pair and a rectangle of bra AOs are assembled from intersecting shell
quartets using caller-owned scratch, sized for one largest shell quartet and
all requested components. Scalar real and native spinor complex sources are
distinct; a selected operator component is explicit. Values can be promoted
to complex coefficient arithmetic without declaring scalar AOs to be spinors.
The molecule, plan and engine must remain alive and match. Backend failures
invalidate partial output. Bounds, capacity and output/scratch alias checks
precede writes.

The reader returns submitted shell-quartet counts, not actual screened kernel
execution counts; backend cache-size probes are also separate. Boundary panels
and separate ket AO values can recompute a shell quartet. This is a bounded
correctness path, not yet a performance-tuned shell batching strategy.
The integration test composes this source, two pair workspaces and the MPI
relay with either owner-local resident halves or RankLocal HDF5 halves,
comparing four independent complex C sets against direct full-domain sums on
water/STO-3G. A unified scientific outcore plan and automatic admission remain
unfinished.

## Disposable outcore half lifetime

`ExecuteAO2MOOutcore(work, source, generation, session, file_id, io, read, write)`
executes an outcore-prepared workspace with the same AO source and final MO
callbacks as resident Execute. It verifies the scratch session uses the same
ExecutionContext and RankLocal scope, validates the registered slot, and checks
source/generation/policy before creating the file. `ScratchSession::Context()`
is a local query used for this binding check. Empty MO output or zero remaining
AO contraction skips the file stage entirely. Prepare and admit the session,
IOPlan, file metadata and external cache separately, as described below.

Both storage modes call the same `ExecuteWithHalf` contractions. Its expert
storage adapter invokes collective `produce(store)` once and then local
`consume(load)` once with coordinated validation. The built-in adapters enforce
this ordering; callbacks and views cannot escape the call. The HDF5 adapter
reads bounded strips from the flattened ordered AO pair axis, without restoring
an entire half row. The integration test checks omitted half backing exactly,
zero new numerical workspace allocations, failed-write cleanup and retry, and
the same independent water/STO-3G reference in both modes.

`WithAO2MOHalfFile<T>` in `ao2mo/storage.hpp` uses a caller-prepared RankLocal
`ScratchSession`, registered file slot and IOPlan. All ranks enter together.
The producer callback receives the writable half dataset and IOPlan and may
run the collective relay; its local errors must be coordinated before each
collective. After production, datasets close, files flush and close, then
read-only files reopen. Generation, scalar type, common AO-column count and
local dataset shape are checked. Only then does the owner-local consumer run.
Consumer callbacks cannot enter collectives. No callback may retain a dataset
or buffer view. Zero-row owners create and close their own empty dataset.

This adapter allocates file/control metadata through the session's explicit
allocator and uses existing HDF5 caches; it allocates no half-sized numerical
buffer. The caller must admit all live source/kernel/relay/IOPlan resources,
external cache headroom and aggregate shard disk requirements before entering.
The test conservatively checks all shards against one device's available
space; ScratchPolicy advisory bytes do not reserve disk capacity.

On a coordinated producer, read or close failure, open datasets/files are
explicitly closed and the exception propagates. Failed production never reaches
the consumer; failed consumption may have written partial results, which must
be discarded. Session retention and Finish remain explicit caller actions.
Remove then reuse the same registered slot for a new generation. The test
injects rank-0 write/read failures, checks no open file leases remain, and
retries successfully in one registered slot.

This is an execution-local disposable half, not a restart checkpoint or a
cross-call scientific cache. Source/C/selection identities must be matched
before preparation and kept immutable through both callbacks; a persistent
scientific half handle and automatic high-level planning are still pending.

## Validation status

The maintained module test is `unit_test/ao2mo/ao2mo_test.cpp`, target
`ao2mo_test`, registered in both root build directories. MPI builds include
explicit local execution and 1/2/3/4-rank lanes. These tests cover preparation,
ownership and collective mismatch recovery. A libcint H₂ test also checks the
mixed real/complex direct transform for both spherical real AO and native
spinor complex AO sources against independent four-index summation,
repeated execution without new controlled allocations and invalid-output
preflight. A He/STO-3G RKB test assembles the full physical four-index ERI from
independent libcint component calls and checks Coulomb/Gaunt/Breit, LLLL/SSLL/SSSS
stages, light speeds 10 and 137.03599967994, and zero small-component coefficients.
It also checks rejected levels and rank-mismatched stages before output writes.
This is not MPI scaling evidence. The Python oracle is under
`tmp/ao2mo/`.

Integral-fed/distributed spherical Coulomb four-quarter execution, bounded
half storage and packed/spin-stacked transforms are implemented. Frozen
real-spherical and explicit alpha/beta incore/outcore comparisons show leads
over PySCF and socutils, respectively, with actual outcore writes included.
Paired local/MPI tests and fixed-total-core measurements are recorded in
`tmp/ao2mo/spinor-benchmark/acceptance-final-report.md`; conclusions apply to
those cases. General native-spinor/RKB four-quarter execution, external exchange
adapters, periodic providers and full original capability parity remain
unfinished. Cross-node and other-BLAS performance are unverified.

### Mole-managed preparation

`WithAO2MOStreamWorkspace<T>(molecule, context, source, frames, request,
resident_half, additional_controlled_bytes, external_bytes, callback)` in
`ao2mo.hpp` prepares a streaming workspace with the Mole allocator and invokes
a synchronous callback. It retains the molecular resource owner until the
workspace and callback finish. The built Mole is required; borrowed low-level
Mole users retain the explicit allocator/workspace interface.

Existing allocations through this Mole (including source, coefficients,
outputs and IOPlan) are already charged and must not be passed again as
`additional_controlled_bytes`. That argument declares live storage outside the
owner budget; `external_bytes` declares library capacity. Both declarations
are reserved against the molecular and process resources for the callback's
lifetime. Preparation uses the smaller molecular/context ceiling after live
resource usage, including the process resource ceiling, and counts workspace
metadata as before. This is conservative admission, not RSS measurement.
Resources concurrently allocated elsewhere can still cause allocation failure.

The callback may execute repeatedly and may use `ExecuteAO2MOOutcore` with a
previously prepared session/IOPlan. It must not retain workspace views and must
coordinate local errors before its own collective operations. Exceptions
release the workspace and declared reservations. Caller-owned output survives;
this callback does not allocate or own a returned integral tensor. Resident vs
outcore remains explicit; automatic strategy and full output planning remain
unfinished.

### Borrowed packed AO arrays

`AO2MOArraySource<A, AO2MOPacking::kS1/kS2ij/kS2kl/kS4/kS8>` in
`ao2mo/kernels.hpp` supplies bounded source panels to the four-step executor.
Construct it with `Trusted(payload, four_ao_frames, source_version)`; payload
is a one-dimensional physical sequence (an existing contiguous s4 matrix can
be exposed as a flat NDArray). Its signed stride and conjugated dense reads
follow ordinary NDArray semantics. It owns no numerical data or metadata.
`ReadPanelInto(ordered_ket_pair, mu_begin, nu_begin, output)` has the same
source callback coordinates used by AO2MOStreamWorkspace.

Physical orders are s1 `[mu,nu,kappa,lambda]`, s2ij
`[pair(mu,nu),kappa,lambda]`, s2kl `[mu,nu,pair(kappa,lambda)]`, s4
`[pair(mu,nu),pair(kappa,lambda)]`, and s8 the lower triangle of that pair
matrix. Pairs include diagonals, use the existing lower-triangle ordering,
and contain raw representatives without weights. Both pair axes are ordered
in the half workspace: reading a packed input does not imply compressing the
half or MO result. In particular no conjugation accompanies real-AO pair
expansion even when the requested panel and coefficients are complex.

Trusted construction asserts numerical symmetry; it validates payload size,
capacity arithmetic, source revision and exact AO-frame equality for each
packed pair. s8 additionally requires all four frames equal. Packed inputs
currently require real scalar native Cartesian/spherical AO data. Complex
source arrays use s1; spinor/RKB data cannot claim real pair packing. s4 itself
does not assert pair exchange. Caller retains the source and updates its
version on mutation. Panel reads reject bounds and source/output overlap
before writes. No full s1 restore, upstream allocation, or extra pair weights
are introduced. Packing dispatch is a template choice, not a per-element
runtime switch. This is input support, not yet packed MO output or a reduced
remaining-AO-pair half algorithm; performance is not yet established.

Packed-source regression distinguishes the layouts numerically: s1 has no
exchange symmetry, s2ij/s2kl have only the named pair symmetry, s4 has both
pair symmetries but not pair exchange, and s8 has all real Coulomb exchanges.
All five are transformed from negative-stride physical payloads against direct
four-index complex references. Separate tests cover conjugated complex dense
source reads, negative-stride output, overlap/conjugated-output rejection,
0/1/2/4 AO s8 boundaries and capacity overflow. Zero-AO sources are valid empty
descriptors; no ket panel can be read from an empty contraction domain.

### Integral-fed bounded first half

The staged halves and real-AO spin decomposition follow the independently
implemented algorithmic ideas audited for PySCF/socutils. Generation and
consumption layouts remain separate, as in DIRAC/OpenMolcas; existing GA and
storage facilities own redistribution and disk access. See the
[source audit](../plan/ao2mo/AutoQC_AO2MO_source_audit.md) for specific source
locations and scope. This does not introduce DF/CD or copy reference kernels.

`AO2MOGtoHalfWorkspace<T, spins>` in `ao2mo/gto.hpp` prepares the first two
single-index contractions directly from a whole-molecule s1 GTO plan. This
specialized path accepts real spherical libcint or mdgint Coulomb integrals and explicit
one-component scalar or two-component alpha/beta selections (`spins=1/2`).
The general panel adapter remains available for other sources/operators.
`T` is double or complex double; complex dtype alone never selects spin.

Construct with an **lvalue** plan, immutable MoleView, arrays of left/right
`AO2MOSelection<T>`, allocator, byte limit, ket-function capacity, MO tile,
and execution policy. Each spin component has the same selected width, but
ordered columns, coefficients and versions may differ. Preparation validates
finite selected coefficients and stores owned packs. Subsequent caller changes
do not alter the snapshot; reprepare for new orbitals. The plan and molecule
must remain alive. Each concurrent call needs its own workspace/binding.

`Query(...).Bytes()` includes the workspace object, engine binding storage,
coefficient packs, both quarters, bounded result tile, one real shell quartet,
packing scratch, and canonical-pair maps, including alignment padding. No full
AO ERI or full nAO²-by-largest-shell-pair source buffer is retained. Borrowed
plan/C/output storage and third-party optimizer/BLAS allocations are admitted
separately. Preparation budgets the GTO backend's reported external payload
in addition to controlled workspace. The unbounded-external flag describes
the allocator limits of the selected backend.
The ket-function capacity is a ceiling: preparation caps numerical scratch at
the largest canonical ket shell pair. This leaves relay/IO window sizes and
the numerical batches unchanged when the requested capacity exceeds that bound.
For one component the second contraction reads the quarter through a plain
transpose view, including complex coefficients; it allocates no reordering
buffer. Two spin components retain their stacked pack. No adjoint is introduced.

`Execute(write)` emits `(ket_shell, pair_indices, p_begin, q_begin, block)`
with readonly `[batch,p,q]` values. `Execute(first,count,write)` restricts the
remaining canonical AO-pair interval with the same numerical kernel.
`ReadInto(first, output)` fills a complete `[p*q,count]` window and plugs
straight into the existing `RelayAO2MOHalfInto` producer. It validates range,
shape and workspace/Mole aliases before writing. Pairs use unweighted lower
triangles, including diagonals. A complex half has ordinary real-AO pair
symmetry: expansion does **not** conjugate its mirrored value.

For identical real bra selections, prepare with `symmetric_bra=true` to use
`p*(p+1)/2+q` row order for `p>=q`. The bound coefficient view, ordered
columns, channel and version must match. In this mode `ReadInto` and the
outcore sink use packed bra row indices. The logical request and the source
`Execute` callback retain their original shapes.

Execution allocates no AutoQC memory. Its return value counts submitted
shell quartets, including recomputation across ket/MO tiles; this is not a
backend screening count. Callbacks are synchronous and cannot retain/alias
panels. Callback/backend failure invalidates partially written output; a fresh
execution overwrites it. There is no implicit file I/O, MPI, cache, projection
or change to screening in this kernel. The frozen BLAS capabilities are
rechecked; existing Matmul execution policy controls node-local threads.

### One half, multiple right-hand blocks

`AO2MOStreamWorkspace<T, N>` accepts a `std::array` of N requests sharing their
first two coefficient selections. Preparation validates every request and
collectively matches the group size and scientific versions before allocating.
The shared selections must agree in AO frame, coefficient version/channel,
ordered columns, matrix shape, stride, origin and conjugation. Equal declared
versions are the caller's promise of equal immutable numerical data; pointer
equality alone is not used as a cache key. Both source and coefficient versions
must cover their scientific meaning as described above.

The first two contractions and relay run once per execution, including when
the first request has an empty right-hand output but later requests are nonempty.
Each request has a prepared right-hand coefficient snapshot and pair workspace;
consumers run sequentially against the same resident half or reopened HDF5
half. For N>1, the output callback is
`write(request_index, global_bra_row, r_begin, s_begin, block)`;
`Shape(request_index)` gives the corresponding logical result shape. N=1
preserves the original callback/API. `ExecuteAO2MOOutcore` supports both.

Extra consumer backing and all in-object metadata are included in admission;
`Layout().backing_bytes` includes every consumer's numerical capacity. Extra
consumers currently retain the requested contraction tile while the common
producer/base consumer can shrink during budget selection. Insufficient group
capacity is rejected before any output. No numeric allocation occurs in Execute.
All outputs become invalid if a later consumer fails; there is no rollback.

The source must be unscreened, screened independently of the ket selections,
or screened with a conservative bound covering every consumer in this group.
This executor never reuses a half across Execute calls: changed source versions
reject, and changed coefficients require preparing a new workspace. No persistent
half handle, unrestricted cache, automatic partition of unrelated requests or
new task runtime is introduced. General request grouping and calibrated cost
selection remain pending.

The group regression uses an empty first request and two distinct complex
right-hand blocks, compares each against independent sums, verifies exactly
the same AO read-call count as one nonempty request, and checks live-byte
accounting, no Execute allocations, mismatched-bra rejection and low-budget
rejection. Both resident and HDF5 storage paths are exercised.

### Bounded ket batches

The first pair workspace now uses the prepared producer's AO-panel width as
its row batch. Its input tile and intermediate carry a final batch axis;
one GEMM contracts the first AO index for all ket rows in the panel. The
second contraction uses ordinary transpose of the fourth-slot coefficient
pack, preserving the existing first/third-slot conjugation convention. No
Kronecker matrix or whole AO tensor is formed.

`AO2MOPairWorkspace::Query` and its constructor take an optional `row_batch`
after `tile`; the default1 retains the original single-row kernel. Input,
quarter and output capacities include this batch dimension, and BLAS leading
dimension products are checked before allocation. The streaming layout's
budget selection includes these bytes and may shrink the tile/panel together.
Source and sink callbacks must honor NDArray strides: panels/blocks can be
interleaved views, not necessarily contiguous. Logical source read counts and
output coverage are unchanged. The second-half consumers retain batch1.

Regression covers real/complex values, batch3 with a short final batch,
nondivisible AO/MO tiles, zero contracted dimensions, exact output coverage,
repeated execution and no new numerical allocations. Existing packed/GTO,
resident/outcore, shared-request and multi-rank tests exercise the integrated
first-half path. Performance evidence is maintained separately under tmp/.

### Prepared packed GTO outcore

The exact-transform strategy follows the source audit in
`plan/ao2mo/AutoQC_AO2MO_source_audit.md`:

| Source | Selected mechanism |
| --- | --- |
| PySCF / OpenMolcas | Four single-index contractions, real AO-pair compression and a bounded two-pass half. |
| socutils | Alpha/beta components share real AO panels and remaining-pair reads; prepared coefficient snapshots feed the existing BLAS kernels. |
| DIRAC | Separate producer layout from cyclic MO-row ownership, with owner-local second halves. |
| eT / historical Molpro | Coalesce shell groups within a fixed panel capacity and write contiguous selected-output batches. |
| ChronusQ | Retain the direct small-target path alongside the full-space four-quarter path. |
| BAGEL | Keep component algebra and redistribution explicit; its DF algorithms are outside this exact-transform performance gate. |

These are independently implemented algorithmic choices. A larger cache,
batch or GEMM is selected only when comparable measurements justify it;
preparation does not assume fewer calls imply lower total runtime.

`AO2MOGtoOutcoreWorkspace<T, spins>` in `ao2mo/storage.hpp` composes the
prepared first half, existing GA relay, closed/read-only-reopened native HDF5
half, and two-index consumer. `spins=1/2` explicitly denotes scalar or
alpha/beta components. Supply one `GeneralAO2MO` request per component, an
lvalue whole-molecule spherical libcint or mdgint Coulomb s1 plan, immutable MoleView,
context, allocator and byte limit. Four ordered coefficient selections may be
independent, rectangular and nonorthogonal. Every component has the same four
MO widths. Preparation matches scientific versions on all ranks and snapshots
coefficients; later C changes require a new workspace.

`AO2MOGtoOutcoreOptions` controls numerical tile, AO-panel and owner-row
capacities, optional half-row cache, IOPlan and external HDF5 cache limits.
`io_bytes` is a ceiling: preparation caps the actual buffer at the largest
planned producer block, cached row batch, fallback strip or output tile,
including complex POD conversion. `Memory().options.io_bytes` reports that
effective capacity; it is common across ranks, including empty owners.
`Query(...).controlled_bytes` includes the object, engine/source/consumer
backing, bounded producer and transfer buffers, GA descriptor/payload,
canonical-panel boundaries, optional row cache and IOPlan packing/POD buffers.
`external_bytes` estimates the half-file cache, the GTO engine's reported
external payload, and caller-declared third-party memory. The
`unbounded_external` flag tracks additional GTO backend allocations. Borrowed
plan/C/session/final sink capacities are admitted
separately (already counted when allocated through the Mole resource).

Preparation freezes canonical AO-pair windows at shell boundaries, coalescing
adjacent complete groups within the AO-panel capacity and splitting only
oversized groups. It does not materialize quartets.
The existing relay accepts this validated immutable boundary span; its default
uniform-window API is unchanged. Window size/order is collectively matched,
all valid intervals cover the domain once, and padding is never consumed.
Insufficient capacity first disables optional row caching. If the remaining
deficit fits within the IO buffer, preparation trims that buffer while keeping
the numerical layout; otherwise it reduces numerical/producer/owner-row
capacities collectively. This is an admission heuristic, not a calibrated
claim that the selected layout is always fastest.

`allow_spill=false` omits the file transfer buffers and cache reservation.
`ExecuteResident(generation, sink, half_rows)` takes the complete packed
half for this rank from the caller and is available without HDF5.
`fixed_row_tile=true` preserves owner boundaries during preparation when a
consumer requires full logical groups, such as all virtual indices for one
occupied orbital. The sink receives all ket blocks for one owner row tile
before receiving the next tile.

`Execute(session, slot, generation, sink)` uses a registered RankLocal
scratch slot on this context when any rank spills. It returns the
half-relay report. `SourceQuartets()` counts local submitted quartets,
including recomputation.
`Memory()` exposes the frozen layout and `Stats()` the workspace's numerical
allocation counters. The same prepared object can execute repeatedly with
new/removed scratch generations; there is no persistent numerical half cache.
With one rank, the producer writes its bounded column rectangles directly to
the half file. Preparation omits GA backing and transfer scratch; relay byte,
Put and fragment counters are zero. Source and I/O timing still cover the work,
and the file is still flushed/closed then reopened read-only. Multiple ranks
retain the existing GA relay and owner-local shards.

The owner-local sink receives `(global_bra_row, r_begin, s_begin, block)` with
**contiguous** readonly `[batch,r_width,s_width]` data. It must preflight final
output, resources and aliases, retain no views, and enter no shared collectives.
`IO()` exposes the already allocated native IOPlan for a storage sink. Final
file flush/close/publication remains the sink owner's responsibility; successful
Execute alone is not a checkpoint commit. `WithAO2MOGtoOutcoreWorkspace(mol,
context, plan, requests, callback, options, ...)` supplies the Mole allocator,
process/Mole memory admission and retained resource owner for synchronous use.

The half stores raw diagonal-inclusive canonical real-AO pair values. Complex
half mirrors are ordinary symmetric, never conjugated or weighted. If complete
bounded row batches fit the declared cache cap, each is read contiguously once.
The caller may supply a separately budgeted buffer for complete leading rows
on each rank. Only the remaining rows enter the half-file. When every rank
keeps all of its rows, the two phases skip file registration and I/O and an
empty slot is valid. If any rank spills, all ranks follow the existing shard
protocol and a fully resident or empty rank creates a zero-row dataset.
Otherwise lower rows and upper columns are read as finite triangular intervals
straight into the consumer panel. There is no hidden complete half/AO/MO tensor
restore. A zero contraction domain publishes zero output without half I/O;
empty MO output bypasses the relay. Backend/sink failure invalidates partial
output; file handles/RMA close coherently, with scratch retention/cleanup still
controlled by the caller. A retry uses an explicitly removed/new scratch slot.

`AO2MOGtoOutcoreWorkspace::RelayAdjointInto` reuses the prepared half-transform
panel and shell windows for reverse-mode transport. Each MO-row owner writes
one already-accumulated cotangent block per AO interval. The rank that produced
that AO interval gathers its panel with the original MO row order. A complex
cotangent is copied unchanged, as required by the real inner product. There
is no new owned payload and no collective inside the caller's callbacks.
The caller supplies the numerical pullback and any policy for retaining or
recomputing its primal values. A callback failure invalidates partial results.
`ReadCoulombPairsInto` reuses the same GTO engine and ket shell batches to
recompute one producer's AO interval as `[ket pair, bra AO pair]`. Both axes
use unweighted lower triangles. The caller supplies the interval buffer.

`AO2MOSymmetricKetVjpInto` in `ao2mo/response.hpp` computes the local
pullback of `left.Adjoint() * half * right`. Each `half` row is the unweighted
lower triangle of an AO symmetric matrix. The function adds to both selected
coefficient adjoints and the packed half adjoint. The off-diagonal adjoint
adds the two AO orientations without conjugating the mirrored contribution.
An empty source adjoint requests coefficient cotangents alone. A real source
with complex coefficients gets a real source adjoint when requested.
The aligned workspace holds one dense AO matrix and two AO-by-MO quarters
independently of the number of MO rows.

`AO2MOPairWorkspace<T, spins>` is the reused local consumer. The original
single-component constructor and per-row `Execute` remain available. The array
constructor packs explicit component coefficients, shares each H panel across
components, and sums them in the final GEMM. `ExecuteBatches` emits contiguous
batches by reusing its dead input panel after contraction: no extra numerical
buffer or Execute allocation is added. Generic complex H can be nonsymmetric;
no source symmetry is inferred by this kernel.

### Supplied factors and selected-block reconstruction

Include `ao2mo/factors.hpp`. `AO2MOFactorSource<A, packed>::Trusted` borrows
`[Q, AO-pair]` values and two exact AO frames. Dense pairs use row-major
`mu * nao_right + nu`; packed pairs use raw symmetric representatives and
require identical native real Cartesian/spherical spaces. Complex AO factors
use dense storage. Declaring packed symmetry is a caller assertion, not a
numerical projection or validation scan.

`AO2MOFactorWorkspace<T>` snapshots two ordered coefficient selections and
reuses the bounded pair kernel to write caller-owned `[Q,p,q]` factors:
`B[Q,p,q] = sum_mu,nu conj(Cleft[mu,p]) L[Q,mu,nu] Cright[nu,q]`.
Auxiliary batching bounds its input and quarter scratch; it does not require
an AO four-index tensor. The supplied factor payload and requested output
remain caller-owned resident views. Preparation checks frame, capacity and
workspace limits; execution rejects changed decomposition versions and aliasing.

`AO2MOFactorReconstruction<T>` contracts selected left/right pair matrices
in bounded pair/auxiliary tiles. Its default result is
`alpha * sum_Q weights[Q] Bleft[Q,I] Bright[Q,J] + beta * output[I,J]`.
Empty weights mean unity; finite signed diagonal weights are allowed. There
is **no right conjugation** in the chemists' real-AO factor convention, even
for complex MO factors. Explicit `kConjugateRight` is an alternative algebra
for appropriately oriented supplied factors, not a reinterpretation of ERI.
Beta applies once per output element; beta zero does not read old output.
Zero auxiliary dimension and alpha zero produce the corresponding zero
contribution without reading factor values.

The decomposition identity/revision must include auxiliary ordering, source
approximation and metric convention. Both factor matrices must declare the
same decomposition; mutation requires a new revision. These are borrowed
views, not automatic lifetime or numerical-equality checks. `Bytes()` includes
the workspace object and owned numerical backing; callers additionally budget
source, coefficients and output. Execution uses prepared storage and performs
no explicit numerical allocation, MPI or I/O. BLAS-owned allocation remains
external. A workspace is mutable scratch and needs separate instances for
concurrent calls. Preflight failures preserve output; backend failures can
invalidate partially written output.

This implements transformation of supplied factors and selected reconstruction.
AO pivoted CD, factor generation, distributed factor ownership, persistent
HDF5 factor results and automatic high-level admission remain pending. It never selects an integral approximation because memory is scarce.
Tests compare signed complex reconstruction with independent four-index AO
sums, distinguish bilinear/adjoint products, and cover packed negative strides,
short auxiliary batches, mixed scalars, repeated execution, exact owned backing,
alias/version/weight/budget rejection, alpha/beta and an empty auxiliary domain.

For consumers that do not need resident MO factors,
`AO2MOFactorWorkspace::Execute(source, write, policy)` emits
`write(Q, p_begin, q_begin, NDArray<const T,2> block)` synchronously on the
calling thread. Every logical factor appears once, including partial final
batches; blocks can be strided and expire on callback return. The resident
`ExecuteInto` is implemented through this same path. A sink can consume or
persist blocks without allocating a complete factor output. Its resources,
source-overlap prevention and storage protocol are the caller's responsibility;
the workspace cannot inspect an arbitrary callback's aliases or allocations.
Shared collective I/O must not be placed in rank-dependent callback sequences.
Callback exceptions invalidate partially published output; a subsequent fresh
execution may reuse the workspace. This callback alone is not an HDF5 result
adapter or a distributed factor ownership plan.

Native HDF5 composition is covered by
`FactorSinkStreamsStridedBlocksToRankLocalHdf`: a rank-local dataset has shape
`[naux,np,nq]`, and a callback lifts its two-dimensional factor block to a
borrowed three-dimensional slab with leading extent one (preserving both
strides and origin), then calls `HdfDataset::WriteBlock({Q,p,q}, slab, io)`.
The test uses a 64-byte complex IOPlan (two logical complex values), closes
and flushes the write generation, reopens read-only, checks generation/shape,
and compares bounded row reads with direct AO sums. It includes an empty
rank-local auxiliary domain in multi-rank runs and no explicit allocation in
prepared write/read loops. HDF5's own memory is external. ScratchSession owns
and deletes these test shards; this is native disposable storage, not PySCF
file exchange, a persistent scientific result manifest or restart support.

### Real auxiliary metric

`AO2MOMetricWorkspace<T>` prepares the existing `WhitenInto` transform for a
caller-supplied real auxiliary Coulomb metric V. Callers explicitly choose
`WhiteningOptions`: Cholesky requires positive definiteness; canonical allows
an explicit spectral cutoff and reports retained rank; symmetric requires
full rank. No fallback, shift or projection is silently selected. Invalid or
nonfinite metrics reject; the source metric is unchanged. `Report()` retains
the rank/threshold/backend information from preparation.

With X satisfying `X^T V X = I`, `ExecuteInto` writes `B = X^T I` for supplied
raw three-center integrals I shaped `[naux,npairs]`, real or complex. Output
is `[Report().rank,npairs]`. This may be applied before or after the two MO
coefficient contractions, provided the same raw integrals, metric and selected
columns are used. In the full-rank real-metric convention,
`Bleft^T Bright = Ileft^T V^{-1} Iright`, with ordinary transpose even for
complex MO pair columns. Rank reduction replaces the inverse by the explicitly
selected spectral pseudoinverse; this approximation is separate from AO/MO
transformation roundoff. Complex or signed auxiliary metrics are not accepted
by this real Coulomb metric interface.

The workspace snapshots the metric transform; `Version()` is the caller's
immutable metric/decomposition version. Raw integral views are reread on every
execution and are not cached. A changed metric requires a new workspace and
version. `PreparationBytes()` includes the peak numerical decomposition scratch
and persistent backing; scratch is released before construction returns.
`Bytes()` counts the object and remaining backing: one naux-squared transform
plus two naux-by-pair_tile panels. Actual retained rank may be smaller than
this reserved capacity. Caller-owned input/output and external LAPACK memory
are additional. The constructor checks the preparation peak against its limit
before allocations; low budget does not change the selected approximation.

Prepared execution validates shapes, aliasing and execution policy before
writes, supports strided/conjugated inputs and strided output, and uses the
existing GEMM path without requesting new numerical storage. Empty retained
rank yields an empty factor output. Each concurrent call requires a separate
workspace. Backend failures may invalidate partial output. This supplies
metric algebra for explicit three-center inputs; it does not generate those
integrals, provide distributed factor ownership, or implement AO ERI CD.

For a source that can supply raw pair columns on demand,
`AO2MOMetricWorkspace::Execute(npairs, read, write, policy)` uses
`read(first_pair, NDArray<T,2> panel)` and
`write(first_pair, NDArray<const T,2> whitened)` callbacks. The reader fills all
naux rows for at most pair_tile columns; the writer consumes the retained-rank
rows. This does not require a complete raw or whitened factor array. Both
callbacks run synchronously on the caller thread and may not retain views;
caller-provided source/sink memory, aliases and I/O protocols remain explicit.
The resident `ExecuteInto` uses the same loop. Shape products and execution
policy are checked before callbacks; empty pair or retained-rank domains call
neither. Callback failures invalidate partially published output.

The test `StreamedMetricApplicationCommutesWithMOPairTransform` compares
whiten-AO-then-transform against generating raw complex MO pair columns and
then whitening those columns. It uses different complex/real coefficient sets,
reordered selections and short pair tails, checks exact coverage and repeated
allocation-free execution, and rejects overflow before callbacks. Its generated
source is an independent direct AO sum, not a production GTO provider or an
optimized fused integral kernel. Metric application can therefore be composed
with such providers; their generation cost and approximation still need
separate validation and timing.

Packed real factor panels validate the requested rectangle and source/output
aliasing before reading. Their inner loop uses one checked canonical pair
start per row, followed by the exact triangular-index recurrence across the
diagonal. NDArray construction has already checked the full affine storage
bounds; negative source/output strides remain supported. No mapping table,
new numerical buffer, precision change or weakened entry check is introduced.

The real shell provider in `mol/df.hpp` now supplies explicit auxiliary metric
and raw three-center blocks from separate primary/auxiliary Mole definitions.
It reuses existing libcint packing and normalization; it does not depend on
AO2MO. Blocks can feed the metric/factor interfaces above after explicit
ordering and buffering. The maintained small H2 regression assembles supplied
metric/raw factors and applies `AO2MOMetricWorkspace`, checking reconstruction
against an independent analytic metric inverse. Automatic shell-to-pair stream
assembly, distributed factor ownership and high-level DF result planning remain
pending. PySCF comparisons must use the same repository basis files: built-in
basis tables can differ in coefficient/exponent precision.

### Resident selected-MO DF pipeline

`AO2MODFResidentWorkspace<T>` in `ao2mo/gto.hpp` composes the real libcint DF
source, existing pair transform and auxiliary whitening. Preparation takes
primary/auxiliary `MoleView`, two `AO2MOSelection`s, an explicit decomposition
version, allocator, byte limit and `WhiteningOptions`. The two selections must
match the primary AO frame. Basis environments and coefficients are snapshotted;
the caller defines the fitting basis and rank policy. No approximation is chosen
from available memory.

`Shape()` is `[retained auxiliary rank, left_columns*right_columns]`.
`ExecuteInto(output)` overwrites caller-owned factors; `Execute(sink)` sends
`(first_pair, const_panel)` synchronously. Panels expire on callback return.
For complex coefficients the left selection is conjugated and factor
reconstruction is bilinear, `sum_Q B[Q,pq]*B[Q,rs]`, without an additional
conjugation of the second factor.

This explicit resident strategy stores raw **selected MO** three-center values,
not the full AO three-center tensor. Its budget includes source cache, coefficient
packs, selected-MO temporary, whitening and simultaneous preparation scratch;
`Bytes()` and `PreparationBytes()` report controlled live/peak storage including
the workspace object. Input coefficient storage, final output/sink resources and
third-party library allocations are admitted separately, except the prepared
libcint optimizer: its conservative `ExternalBytes()` capacity is already
reserved in this cap, separately from controlled `Bytes()`. The cap also respects
both Mole memory policies. Insufficient capacity fails preparation; there is no
implicit spill. Repeated execution allocates no new AutoQC storage. Failure in a
sink or backend invalidates partial output. Use independent workspaces for
concurrent calls. This interface is local; distributed ownership, automatic
resident/streamed selection and shell reuse optimization remain unfinished.

The resident DF strategy enables the bounded auxiliary-shell panel cache only
when `nAO <= tile`: the complete AO plane is then reused across auxiliary
functions. With multiple AO panels, its current row-major reader traversal
retains the uncached path to avoid repeatedly replacing the same cache.
This selection does not change the numerical approximation or output shape.

Cartesian DF integration is independently checked with O/He cc-pVTZ from the
repository (35 primary AOs including f,15 auxiliary AOs including d), unequal
2x3 MO selections and full6x6 factor reconstruction. PySCF's Cartesian AO
normalization is converted using independent overlap diagonals. Tile8 and64
exercise multi-panel and cached/symmetric single-panel paths; observed maximum
absolute errors are7.55e-15 and6.22e-15. This is a local DF correctness check,
not coverage of Cartesian derivative/spinor3c or distributed factors.

### Owner-distributed auxiliary metric application

`ApplyAO2MOMetricInto(context, metric_workspace, decomposition, raw, factors)`
in `ao2mo/distributed.hpp` applies a prepared metric to GA-owned columns.
Input/output are complete, non-replicated rank2 arrays with identical column
boundaries/distribution; each tile contains the whole auxiliary axis. Output
rows equal the retained metric rank, so explicit canonical rank truncation is
supported without changing column owners. Complex/conjugated raw inputs retain
the local whitening semantics. The decomposition version must identify the
immutable metric and its whitening convention consistently across ranks.

The entry coordinates preflight errors and matches identities before any write.
It rejects aliases, incompatible partitions, contexts, dimensions and versions,
and checks workspace plus local payload/metadata against the context budget.
Other live/external allocations remain the caller's admission responsibility.
Each rank serially consumes only its owned tiles using its prepared mutable
workspace; the existing GEMM policy may use the node thread budget. No numeric
allreduce, gather, new allocation or new MPI runtime is introduced. Empty ranks
participate in the same collective entry/completion. Backend failure invalidates
partial output. Callers finish producing raw values before entry: GA `Complete`
is an ownership descriptor, not proof that numerical data has been generated.
This is the metric stage of distributed DF; integral production and raw-factor
redistribution are not supplied by this function.

### Distributed three-center DF workspace

`AO2MODFDistributedWorkspace<T>` in `ao2mo/gto.hpp` collectively prepares
libcint scalar three-center integrals, coefficient snapshots and the auxiliary
metric. It produces auxiliary stripes, routes them with the existing GA relay,
and whitens owner-local MO-pair columns. Each rank retains the metric; raw and
whitened factors are column-distributed, without a full factor gather.

The expert constructor accepts context, primary/auxiliary `MoleView`, two
`AO2MOSelection`s, immutable decomposition version, allocator, byte limit,
`WhiteningOptions`, and optional contraction/auxiliary/owner tile sizes.
All ranks match identities, ordered selections, whitening options and tiles.
The allocator must outlive the workspace. Its single budget covers owned
metadata, source/coefficient/metric buffers, relay, raw factors and output;
libcint optimizer capacity is separately reserved and reported by
`ExternalBytes()`. `Bytes()` and `PreparationBytes()` report controlled storage.
The caller must still admit other live resources and library memory; this is
the explicit expert entry. `WithAO2MODFWorkspace<T>` supplies the Mole allocator
and retains both Mole owners for ordinary synchronous use.

`Execute(policy)` is collective and synchronous. `Result()` is a local query
returning a read-only GA view after successful execution; it neither gathers
nor communicates. The view borrows the workspace and cannot outlive it.
A failed preflight preserves an existing result; a failure after execution
starts invalidates it until a later successful execution. External allocation
and MPI transport failures retain the existing runtime contracts.
The returned relay report has total execution wall time including whitening;
its named production/transfer/consume phases describe the relay only.

The initial implementation keeps both raw and whitened owner-local factors;
it does not yet stream metric application out of core or select a distributed
layout automatically. MPI correctness is tested on one node; distributed
performance and cross-node scaling remain unverified.

`WithAO2MODFWorkspace<T>(primary, auxiliary, context, left, right, version,
options, consume)` prepares the workspace and invokes `consume(workspace)` on
all ranks. Call `workspace.Execute(policy)` and consume `workspace.Result()`
inside that scope; result views must not escape it. Optional declared live
controlled/external capacities are for resources not already charged to Mole.
Known reservations and libcint optimizer headroom are charged to both Mole
and process budgets before acquisition, and released on normal or exceptional
exit. Preparation checks actual process admission, not the difference between
the molecular and process ceilings. Callback code must coordinate local
failures before calling collectives, as with the existing stream entry.

Distributed DF preparation obtains the auxiliary metric decomposition on rank
0 and broadcasts its packed real whitening transform and report. Other ranks
construct immutable local snapshots from that transform, so eigenvector sign
and rotations in degenerate eigenspaces share one gauge across all owners.
`AO2MOMetricWorkspace::Transform()` exposes the borrowed read-only packed
transform; its prepared-transform constructor takes an explicitly versioned,
trusted whitening map and snapshots finite values without refactorization.

## Active coefficient derivatives

Include `ao2mo/response.hpp` and link `autoqc::autodiff` (the AD-enabled native
SDK does this automatically). `AO2MOJvpInto` / `AO2MOVjpInto` read the current
rank-four source and `AO2MORequest<T,T,T,T>` on every call. They support
real64/complex128, including a real AO source with complex coefficients. Four
heterogeneous coefficient dtypes in one derivative request, packed s8, distributed
and outcore derivatives, and second derivatives are not provided by this entry.
The four legs are independent; the chemists' extra conjugations at 0/2 compose
with each coefficient view's conjugation. Source values are active as well.

Directions and adjoints correspond to each input's full physical storage,
including origin, padding, affine stride and repeated reads. Tangent and seed
are contiguous logical MO values in `(p,q,r,s)` order. An empty source direction
means zero; an empty source adjoint omits its output, so a fixed AO source does
not require an extra four-index AO gradient buffer. JVP overwrites; VJP adds
and preserves seed, using the real complex inner product. Column selections
may repeat: each contribution scatters back to its original storage address.
The four coefficient adjoint spans may be identical for a common C; one owner
accumulates them sequentially. Partial overlap, source/adjoint overlap and all
workspace/input/control-metadata aliases are rejected before any output write.
Borrowed request, frames, storage and column arrays must stay alive and immutable
through the call; no pointer equality is used as a numerical revision check.

`AO2MOJvpWorkspaceElements` / `AO2MOVjpWorkspaceElements` query caller-owned
T-element capacities, including real-to-complex source staging. The plan has
four C packs, their direction/adjoint packs, source plus three primal quarter
intermediates, two derivative ping-pong buffers and one reused phase scratch.
Let B be total packed C elements, P the sum of source and first three quarter
sizes, M the largest source/intermediate/output, and I_k/O_k a quarter's input/
output sizes. Reserved capacity is `2B+P+2M+max(O_k)` for JVP and
`2B+P+2M+max(2O_k+I_k)` for VJP. The reverse bound covers a transposed target
and complex conjugate-only packing even when a special vector shape needs less.
Natural T alignment is sufficient. Empty output or an empty AO contraction
requires zero workspace: JVP writes logical zeros and VJP adds nothing.
Input/output payloads, metadata stack, resource backing and third-party memory
are separate; workspace bytes are not process peak memory.

The derivative traversal uses the same four-quarter ordering and existing
Matmul JVP/VJP providers compiled by Enzyme, not finite differences or scalar
four-index contraction kernels. Selection and dtype transport apply their
explicit linear pullbacks; real AO cotangents receive the real part. The first
three primal quarters are recomputed per call, and the current Matmul providers
also recompute primal values internally: up to fifteen GEMMs per derivative.
There is no persistent tape, hidden numeric allocation or new thread team;
callers keep their BLAS thread scope. Concurrent calls, including in an existing
OMP team, require independent outputs/workspaces. The current implementation
is resident and conservative in memory, not a performance-optimal OOC/OO claim.
LP64 phase dimensions, overflow, storage lengths, budgets and aliases preflight
before writes. Failures during backend execution can invalidate partial output.
This API is one local ActiveC building block; reference/Fock updates, implicit
response and full molecular gradients remain
separate work, as do the final PySCFAD comparisons.

`AO2MOVjpJvpWorkspaceElements` / `AO2MOVjpJvpInto` additionally compute
`D[AO2MO'(AO,C)* seed][dAO,dC] + AO2MO'(AO,C)* dseed` in the same original
storage coordinates. Both seed spans are required; source direction and source
cotangent may independently be omitted. This exact directional rule composes
primal/tangent quarters and normal/directional reverse Matmul rules, with no
finite differences, Hessian materialization or persistent tape. Its 25 fixed
slots reserve `3B+2P+4M+max(2O_k+I_k)` T elements; old JVP/VJP capacities remain
unchanged. It recomputes at most 48 GEMMs and retains the existing alias,
add-to, complex/conjugation and empty-domain contracts. Scalar-spin overloads
sum all four sigma/tau channels, reusing the maximum single-channel scratch;
shared full coefficient storage accumulates once per mathematical contribution.
This is a local second-order block; a relaxed method HVP also needs physical
field, amplitude/adjoint response and actual orbital-chart derivatives.

## Scalar GHF spin sum and coefficient views

`AO2MOReference<T>::SelectScalarSpin(columns)` returns alpha/beta row views of
one spin-stacked scalar GHF MO family in the native spherical AO frame. It
retains the same owner contract as `Select`: keep the named adapter and column
span alive. No coefficients are copied or gathered. Only `Report().rank` columns
are exposed; invalid columns, a non-spin-stacked result and temporary-adapter
selection are rejected. A trial can supply current coefficient views and a new
revision without mutating the retained SCF result.

`ScalarSpinAO2MOChannels(frame, components)` takes two four-slot requests for
alpha/beta components and returns the four `(sigma,tau)` requests in fixed order
`00,01,10,11`. Each corresponding slot must have the same family identity,
revision and complete ordered column list, and channel labels 0/1. They are two
components of the same selected MOs, not independent UHF orbital families.
The four legs may still use different coefficient families and selections.
The frame is native spherical; AO values are real and spin independent.
Metadata identity is a caller contract, not proof of coefficient orthogonality.

The dense workspace overload is
`work.ExecuteInto(source, components, output, panel, execution)`. Prepare its
usual frames/shape using `components[0]`; supply one caller-owned panel with
`output.Size()` T elements (zero is enough for an empty source/output). It
reads every current coefficient value, sums all four channels, and allocates
no new numerical memory. Unique inputs are validated before writes; the panel
has separate alias checks. Contiguous output merges use the same ordered `+=`
as the original molecular loops, with the existing CopyInto for strided output.
The workspace retains the final beta/beta packs: the single-request snapshot
overload remains a single channel, so call the component overload explicitly
for the complete spin sum. GMP2 and GCCSD now use this same value path.

The `AO2MOJvp/VjpWorkspaceElements` and `AO2MOJvp/VjpInto` overloads in
`ao2mo/response.hpp` accept `(source, frame, components, ...)`. Their coefficient
direction/adjoint ports are `array<array<span<...>,4>,2>`, addressing each full
original storage, including both row components when they share one matrix.
The JVP sums the four channel tangents. Every VJP channel gets the same seed
for one logical output, with no factor4 or averaging; cotangents add to their
physical C addresses. All eight identical full C adjoint spans may coalesce a
common matrix, but partial overlap remains forbidden. Source direction/adjoint
omission keeps the original fixed-AO semantics.

One channel derivative scratch is reused sequentially; JVP adds one logical MO
panel, VJP needs only the maximum channel VJP scratch. Empty domains require0.
There is no spin-stacked AO ERI, fourfold peak scratch, persistent numeric cache,
implicit allocation, new thread team, MPI or HDF5 operation. The resident,
full-MO-seed and first-derivative limitations still apply. This first derivative
traversal performs four existing channel derivatives; shared-half AD lowering
is not implemented and no universal speed claim follows.

Tests include independent raw-storage eight-index/spin sums for all inputs,
coalesced/initialized/repeated adjoints, strided output and late-beta finite
failures before writes. A physical Li/STO-3G genuine-complex spin-mixed GHF
reference tests a nonzero occupied/virtual tangent against independent AO/spin
JVP, real-inner-product duality and joint differences with fresh C. Existing
molecular GMP2/GCCSD numerical oracles remain unchanged. The active h/F/Eref,
noncanonical residuals and implicit response needed for total OO gradients are
not supplied by this coefficient-transform entry.
