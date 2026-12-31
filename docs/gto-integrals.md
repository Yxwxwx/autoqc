# GTO backends and whole-molecule integrals

## Backends and whole-molecule planning

`AUTOQC_GTO_BACKEND=None|Libcint|Libint2|Libintx|Md` selects the default at
configuration time and exports `autoqc::kGtoBackend`; the default is `Md`.
The reduced core-only presets explicitly select `None`. Existing CMake caches
retain their selection; use `-DAUTOQC_GTO_BACKEND=Md` to update one. `None` retains explicit
backend requests for existing batch clients. Missing capabilities never select
another library. The current cluster configurations use Clang 21.1.8, C++23,
MKL 2025 LP64 and LLVM libomp, with one integral kernel per OpenMP worker.
MPI is not involved in assembling these local NDArrays.

mdgint supplies spherical `kScalarPNuclearP` and spinor
`kScalarCoulombSSLL/kScalarCoulombSSSS`, using raw unscaled representatives
compatible with libcint. RHF/UHF/GHF, their SFX2C1e variants, DHF and
X2CAMF-HF can use mdgint throughout. X2CAMF retains its full-minus-spin-free
atomic Fock definition. Explicit libcint selection remains available.
Optional SAP/Gaussian-potential adapters and operators such as `int2e_p1vxp1`
retain their explicit libcint requirement; unsupported requests fail without
switching libraries. The mdgint adapter retains its existing maximum shell
angular momentum of 6 and requires external-memory admission.

| Provider | Cartesian S/T/V/ERI | Spherical S/T/V/ERI | Scalar spinor S/T/V/ERI | RKB/Gaunt/Breit |
| --- | --- | --- | --- | --- |
| libcint | Yes | Yes | Native | All listed kernels |
| Libint2 | Yes | Yes | Spherical integrals plus explicit spin projection | Unsupported |
| LibintX CPU | Unsupported by its pure-spherical CPU kernel | Yes | Spherical integrals plus explicit spin projection | Unsupported |
| `src/mdgint` | Yes | Yes | Native | Small-component Coulomb; LSLS/LSSL/SLLS/SLSL magnetic kernels |

libcint and mdgint support point and Gaussian nuclear charge distributions for
both ordinary nuclear attraction and native-spinor small-component attraction.
`NuclearModel::kGaussian` uses the caller's positive `zeta` in Bohr⁻² with density
`Z*(zeta/pi)^(3/2)*exp(-zeta*r²)`, matching PySCF `set_nuc_mod`.
The MD adapter preserves each source's model and width, including mixed models;
it does not infer nuclear radii. Libint2/LibintX retain their point-only contract.
Updating the mdgint `Nucleus` layout requires rebuilding its archive together
with the public header; prebuilt archives from before Gaussian support are incompatible.

`mol/potential.hpp` additionally provides `GaussianPotentialInto(mol, request,
terms, V, W, allocator, byte_limit)` for signed external Gaussian potentials.
Each `GaussianPotentialTerm{center, weight, zeta}` denotes
`weight*erf(sqrt(zeta)*r)/r`, with positive zeta in Bohr⁻². It does not alter
the Mole's nuclear sources. Current support is libcint with a nuclear/spherical
request and real outputs (`W=p.V.p`), or nuclear/native-spinor and complex
outputs (`W=sigma.p V sigma.p`), all unscaled. Outputs overwrite caller-owned
local views with arbitrary valid affine strides; aliases are rejected.
Packing, normalized orbital coefficients, cache and one shell-pair panel have
explicit allocation origins and join both output payloads in the byte limit.
Integral loops make no new AutoQC allocations. Preflight/admission errors
preserve outputs; a numeric/backend failure during integration invalidates them.
No implicit file access, whole-ERI allocation or backend fallback occurs.
The overload with just `V` omits the momentum kernel/cache at compile time.

`Md` builds the in-repository module, not the old installed mdgint archive.
Its GEMM uses the independent module's `kernels.hpp` / `blas.cpp`, with
MKL, OpenBLAS or Native selected when building mdgint; it does not include
AutoQC's `utils/blas.hpp`. Module-owned vectors/caches remain outside the autoqc allocator
and require explicit `GtoMemoryMode::kAllowExternal` admission. Libint2 and
LibintX also require this mode. libcint's official Breit convenience functions
allocate a temporary, so Breit requires it as well; the library is unmodified.
Known external payload, controlled worker backing and opaque internal memory
are reported separately. An execution limit is not a bound on opaque caches/RSS.
For a single real MD Coulomb quartet, the plan also admits both output vectors
when the module selects a bra/ket exchange followed by output restoration.
The module's shape-only `CoulombOutputBufferCount` query describes this payload;
it does not bound the module's pair/R, projection, BLAS or retained pool memory.

The AutoQC adapter is header-defined in `gto.hpp`, with its types and provider
bindings in `gto_types.hpp` and `gto_backend.hpp`. mdgint remains independently
compiled. `AUTOQC_MD_LIBRARY=/absolute/path/libmdgint.a` can reuse an archive
built with the same toolchain, ABI, MKL and declared `AUTOQC_MD_ISA`; its hash
enters the build identity. Without it, CMake builds the in-tree module.
Consumers link `autoqc::gto` so all translation units receive the same provider
and ABI definitions; mixing backend macros within one program is unsupported.

With `kAllowExternal`, libcint Coulomb, SSLL/SSSS and spin-free SSLL/SSSS plans
create one operator-specific `CINTOpt` and share it read-only across workers.
SSLL/LLSS bindings share that plan and count its optimizer payload once; worker
scratch remains separate. The plan owns
its destruction; explicit materialization rebuilds an independent optimizer.
The libcint 6.x index, coefficient and pair-cache payload is admitted before
construction and reported as external packing bytes; allocator overhead remains
external. Immutable packing needed for materialization is allocator-owned plan
metadata. These caches increase preparation cost and the admitted memory;
`kControlled` retains caller-buffer execution without the optimizer.

For real Coulomb, the adapter uses `(ij|kl)=(lk|ji)` to submit reversed shells
to libcint, giving a row-major source without a transpose. Cache admission queries
that same ordering; normalization factors and public logical indices stay in the
requested order. Spinor and other operators retain their existing mappings.

Use `GtoPlan::Describe(request, spec.Counts(), symmetry)` before building the molecule.
Its constexpr result gives the single-component output shape and byte count,
the number of shell tasks, and the number of stored blocks. Real Coulomb
uses the same unique shell quartets across s1, s4 and s8. The compact
mdgint and libcint plans retain shell pairs. The result excludes worker
scratch and backend allocations. Backend capabilities and numerical Schwarz
bounds are checked when preparing the real plan.

`GtoPlan` accepts either a whole molecule and output symmetry, or an explicit
list of shell tasks. Both use worker-local `GtoEngine` and the same integral
kernels. `Into` overwrites caller-owned local contiguous
row-major `NDArray` storage, creating explicit worker bindings before numerical
execution. `ExecutionContext` manages the node-local thread budget and MKL's
thread-local override; kernel calls do not change global threading state.
For real `kS4`, `Into` also accepts a zero-based work partition and total
partition count. Each call fills the full local shape, with zeros in
unowned entries. Summing the partitions reconstructs the tensor. The
caller owns any MPI reduction.
The Md binding owns one original copy of each logical shell per worker. Batches
borrow that immutable data through four bounded index lists, allowing repeated
and nonconsecutive compatible shells without copying their exponent/coefficient
vectors. For spherical FP64 Coulomb with general contractions, binding also
prepares each contraction column once and removes exact zero coefficients.
Expanded batches borrow these columns, retain the native primitive-length bra
ordering, and copy directly into contraction slices of the caller's output.
This removes per-batch shell copies and the extra contraction reorder buffer.
Index scratch uses planned storage; column vectors and native scratch remain
external memory, with the additional column payload included in admission. The current
whole-molecule Md and libcint two-electron plans store
O(nshell²) self-pair descriptors and generate at most 64 quartet descriptors
per worker. Real Coulomb uses canonical pairs; native spinor, Pauli and other
two-electron operators use ordered pairs. Other backends retain explicit tasks.
Libcint preparation queries the cache requirement of every generated quartet
(O(nshell⁴) queries, O(nshell²) metadata); it never assumes self-pair cache
requirements bound mixed angular-momentum or spinor kernels. `Shape()` describes a
whole result; `Shape(block)` describes an explicitly supplied task.
Compatible real spherical FP64 pairs are grouped by angular momentum and
contraction count. Workers draw small pair tiles, preserve the original
canonical quartet ownership, and size each batch from its actual block shape.
Intermediate output views within a uniform pair tile reuse the first validated
layout with checked storage rebinding. Full-batch shape, alias and snapshot
validation still precedes writes.
Identical immutable shape/stride metadata share one injectivity proof within a
call; each output's data and metadata alias checks remain separate.
An intermediate output buffer targets 256 KiB, or one largest block if larger.
`Memory().Bytes()` describes one engine's planned backing. `Into` additionally
allocates worker control and, except for direct s8 below, output buffers and
view descriptors through its allocator; include these separately in the budget.
SIMD pair exchange accounts for expanded contractions and restores both quartet
and AO index order; it does not change the published output layout.
Expanded contraction blocks reuse the prevalidated output strides with a checked
origin offset, avoiding repeated slice construction. Scaling, finite-value
validation and assign/accumulate semantics are unchanged.

When one or both pairs contain general contractions, eligible low-order native execution shares
primitive Coulomb values and projects their two sides with the project's native
small-matrix GEMM. The same implementation handles ssss and quartets containing
one p shell, processing at most 32 ket primitive rows at a time. The p path is
limited to 64 logical pairs per side, four contractions per shell and 128
primitive pairs per logical pair; larger cases retain the original kernel.
Entirely zero primitive rows are omitted, column weights are scaled before
projection, and contraction-major AO order is restored after the p projection.
The s path retains its pair-cache workspace admission limit. These native
allocations remain external memory rather than controlled worker backing.

Real spherical binary64 batches with shell angular momenta at most two and total
degree 3…8 can also share primitive geometry across contraction columns. Ket
weights accumulate into bounded Hermite panels before bra contraction by native
GEMM; no full primitive AO matrix is retained. Eligibility uses nonzero primitive
counts and SIMD padding. Each side has at most 64 logical pairs, each shell at
most four columns and 16 primitives, and each pair at most 128 raw primitive
products. A conservative 32 MiB live-scratch admission cap excludes returned
payload, retained native pool capacity and process memory. New internal arrays
bind to the existing native PMR resource; this remains `kAllowExternal` memory.
Nonzero coefficients outside `[2^-200,2^200]` in magnitude, exponents outside
`[2^-32,2^32]`, or excessive scratch retain the original kernel. Nonfinite shared
results release their returned payload before retrying the original path.
These are execution choices; no integral threshold or precision is changed.
The whole-AO adapter selects this higher-degree path only for direct s8; s1/s4
keep their faster complete-API dispatch. Ordinary partial-output calls also
retain their existing dispatch.
The low-order sharing path remains available to all its existing layouts. Bra geometry and
Hermite lanes are packed once per ket panel of at most 32 rows, keeping primitive
matrix elements and GEMM reduction order. Additional values use fixed local
storage; dynamic buffers, worker admission and native memory ownership are unchanged.

For low-degree native radial seeds, four/eight-lane total degrees 3…8 (also
degree two with eight lanes) reuse the existing highest-order interpolation and
positive downward recurrence. The shared table, asymptotic switch, precision
criteria and external-memory contract are unchanged. This is a numerical-kernel
choice; it does not change representative-value conventions or introduce
symmetry weights. Floating-point differences remain subject to the same checks.

The original single-contraction binary64 path also folds scalar primitive pairs
for one contraction column of the same `Shell` object: diagonal weight1,
off-diagonal2. This leaves
logical AO output and s1/s4/s8 representative values unchanged; distinct shells
or contraction columns do not inherit the factor. Triangular capacity is checked
with integer arithmetic. Coefficient guards and a nonfinite-result retry retain
the original arithmetic path for extreme inputs. The failed returned payload is
released before retry, but native PMR backing can remain cached; this is neither
a zero-allocation nor a hard native-memory-budget guarantee. SIMD bra packing in
that path and the general-contraction weights above retain their existing
contracts.

Real spherical SIMD batches also omit structurally zero lower-Hermite terms in
the first projection for bra degree at most eight and ket degree two or three.
The support is determined at compile time from Cartesian powers; surviving terms
keep their accumulation order. Scalar/Cartesian and other-degree paths retain
the original loop. This does not change normalization, representative weights,
output ordering, cache ownership or the external native-memory contract.

Static molecule/basis topology determines counts and allowed index combinations
before numerical execution. Plans store shell pairs and generate bounded quartet
batches; they do not instantiate a C++ template or store a table per quartet.
Numerical normalization, prepared contraction values and optional Schwarz norms
still depend on the bound basis/geometry and are prepared at runtime.

- `kS1`: a matrix `[nao,nao]` or chemists' tensor `[nao,nao,nao,nao]`.
- `kS4`: real Coulomb `[npair,npair]`.
- `kS8`: real Coulomb `[npair*(npair+1)/2]`.

Here `npair=nao*(nao+1)/2`, with triangular AO-pair order `i*(i+1)/2+j`, `i>=j`.
Real Coulomb computes unique shell quartets and restores permitted permutations.
The s8 writer copies contiguous AO-pair segments and writes interleaved segments
to their canonical triangle. Equal-shell and equal-pair boundaries have one
writer per output value; distinct shell pairs retain their `P<Q` elements. The
plan checks triangle and byte capacities before these allocation-free writes.
Whole-molecule spherical binary64 Md s8 writes from the native result directly
to this triangle, including pair-exchanged and general-contraction blocks.
Every native batch is checked for finite values before its writes; canonical
masks refer to parent shell pairs, not individual contraction slices. The real
target is checked before worker allocation, and each generated block is checked
against the bound AO ranges. Unused intermediate worker buffers and views are
omitted; engine backing and worker control remain charged. This removes adapter
work, not native work or external allocations; partial integral requests and
other representations retain their existing output path.
Spinor and magnetic kernels use s1; PySCF's time-reversal-aware direct-SCF
`s4`/`s8` labels are not ordinary triangular packing of complex AO indices.
Invalid representation/symmetry, shape, aliasing and changed snapshots fail
before writes. An execution failure may leave partial output.

```cpp
GtoRequest request{kGtoBackend, GtoOperator::kCoulomb,
                   AoRepresentation::kSpherical};
request.memory_mode = GtoMemoryMode::kAllowExternal;
const GtoPlan plan(request, mol.View(), GtoSymmetry::kS8, allocator);
auto allocation = Buffer<double>::Create(allocator, ArrayProduct(plan.Shape()));
if (!allocation) { throw std::bad_alloc(); }
auto values = std::move(allocation).Value();
const NDArray<double, 1> eri(values.Span(), {plan.Shape()[0]});
plan.Into(mol.View(), eri.AsDynamic(), allocator, context);
// values owns the memory; eri is only a view.
```

The real Coulomb s4/s8 buffer can be borrowed directly by `SymmetryView` in
`utils/ndarray.hpp`, using `kCoulomb` with `kPairs`/`kPairTriangle`. Its four
`IndexSpace` entries must identify the same ordered AO space and snapshot;
the buffer owner must outlive all contractions. No s1 restore is required.
The mu01 Md integration probe checks three nonsymmetric density RHS and a
bounded one-axis AO→MO block against full-domain sums of Extended integrals;
this finite check does not establish arbitrary transformations or CC coverage.

For partial integrals, supply only the required `GtoTask` entries. Each task's
four axes select a molecule slot and shell; nonconsecutive and repeated shells
are permitted. Bind `GtoEngine(plan, inputs, allocator)` once and call
`ComputeBatch(inputs, first, outputs)` with caller-owned block buffers. This
does not construct the complete AO tensor. HF/direct and AO→MO code can consume
each block immediately or pass it to an explicit storage layer. The integral
kernel neither chooses an in-core/out-of-core algorithm nor writes files.

Whole-molecule plans can also bind the same engine directly. `ShellTask(i)`
returns shell indices in `ComputeBatch` order; derive each axis size from the
molecule’s AO offsets. Real Coulomb enumerates unique s8 shell quartets even
for s1/s4 output layouts; other operators and spinors enumerate the ordered
domain. The caller is responsible for symmetry completion when consuming these
blocks. A whole-plan batch accepts at most `GtoEngine::kBatchLimit` (64)
outputs, with no execution-time AutoQC allocation; buffers and their shape/stride
metadata must survive the synchronous call. Reuse the binding across all batches
and iterations. Existing shape, alias, snapshot and assign/accumulate checks
apply before any batch output is written. Backend failures invalidate the batch.

`ComputeTasksInto(inputs, tasks, outputs)` accepts up to 64 explicit ordered
quartets on a compact whole-molecule libcint or mdgint plan. All axes refer to
slot zero; shell order and repetition are unrestricted. Unlike `ComputeBatch`,
this can form a complete ordered AO panel without materializing the full task
list or expanding canonical s8 images in the consumer. Caller-owned outputs
include the leading component axis when needed. The engine reuses its binding
and checks all tasks, output layouts and aliases before writing. Libcint cache
queries also preflight each reordered quartet against the prepared capacity;
insufficient capacity is rejected without growing the binding. No new AutoQC
allocation occurs. Libint backends and explicit-task plans are not supported
by this entry; use their existing `ComputeBatch` contract.

`MaterializeShellPlan(allocator)` explicitly returns an independent task plan
when all canonical shell blocks are actually needed. It can require
O(nshell^4) metadata; the returned plan owns its metadata and normalization data
and can outlive its source plan. Ordinary full or partial evaluation does not
require this expansion. `GtoTensorPlan` and the borrowing `ShellPlan()` getter
have been replaced by this single plan interface.

`request.schwarz_cutoff` is independent of libcint's `exponent_cutoff` and
defaults to zero (disabled, no bounds allocation). A positive value is supported
only for spherical Md Coulomb with one molecule snapshot, including explicit
shell tasks and their materialization. Planning evaluates every `(AB|AB)` in
Extended and FP64, takes the largest absolute AO-pair diagonal, and pads it by
32 times their maximum disagreement plus 64 double epsilons times the maximum.
The square root is rounded upward, with a minimum normal-double squared norm;
negative diagonals retain the pair with an infinite bound. `SchwarzBounds()`
borrows these O(nshell²) estimates in canonical shell-pair order.

Execution skips only when the padded bound product is below the threshold;
the division comparison rounds toward retention at the boundary. The table is
bound to the plan's snapshot/key and is copied on explicit materialization.
Whole output is cleared after validation/resource admission, before filtered
execution; explicit skipped blocks assign zero or leave accumulations alone.
Bounds preparation and its external allocations are setup costs, not free
prepared execution. These numerical margins are not an interval-arithmetic
certificate for arbitrarily ill-conditioned bases; further stress/reference
validation remains necessary. The cutoff bounds individual discarded ERIs,
not accumulated J/K or energy errors.

The earlier frozen seven-molecule audit checked actual accepted quartets at six
cutoffs in all three layouts on 1/8 cores (252 configurations). The current
retained library was checked again on mu01 CPU0: all 126 one-thread configurations
match freshly generated installed PySCF CVHF acceptance sets; see the
[current audit](../tmp/md-coulomb-20261021/boys-final-schwarz-report.md).
This does not add CVHF screening to
PySCF's default s1/s4 API. At `1e-14`, comparisons retain the fixed ERI tolerance;
the largest observed J/K change from unscreened Md is `2.61e-14` for the tested
symmetric/asymmetric densities. Larger cutoffs are checked against discarded
reference values separately. High-angular and radial-scale tests also compare
against Extended and reject changed basis snapshots. These finite checks do not
certify arbitrary bases. H2O retains every quartet at `1e-14`, and table setup
slows the full call; screening remains optional and disabled by default.

The scalar `kScalarPNuclearP` operator exposes `int1e_pnucp_sph` for spin-free
X2C: rank two, spherical libcint/mdgint, unscaled real `p V p`; it is distinct
from the spinor small-nuclear operator below. Other backends and representations
are explicitly rejected.

`TimeReverseSpinor(l, index, kappa)` in `gto_types.hpp` is constexpr and returns
the angular partner index and phase for `Theta=-i sigma_y K`; applying it twice
gives phase −1. It uses the same Condon–Shortley/native spinor order as
`LabelSpinor` and libcint, including separately selected j branches.
`SpinorKramersOrderInto(molecule.View(), order)` fills caller-owned `size_t`
storage of length `NumAOs(kSpinor)` with a paired-to-native permutation. Positive
phase representatives come first, then their partners, giving `[u,Theta u]`
without additional sign multiplication. It allocates nothing and checks shell
offsets, output capacity and metadata aliases before writing.

For a time-even matrix, `Hpaired(i,j)=Hnative(order[i],order[j])` has the
quaternion structure accepted by `utils/kramers.hpp`; backtransform coefficients
with `Cnative(order[i],j)=Cpaired(i,j)`. No source views are retained. Associate
the permutation with the source AO frame and regenerate it after basis/order
changes. Pass `AOFrameLayout::kRkb` as the third argument for native RKB storage
`[large,small]`: the output length is twice `NumAOs(kSpinor)` and the paired
order is `[large u,small u,large Theta u,small Theta u]`. Each small-component
native index is offset by `NumAOs(kSpinor)`; there is no extra phase or RKB
scaling in this permutation. Spin-stacked spatial AO layouts are rejected.
The helper does not impose Kramers occupations or project a time-odd operator. The angular phases
are independently tested through the real-spherical spin transformation and
the native permutation is checked against PySCF's `gto.mole.time_reversal_map`.

Additional operators follow the **unscaled PySCF kernel** conventions:

| GtoOperator | PySCF/libcint kernel |
| --- | --- |
| `kSmallOverlap` | `int1e_spsp_spinor` (= twice spinor kinetic) |
| `kSmallNuclear` | `int1e_spnucsp_spinor` |
| `kCoulombSSLL`, `kCoulombSSSS` | `int2e_spsp1_spinor`, `int2e_spsp1spsp2_spinor` |
| `kScalarCoulombSSLL`, `kScalarCoulombSSSS` | `int2e_pp1_spinor`, `int2e_pp1pp2_spinor`; mdgint scalar outlets |
| `kGauntLSLS/LSSL/SLLS/SLSL` | `int2e_ssp1ssp2/ssp1sps2/sps1ssp2/sps1sps2_spinor` |
| `kBreitLSLS/LSSL/SLLS/SLSL` | the same four suffixes with `int2e_breit_` |

For libcint and mdgint, spherical `kCoulombSSLL` and `kCoulombSSSS` expose
real components matching `int2e_spsp1_sph` and `int2e_spsp1spsp2_sph`, with
`components=4` and `16` respectively. These are component-first s1 blocks,
not scalar ERIs or native spinor tensors. SSLL components multiply
`[iσx,iσy,iσz,I]`; SSSS component `a+4*b` multiplies the corresponding
first- and second-electron matrices. Values contain no RKB scaling. Other
component counts and Cartesian requests for this component layout are rejected. The existing one-component native spinor interface is
unchanged.

Each S axis omits the RKB factor `1/(2c)`. Raw Gaunt omits the physical minus
sign; Breit includes its `-1/2` combination. These are integral kernels for a
subsequent 4C method, not a Dirac Hamiltonian/SCF implementation. mdgint supports
all four single-quartet magnetic permutations in binary64 and Extended. SLLS/SLSL
reuse the corresponding LSSL/LSLS kernel with both pairs reversed, followed by
complex conjugation and restoration of the original axis order. These entries
retain two full complex buffers; the plan charges both as known external payload.
Internal allocations remain external/unbounded, so controlled-memory requests
are still rejected. The native complex spinor batch interface remains Coulomb-only.
For mdgint, real spherical Gaunt/Breit requests additionally accept 16 Pauli
components in the same `(iσx,iσy,iσz,I)` product basis, with index `a+4*b`.
This is distinct from libcint's spherical magnetic component layouts.

Md real-Pauli workers use `PreparedPauli` with planned 64-byte-aligned scratch
and a separate real output panel in the existing worker allocation. Compact
plans admit the full-cache/compensated-fallback boundary as well as maximum
shell dimensions; primitive count alone is not a monotone workspace bound.
Prepared metadata is part of each worker's control storage; nested shell
vectors and BLAS/shared tables remain external. The MKL adapter and RKB
consumer passed paired builds, numerical/resource checks and same-host 1/2-rank
Fock/AO2MO validation; Native/OpenBLAS release and cross-node scaling remain
unverified.
Ordered `ComputeTasksInto` calls can group up to 64 eligible single-primitive,
single-contraction ssss binary64 tasks through `ComputePauliBatchInto`. At least
12 live tasks are needed; general/high-angular/Extended requests retain the
existing single-task path. Descriptors, packet scratch and raw output all occupy
the admitted worker slot. If the optional larger slot exceeds the net budget,
planning retains the original scalar layout. RKB direct DC Pauli workspaces may
prepare bounded perworker SSLL/SSSS queues; queue allocation failure retains the
existing Pauli route, and SSSS cache hits retain their established path. MPI
logical task ownership/counts remain unchanged. These queues passed the MKL
numerical, whole-consumer timing and paired MPI gates above. RKB magnetic
contractions retain their existing complex route; the module's magnetic Pauli
output does not imply a new magnetic RKB consumer.

4C comparisons retain unscaled maximum absolute errors and the original
`1e-11 + 1e-10*abs(reference)` diagnostic, including its failures. Acceptance
for RKB kernels applies the omitted `(1/2c)` per S axis to both values before
using that same fixed tolerance. Tight unc primitives can have large unscaled
derivative integrals and tiny cancellation residuals at symmetry zeros; a raw
absolute-error claim is not inferred from a physical-scale comparison. Ordinary
S/T/V/ERI retain the unscaled criterion. The independent mdgint scalar/spinor
comparison and the small-overlap/twice-kinetic identity supply additional checks.

A localized PySCF 2.9.0 LSLS comparison identifies one such raw failure: four
normalized, same-center s primitives with exponent 11720 give a PySCF value
`-2.9103830456733704e-11` at spinor indices `[0,1,0,1]`. Both Md precisions give
zero, as required by total angular-momentum projection conservation. The
installed libcint `gauge_r1` component supplies the residual. All 10,000 oxygen
s-primitive quartets obey this selection rule in Md; the original raw PySCF
diagnostic still fails and is not relabeled as passing. This block diagnosis
does not replace a full spinor regression; evidence is in
`tmp/md-coulomb-20261021/breit-selection-report.md`.

## Normalization and angular conventions

Logical order is center, input logical shell, contraction, angular component.
Raw NWChem coefficients multiply normalized primitives. `NormalizeRadialCoefficientsInto`
writes a separate contraction-major coefficient buffer for normalized radial
functions, preserving source data and contraction signs. Its radial norm is

`N_l(a) = sqrt(2 * (2*a)^(l+3/2) / Gamma(l+3/2))`.

A positive contraction normalization factor is calculated using normalized
primitive overlaps `(2*sqrt(a*b)/(a+b))^(l+3/2)`. Coefficients are scaled before
accumulation; sums and logarithmic factors use `long double`. Overflow,
nonrepresentable nonzero packed coefficients, zero norm and cancellation near
extended-arithmetic roundoff are rejected. The cancellation guard is a known
limit, not a general error certificate for arbitrarily ill-conditioned bases.
Output may be partially written on numerical failure and must not be consumed.

Cartesian order is descending lx, then descending ly, with lz completing l.
Each Cartesian component has unit angular norm. For powers `(x,y,z)`, the
multiplicative angular factor is

`sqrt(Gamma(l+3/2) / (2*Gamma(x+1/2)*Gamma(y+1/2)*Gamma(z+1/2)))`.

This includes s and p factors. A backend with its own s/p normalization must
account for that exactly once. Libcint's raw Cartesian output for higher l is
not assumed normalized.

Complex spherical harmonics use Condon–Shortley phase. Real harmonics are:

- `R_0 = Y_0`;
- `R_+m = ((-1)^m Y_m + Y_-m)/sqrt(2)`;
- `R_-m = i*(Y_-m - (-1)^m Y_m)/sqrt(2)`, for m>0.

p order is px/py/pz (real m=+1,-1,0); other l use m=-l,...,+l.
`CartesianToSphericalInto` expands the associated Legendre polynomial and
`(x+i*y)^m`, then divides by the normalized Cartesian angular factors.
With `chi_sph = chi_cart*C`, the required relation is
`C† S_cart C = S_sph`. The rectangular C is not assumed Euclidean-unitary.

Spinor order is j=l-1/2 first when l>0, then j=l+1/2; mj increases within each
branch. `LabelSpinor` uses integer two_j/two_mj. Kappa=l selects the lower branch
(2l functions), kappa=-(l+1) the upper branch (2l+2); kappa=0 means the complete
space. Spherical-to-spinor rows are alpha spherical AOs followed by beta AOs.
For j=l+1/2, the alpha/beta coefficients are respectively
`sqrt((l+mj+1/2)/(2l+1))` and `sqrt((l-mj+1/2)/(2l+1))`.
For j=l-1/2 they are `-sqrt((l-mj+1/2)/(2l+1))` and
`sqrt((l+mj+1/2)/(2l+1))`. The orbital m is mj-1/2 for alpha and mj+1/2 for beta.
These conventions agree with the inspected PySCF implementation
([spherical/spinor source](https://pyscf.org/_modules/pyscf/symm/sph.html)).
They define a spin-angular space, not kinetic balance, a small component, SOC,
Gaunt/Breit, or picture change.

## Prepared shell point evaluation

`GtoSpinorShellValues(basis, shell, allocator, byte_limit)` owns normalized
radial coefficients, exponents, Cartesian powers and the combined angular
transform. The original basis may be destroyed; the allocator must survive.
`Size()` is the contraction-major spinor count. `Into(displacement, output)`
overwrites a local complex NDArray of shape `[4,2,Size()]`: value/dx/dy/dz,
alpha/beta, spinor. Displacement is relative to the shell center in bohr.
It performs no numerical allocation and uses a fixed 3x25 power workspace.
Independent outputs may be evaluated concurrently using the same plan.

Preparation admission includes persistent arrays, temporary transform arrays
and their controls. Non-affine/distributed, overlapping or incorrectly shaped
outputs and invalid coordinates are rejected before writing; arithmetic overflow
during evaluation invalidates output. Strided writable outputs are supported.
The plan covers kappa=0 (both j branches), l<=24 as in existing angular helpers.
It does not apply RKB scaling: the caller forms sigma.p/(2c) from derivatives.
This is shell evaluation, not a molecular grid, spatial integral or QED-SCF API.

## Testing boundaries

`unit_test/mol/mole_test.cpp` checks analytic Gaussian identities, normalization/transform metrics,
real/complex batch output, s1/s4/s8 reconstruction, input invalidation, resource failures and
OpenMP worker isolation. External PySCF comparisons and performance drivers are separate
experiments under `tmp/`; they are not dependencies of GoogleTest or the public SDK.
Libint-family backends remain optional and are not required by the main libcint/mdgint path.
No production GTO AD API is provided; derivative integral kernels are a separate scientific feature.

`CrossOverlapInto` 在准备期计算不同 Mole/basis/geometry 的矩形交叉度量；
`kOverlap` 为普通 overlap，spinor 的 `kSmallOverlap` 为未乘 `1/(2c)` 的
`<sigma.p bra | sigma.p ket>`。其他算符拒绝；输出与规划/worker 内存显式计费。

显式无 AO 核源可通过 `Mole::Create().Nucleus(symbol,x,y,z)` 定义，并与独立
`GhostAtom` 基组中心混合。它仍进入 libcint 的核坐标/电荷表，但不生成 shell/BAS
条目；既有 shell→center 映射承担 AO 位置，核势直接遍历真实核源。
这是同一 GTO/JK 数值路径，未增加另一套外势积分或修改 mdgint kernel。
此布局的 point/Gaussian、real/native spinor 验证范围与限制见 `docs/mol.md` 和
`docs/scf.md`；ECP 不由无 AO 核源或有效电荷近似实现。


### libcint 的显式 ISA 配置

`AUTOQC_ENABLE_LIBCINT=OFF` 为默认值。开启后，CMake 用 Git 获取 libcint 6.2.0
（`42ec76d6b57d8f0de8e515109c809f67e52040eb`），以项目的 C 编译器构建静态库，
随 SDK 安装，并由 `autoqc::gto` 链接；不查找 `external/` 或系统的 libcint。
使用上游 `(px,py,pz)` 次序，关闭旧 CINT2/Fortran 接口和 `-march=native`。
`AUTOQC_LIBCINT_ISA=Portable` 为默认值；`SSE3` 仅给 libcint 添加 `-msse3`，
不向 AutoQC C++ 代码添加 ISA 参数；所有 translation unit 继承同一能力声明。
SSE3 配置在 x86 GCC/Clang 的 backend capability 检查中先确认 CPU 支持，
再允许进入 libcint；不支持的 CPU/查询平台明确返回 unsupported。
构建身份记录源码版本、编译器、编译选项及 ISA，属于源码/配置指纹，
不是二进制哈希。普通 Portable 构建编译掉这项检查。其他 ISA 不由此选项声明。

libcint 6.2 的 `CINTgout2e` 根据 `__SSE3__` 选择自带的 SIMD 实现；这是
第三方原有实现。其归约顺序可与通用实现不同，应按相同科学误差标准验证。
当前实验及固定工具链、编译参数、实际加载库和数值/性能记录见项目 `tmp/`
中的 `perf/scf-20261102/cint-sse3/`，不把一次硬件测量解释成通用加速。

当同一进程环境还包含另一个同名 libcint 时，需把所选库目录放在运行时
搜索路径前部，并核对实际加载路径；编译期声明不能替代动态库部署。
SDK-only 构建关闭 CLI 后，安装前需显式构建已有的 `autoqc_catalog` target。

### Real density-fitting shell source

`mol/df.hpp` provides `GtoDFWorkspace<representation>` for libcint real
spherical or Cartesian Coulomb two-/three-center integrals. Construction takes
separate immutable primary and auxiliary Mole views, an explicit allocator and
byte limit. It copies normalized libcint basis/environment data and AO shell
offsets; execution does not borrow the original Mole views. Frame getters retain
the two exact AO identities. This is an explicitly chosen fitting basis, not
an automatic approximation selected under memory pressure.

`MetricShellInto(P,Q,out)` writes `[nP,nQ]`; `ThreeCenterShellInto(P,i,j,out)`
writes `[nP,ni,nj]` for `(ij|P)`. Both overwrite, accept nonoverlapping strided
output, reject incorrect shell indices/shapes and overlap with workspace, and
restore the same per-AO normalization factors as the existing GTO path. Empty
screened shell blocks overwrite with zeros. Caller retains all output and
provides a separate workspace for concurrent calls. No MPI, HDF5 or new
AutoQC allocation occurs during shell execution.

Preparation queries cache requirements over the actual shell combinations
without retaining a cubic task table, then allocates one maximum shell block
and libcint cache. `Bytes()` is object plus retained controlled allocation;
`PreparationBytes()` includes peak temporary normalization storage. The supplied
limit is capped by both Mole memory policies; caller-owned inputs/results and
other live resources need separate admission. A prepared `int3c2e` optimizer is
reused over the frozen environment and released by libcint RAII cleanup; metric
2c calls retain a null optimizer. `ExternalBytes()` reports the existing
conservative libcint optimizer capacity estimate, reserved separately within
the byte limit. It is not a measurement of libcint malloc usage. Other libcint
internal allocations remain external. For spherical input, `PrepareSpinor()`
also prepares raw LL and SS panels for `ReadSpinorPairPanelInto`. See
[RI and CD](df.md) for the molecular interface, including auxiliary basis
selection, the mdgint provider and AO-pair pivoted Cholesky.

`GtoDFWorkspace::MetricInto(output)` assembles the real auxiliary metric into
caller-owned storage. `ReadPairPanelInto(first, output)` produces raw three-center
integrals `[P, mu*nAO+nu]` for a bounded contiguous interval of ordered AO pairs.
It can be passed directly as the reader of `AO2MOMetricWorkspace<double>::Execute`;
no full three-center array is required. Both accept non-overlapping strided
outputs and precheck shape, range and workspace aliasing before writing. Execution
uses the prepared shell block/cache without new AutoQC allocation. Shells crossing
panel boundaries are recomputed; choosing panel width therefore trades memory
against integral work. The full metric and whitening storage remain explicitly
budgeted by the caller. These local operations do not distribute auxiliary rows.

For transformation before whitening, `ReadPanelInto(P, mu, nu, output)` reads a
rectangular AO panel for one auxiliary function. Real or complex output panels
can feed the existing `AO2MOPairWorkspace` reader callback directly; the latter
snapshots the selected coefficients and applies left conjugation. This source
still returns raw `(P|mu nu)` integrals, not normalized DF factors. Apply the
auxiliary metric separately with `AO2MOMetricWorkspace` to the resulting selected
MO-pair columns. Source and coefficient AO frames must match at preparation.
The reader may recompute the same auxiliary shell for different functions or
panels; no persistent integral cache or automatic performance choice is implied.

The optional final `GtoDFWorkspace` constructor argument `panel_extent` reserves
at most `max_auxiliary_shell_width * min(panel_extent, nAO)^2` doubles for one
rectangular panel across all functions of an auxiliary shell. Zero disables
this cache. `ReadPanelInto` reuses it only for the same auxiliary shell, AO
starts and shape; larger panels use the uncached path. The key excludes output
strides because the cached values are logical, normalized real integrals.
It is safe across calls because the source owns an immutable environment.
The cache is published only after a complete fill. Memory is included in
`Bytes()`/`PreparationBytes()` and reserved before execution, with no full3c
materialization. Call order determines whether this saves integral work.

For a square `ReadPanelInto` request with identical AO intervals, the real
Coulomb provider evaluates each off-diagonal shell pair once and completes its
transpose. Same-shell blocks are written in full. This follows from the two
identical real primary AO spaces and the Coulomb operator; it does not authorize
symmetric or Hermitian compression of complex MO factors. Different intervals
or rectangular panels retain the full ordered-shell traversal.

During DF preparation, repeated occurrences of an identical radial shell reuse
its already-normalized coefficients. A temporary, explicitly budgeted table
matches the shell object and exponent/coefficient storage within that single
construction; it is discarded before execution. All input identity validation
still runs. This does not cache caller-owned numerical data across separate
constructions or change the normalization formula.
