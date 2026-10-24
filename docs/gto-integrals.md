# GTO backends and whole-molecule integrals

## Backends and whole-molecule planning

`AUTOQC_GTO_BACKEND=None|Libcint|Libint2|Libintx|Md` selects the default at
configuration time and exports `autoqc::kGtoBackend`. `None` retains explicit
backend requests for existing batch clients. Missing capabilities never select
another library. The current cluster configurations use Clang 21.1.8, C++23,
MKL 2025 LP64 and LLVM libomp, with one integral kernel per OpenMP worker.
MPI is not involved in assembling these local NDArrays.

| Provider | Cartesian S/T/V/ERI | Spherical S/T/V/ERI | Scalar spinor S/T/V/ERI | RKB/Gaunt/Breit |
| --- | --- | --- | --- | --- |
| libcint | Yes | Yes | Native | All listed kernels |
| Libint2 | Yes | Yes | Spherical integrals plus explicit spin projection | Unsupported |
| LibintX CPU | Unsupported by its pure-spherical CPU kernel | Yes | Spherical integrals plus explicit spin projection | Unsupported |
| `src/mdgint` | Yes | Yes | Native | Small-component Coulomb; LSLS/LSSL magnetic kernels |

`Md` builds the in-repository module, not the old installed mdgint archive.
Its GEMM calls directly use `utils/blas.hpp`; there is no legacy BLAS file or
adapter wrapper. Module-owned vectors/caches remain outside the autoqc allocator
and require explicit `GtoMemoryMode::kAllowExternal` admission. Libint2 and
LibintX also require this mode. libcint's official Breit convenience functions
allocate a temporary, so Breit requires it as well; the library is unmodified.
Known external payload, controlled worker backing and opaque internal memory
are reported separately. An execution limit is not a bound on opaque caches/RSS.

The AutoQC adapter is header-defined in `gto.hpp`, with its types and provider
bindings in `gto_types.hpp` and `gto_backend.hpp`. mdgint remains independently
compiled. `AUTOQC_MD_LIBRARY=/absolute/path/libmdgint.a` can reuse an archive
built with the same toolchain, ABI, MKL and declared `AUTOQC_MD_ISA`; its hash
enters the build identity. Without it, CMake builds the in-tree module.
Consumers link `autoqc::gto` so all translation units receive the same provider
and ABI definitions; mixing backend macros within one program is unsupported.

With `kAllowExternal`, libcint Coulomb plans create one `CINTOpt` using the
library's optimizer API and share it read-only across workers. The plan owns
its destruction; explicit materialization rebuilds an independent optimizer.
The libcint 6.x index, coefficient and pair-cache payload is admitted before
construction and reported as external packing bytes; allocator overhead remains
external. Immutable packing needed for materialization is allocator-owned plan
metadata. `kControlled` retains caller-buffer execution without the optimizer.

`GtoPlan` accepts either a whole molecule and output symmetry, or an explicit
list of shell tasks. Both use worker-local `GtoEngine` and the same integral
kernels. `Into` overwrites caller-owned local contiguous
row-major `NDArray` storage, creating explicit worker bindings before numerical
execution. `ExecutionContext` manages the node-local thread budget and MKL's
thread-local override; kernel calls do not change global threading state.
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
whole-molecule real Md Coulomb plan stores O(nshell^2) diagonal shell-pair
descriptors and generates at most 64 quartet descriptors per worker. Other
whole-molecule requests retain explicit task metadata. `Shape()` describes a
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

Additional operators follow the **unscaled PySCF kernel** conventions:

| GtoOperator | PySCF/libcint kernel |
| --- | --- |
| `kSmallOverlap` | `int1e_spsp_spinor` (= twice spinor kinetic) |
| `kSmallNuclear` | `int1e_spnucsp_spinor` |
| `kCoulombSSLL`, `kCoulombSSSS` | `int2e_spsp1_spinor`, `int2e_spsp1spsp2_spinor` |
| `kGauntLSLS/LSSL/SLLS/SLSL` | `int2e_ssp1ssp2/ssp1sps2/sps1ssp2/sps1sps2_spinor` |
| `kBreitLSLS/LSSL/SLLS/SLSL` | the same four suffixes with `int2e_breit_` |

Each S axis omits the RKB factor `1/(2c)`. Raw Gaunt omits the physical minus
sign; Breit includes its `-1/2` combination. These are integral kernels for a
subsequent 4C method, not a Dirac Hamiltonian/SCF implementation. mdgint currently
exports only LSLS/LSSL magnetic kernels and rejects the other two requests.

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

## Testing boundaries

`unit_test/mol/mole_test.cpp` checks analytic Gaussian identities, normalization/transform metrics,
real/complex batch output, s1/s4/s8 reconstruction, input invalidation, resource failures and
OpenMP worker isolation. External PySCF comparisons and performance drivers are separate
experiments under `tmp/`; they are not dependencies of GoogleTest or the public SDK.
Libint-family backends remain optional and are not required by the main libcint/mdgint path.
No production GTO AD API is provided; derivative integral kernels are a separate scientific feature.
