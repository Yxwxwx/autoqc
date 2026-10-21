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

`GtoTensorPlan` prepares an entire molecule using the existing `GtoPlan` and
worker-local `GtoEngine`. `Into` overwrites caller-owned local contiguous
row-major `NDArray` storage, creating explicit worker bindings before numerical
execution. `ExecutionContext` manages the node-local thread budget and MKL's
thread-local override; kernel calls do not change global threading state.

- `kS1`: a matrix `[nao,nao]` or chemists' tensor `[nao,nao,nao,nao]`.
- `kS4`: real Coulomb `[npair,npair]`.
- `kS8`: real Coulomb `[npair*(npair+1)/2]`.

Here `npair=nao*(nao+1)/2`, with triangular AO-pair order `i*(i+1)/2+j`, `i>=j`.
Real Coulomb computes unique shell quartets and restores permitted permutations.
Spinor and magnetic kernels use s1; PySCF's time-reversal-aware direct-SCF
`s4`/`s8` labels are not ordinary triangular packing of complex AO indices.
Invalid representation/symmetry, shape, aliasing and changed snapshots fail
before writes. An execution failure may leave partial output.

```cpp
GtoRequest request{kGtoBackend, GtoOperator::kCoulomb,
                   AoRepresentation::kSpherical};
request.memory_mode = GtoMemoryMode::kAllowExternal;
const GtoTensorPlan plan(request, mol.View(), GtoSymmetry::kS8, allocator);
auto allocation = Buffer<double>::Create(allocator, ArrayProduct(plan.Shape()));
if (!allocation) { throw std::bad_alloc(); }
auto values = std::move(allocation).Value();
const NDArray<double, 1> eri(values.Span(), {plan.Shape()[0]});
plan.Into(mol.View(), eri.AsDynamic(), allocator, context);
// values owns the memory; eri is only a view.
```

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
