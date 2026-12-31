# MCSCF

Include `mcscf/mcscf.hpp` to optimize orbitals. Downstream MR methods can
include `mcscf/reference.hpp` for the accepted result, frame identity and
mixed one-body integrals. `mcscf/wmk_model.hpp` evaluates the orbital model
on the panels prepared by `mcscf/integrals.hpp`.

`WMK{}` selects the orbital strategy at compile time. The enum entry point
still accepts a runtime choice. In the fitted spinor path the first auxiliary
slab overwrites the response panels. Later slabs accumulate into those panels.
The leg permutation is fixed, while the active space and panel sizes depend
on the prepared reference and the remaining memory budget.

## Choosing the active solver

All three drivers use the same orbital optimizer and inherit the point group
and time-reversal policy of the HF binding. Pass a named prepared frame
(`active` below) or pass the SCF result and `MCSCFOrbitals` separately.
The scalar default uses spin-adapted CSFs on common RHF or ROHF orbitals.
For fixed spin projection, add `FixedSz{}`. Relativistic inputs select
the spinor basis from the two- or four-component HF model.

| Active space | CASSCF | STP-CASSCF | DMRG-SCF |
| --- | --- | --- | --- |
| SU(2) | `CASSCF(mf, active)` uses CSF Graph | `STPCASSCF(mf, active)` uses CSF expansion and STP | `DMRGSCF(mf, active, solver)` with Block2 SU2 |
| Fixed Sz | `CASSCF(mf, active, FixedSz{})` uses BinSim | `STPCASSCF(mf, active, FixedSz{})` | The same DMRG call with Block2 SZ |
| Spinors | `CASSCF(mf, active)` uses BinSim | `STPCASSCF(mf, active)` | The same DMRG call with complex Block2 SGF |

Rank count, active-space size and memory pressure never select STP or DMRG.
See [CI preparation](fcisolver.md#exact-solver-selection) for the underlying
actions. For DMRG supply a solver with a scratch directory and bond schedule.
Keep the HF binding, input frame or orbital lists, and solver alive through
the calculation. Use the execution context bound to the DMRG solver.

Compare exact CI actions at fixed orbitals in the same sector. Independent
orbital optimizations can reach different stationary points. In C₁ an
active orbital can exchange with an external orbital of a different parent
irrep. Bind the parent group on the HF reference to preserve the active
orbital count in each irrep during optimization.

For a full-valence N₂ comparison, use
`AVAS(mf, ref, {"N 2s", "N 2p"}, {.threshold = .3, .ncore = 2})`.
Check that both atoms contribute to CAS(10,8). The core exclusion applies
to selection only. When comparing WMK implementations, match the AVAS
reference functions and threshold, and check the initial CAS energy and
subspace overlaps. [AVAS](orbitals.md) also accepts an explicit target
metric and cross overlap. Individual orbitals can differ by phases and
rotations within degenerate spaces.

```cpp
auto mc = CASSCF(mf, active);
mc.Run(WMK{});
const auto pt = NEVPT2(mc).Run(FIC{});
```

For this [single-state call](../examples/25_hbr_4c_nevpt2.cpp), `Run`
retains the converged result for `NEVPT2(mc)`. Complete downstream
work before rerunning or destroying `mc`. With explicit targets, `Run`
returns an owning result. A [prepared orbital example](../examples/24_prepared_mcscf.cpp)
shows all three drivers.

```cpp
constexpr auto targets = States(0, 0).Weights(std::array{3., 1.});
const CASSCF mc(hf, reference, MCSCFOrbitals{active});
const auto result = mc.Run(context, targets, WMK{});
```

With `RequireTimeReversal`, every orbital partition must contain whole
Kramers pairs. The four-component driver preserves the positive-energy
projector of the reference in every trial. The four-component singles Fock
is validated in that electronic space, with zero entries on excluded rows
and columns.

The repeated label selects two roots of the same sector. Use
`Root(irrep, index, twice_spin)` to select a particular zero-based root or spin
sector. For scalar CSFs, `twice_spin` is 2S. For fixed Sz it sets
Nα − Nβ, with no S² constraint. Root indices across these two spaces
can therefore select different states. `States` uses equal physical-member
weights by default. A single
target requests state-specific optimization. For a doublet, the requested
weight applies equally to both physical members. An explicit zero weight
keeps the root in the report and root tracking with zero contribution to
the energy and orbital update. To optimize an odd-electron
state in a fixed spinor Hamiltonian prepared from an even reference, set
`MCSCFOptions::fixed_projector_electrons` to the total target electron count,
including closed spinors. Use the `ExecutionContext&` overload for a
collective calculation.

The lower-level `MCSCF` interface still accepts explicit solver bindings
and an optional target list at construction. This also preserves existing
inputs using `MCSCFSTP`, `MCSCFFCI` or `MCSCFDMRG`.

The scalar D₂h H₂ and two-component D₂h* H₂⁺ examples select WMK and
the default exact solver in C++. Run them with a libcint-enabled SDK.

```sh
autoqc run examples/10_mcscf_symmetry.cpp
autoqc run examples/11_mcscf_relativistic.cpp
```

To compare all three drivers on one orbital frame, build example 24
with the optional `dmrg` component.

```cmake
find_package(autoqc CONFIG REQUIRED COMPONENTS sdk dmrg)
add_executable(prepared examples/24_prepared_mcscf.cpp)
target_link_libraries(prepared PRIVATE autoqc::sdk autoqc::gto autoqc::dmrg)
```

Run `./prepared ./new-mps-scratch` with a fresh scratch directory.
Omitting the directory runs the two exact variants. For a collective
calculation see [the hybrid MPI example](../examples/15_mpi_hybrid.cpp).

Use `MCSCFFCI<Group, Antiunitary>` to apply Slater–Condon determinant
columns during the active eigensolve. The result records the requested
strategy in `active_backend` and the spin representation in `ci_basis`.
For fixed Sz and for hybrid CSF STP, the orbital gradient uses spin-free
densities from the same α/β determinant coefficients used for root homing.
The CSF Graph path keeps its native generator-based densities.
Direct FCI replicates one full fixed-electron determinant
vector on each rank, charged to the calculation's memory budget. The
projected output remains owner-local.

Default spinor CI removes the closed-shell energy constant before
diagonalization and restores it once in the reported root energies. This
reduces cancellation in the residual for heavy atoms. On one rank, C1
spinor sectors of at most 64 determinants can use the existing small
dense solve when workspace permits. It builds the matrix through the
selected action and checks the roots with a fresh application. Larger
sectors use Davidson.

`MCSCFOrbitals` lists active, inactive and frozen columns in that order in
the interface. Unlisted columns are external. Frozen and inactive columns
contribute to the closed density. Only inactive–active, inactive–external
and active–external rotations of equal irrep are optimized. With Kramers
restriction, all three blocks use the same partition rule and rotate both
partners together. The result owns the ordered occupied list, the final
orbitals and, for exact CI, the retained states.
Scalar CI coefficients are in the product of the two colexicographic active
determinant strings, with beta varying fastest. Spinor coefficients use the
colexicographic order of the minority occupation in the active FCI space.
For a multidimensional irrep the stored vector represents the selected
row. The optimization uses the physical density averaged over the rows.

The driver normal-orders the current mixed MO integrals and solves the
requested active sectors again at each trial using the CI layer's
`WithCISTPEigenstates`. CI and MCSCF use the same closed-orbital normal
ordering for their respective integral layouts. For an ordinary point group,
the active integrals obey the selection rules of the HF frame. Forbidden
entries within the AO-to-MO roundoff tolerance are set to exact zero before
sector preparation. Spinor sectors use the CI layer's canonical pair charges
and the same numerical check on forbidden entries.
For compact real spin-adapted direct FCI solves, Davidson can reuse
Slater–Condon columns from the current Hamiltonian and the owner-local CSF
expansion into determinant addresses and weights. Column storage covers only
the distinct determinants in those CSFs. CSFs sharing a determinant can
also reuse its image within one matrix–vector application. These buffers use
spare solver workspace and are released before publishing the states.
Each new Hamiltonian builds its own columns, and each new input vector
invalidates the determinant images. Once every column is cached, a large
enough owner-local image uses the execution context's OpenMP budget.
Each determinant retains its serial summation order, and workers write
distinct images. This adds no solver workspace. Tight budgets stream
the same terms.
For larger native two-component Coulomb frames, the mixed transform uses real
spherical AO pairs and the two spin components of the current complex MO
coefficients when the packed workspace fits. Each MPI rank transforms a
disjoint group of output rows. Constrained workspaces use the direct
spinor quartet transform. Both paths evaluate the same Coulomb operator.
For a fitted full Dirac–Coulomb Hamiltonian, the mixed transform uses
the MO pair factors `B_LL + (1/2c)² B_SS` with the frame's light speed.
WMK selects the electronic columns in their actual order. The gradient
can also require negative-energy columns. Omitting SSSS or including
Gaunt or Breit retains the term-by-term transform.

The fitted gradient uses disjoint auxiliary ranges. Each rank transforms
one occupied-by-all panel and selects the occupied pairs from it. Only the
normal-ordered active Hamiltonian and generalized Fock need a sum, with
the classical and one-electron terms on rank zero. The default mixed
frame remains complete. A caller requesting `MCSCFMixedScope::kAdditive`
must combine linear contributions before diagonalization or other nonlinear
operations. WMK instead gives each electronic row one owner. Across nodes
the two crossed panels reuse any leading occupied columns of the first
panel and recover the upper triangle with the corresponding conjugation.

In both two- and four-component electronic charts the contiguous exchange
panels can be contracted in their native order. A rank owning a ket
strip uses the same storage with strided views. No second copy of either
panel is needed. At the identity, a frozen spinor density that is exactly
antisymmetric in both pairs combines the two conjugated response terms.
The remaining term contracts strict pairs and restores the opposite sign
and zero diagonal. General densities keep all three response terms.
At the identity both the input direction and the sampled rows of the
tangent follow the chart generators. The spinor response cache
can keep just these rows and columns, with interleaved ket assignments
across ranks. It still needs the full gradient for the second differential
of the chart. Index storage and both response maps share one budget.
For an inactive determinant with a small active space, the response
density separates into sparse off-diagonal core terms and a dense block
of active pairs and core diagonals. The latter uses GEMM when its weights
and worker panels fit in the existing quartet workspace. Strict pairs
omit every diagonal. The sparse path remains available under the same
memory limit.

For fitted two-component Coulomb or full Dirac–Coulomb and a small active
space, WMK can retain `B[Q,p,q]` for one macroiteration. Single-state
C₁ BinSim fits transform the occupied columns `Uo` as `Uo† B` and
`Uo† B Uo`. Their contraction gives the free-ket derivative and a final
multiplication by `Uo` gives the full trial integral in the fitted model.
Other fits use the quadratic expansion in `D = U - I`, with half the
linear response in the energy and the full response in its derivative.
Both evaluate only the pairs needed for inactive traces and the active CI.
Each rank owns a ket strip. Its contribution to the full trial integral
is paired with its Hermitian adjoint before checking the real inactive
energy, since separate strips can carry imaginary parts. The cache is
discarded with the macro frame. If the cache, trial scratch or minimum
AH solve cannot fit on every rank, WMK uses its original mixed panels.

For complex fitted integrals on one node, the joint Gram contraction
omits the leading occupied orbitals on both free axes. The shared
`(pq|ij)` block already contains these entries. Pair exchange gives
`(pi|qj) = (qj|pi)` and `(pi|jq) = conj((qj|ip))`. The first gap in the
occupied list ends the prefix. MPI ranks divide the remaining rows.

`MCSCFWMKModel::Plan` sizes the mandatory model and index buffers.
`MCSCFWMKMicroPlan<Space>::Prepare` counts the AH workspace, secant history,
optional Hessian images and diagonal data. A complex vector can have twice
as many real directions as stored entries. The fit reserves room for the
smallest allowed QR solve before sizing optional panels. All ranks switch
LAPACK drivers together when a larger workspace does not fit.

It tracks each nondegenerate root by the many-electron overlap from
`C_old† S C_trial`. For spinors, occupied-block elimination followed by
the exterior action in the active determinant basis evaluates the overlap
using orbital matrices and CI vectors. In spatial sectors with equal
spin populations, the two strings share one overlap matrix. For 32 or
more strings per spin, WMK can construct it by applying the exterior
map to identity columns, reusing the projection buffers. Weak pivots
or insufficient scratch select direct determinant minors. A weak or duplicate match causes
step backtracking. An incomplete exact CI solve can retry with a wider,
bounded search space at the same residual tolerance. A trial that still
lacks converged roots is rejected.
Convergence uses both the physical energy change and the largest component
of the projected orbital gradient. Each root reports its residual and the
squared overlap used for homing.

Use `MCSCFMacroPlan<T, states>::Prepare` to size the persistent orbital
buffers and the known evaluation phases. The dimensions are the retained
orbital count, inactive plus active count, active count, independent
coordinates, physical singles and (only for a double group) real axes per
coordinate. For example, a spatial chart with 2 inactive, 2 active and
4 external orbitals has 20 independent rotations.

```cpp
constexpr auto plan = autoqc::MCSCFMacroPlan<double>::Prepare(
    {8, 4, 2, 20, 20}, autoqc::MCSCFAlgorithm::kSuperCI, true);
static_assert(plan.bytes <= plan.peak);
```

`bytes` covers the orbital vectors, mappings, singles and enabled mixing
history. `peak` adds the active densities, member densities and the minimum
scratch for the gradient and singles solve. CI, live trial frames, mixed
integrals, optional restart snapshots, WMK response panels and external
libraries have separate budgets. The last member's 2-RDM can be reused
after the CI solve. Mixing temporaries are available during evaluation,
while accepted histories and orbital frames remain live.

`MCSCFSuperCIWorkspace<T, perturbative>(m)` returns the minimum workspace
for a step with `m` singles. The solve selects a larger LAPACK work array
only when it fits. Eigenvectors and the intermediate product occupy the
same LAPACK storage at disjoint times.

Select `MCSCFAlgorithm::kSuperCI` or `kSuperCIPT` to use a singles model. Super-CI solves
the augmented effective-Fock problem in the supported singles metric.
Its default quasi-Newton acceleration uses at most six BFGS secants
from accepted macro iterates in the fixed reference MO frame. It starts
collecting history below a maximum orbital gradient of `1e-4 Eh`, set by
`MCSCFOptions::super_ci_qn_start_gradient`. It seeds
the inverse with a positive model that reproduces the current basic
Super-CI step on the orbital gradient. The projected correction is
bounded by half the basic step norm. The candidate must pass the same
energy and root criteria as the basic step. Invalid curvature or a rejected candidate discards the
secant history. Set `MCSCFOptions::super_ci_qn` to `false` to use only the
basic step. `MCSCFResult::qn_steps` counts accepted accelerated steps.

Super-CIPT solves the contracted Dyall equation in that metric. The Dyall
particle and hole terms use the commutator identity on each converged CI
root, which permits accumulation with its physical weight before solving
the common linear equation. Small metric eigenvalues are truncated in both
models. Super-CIPT also truncates small energy denominators and defaults to
DIIS. It fits orbital residuals in the fixed reference MO frame using a
real inner product and extrapolates the updated orbital frames. It
projects the extrapolated frame into the current symmetry chart, limits
the step norm and tries it only if it is downhill. In MPI runs, rank zero fits the
step and broadcasts the projected result. A rejected extrapolation clears
the history and retries the basic perturbative step. Six snapshots and
the associated scratch are charged to the MCSCF workspace budget. Set
`MCSCFOptions::super_cipt_diis` to `false` to use the basic step throughout.
`MCSCFResult::diis_extrapolations` counts accepted extrapolations.

Near convergence, all three strategies can run a fixed-CI orbital
restart with exact CI or DMRG. The window opens when the maximum physical
orbital-gradient component is above `gradient_tolerance` and at or below
`fixed_ci_restart_gradient`. The default upper bound is `1e-5 Eh`.
WMK with exact CI or two-component quaternion Kramers DMRG with
8–16 active spinors defaults to a coupled update throughout. Set a
positive `fixed_ci_restart_gradient` to enable its fixed-CI window.
In that window, the orbital model
reuses the accepted state-average 1-RDM and 2-RDM. The snapshot represents
fixed CI coefficients or a fixed MPS in the ordered active orbitals.
Orbital microsteps reuse these densities and skip CI solves, DMRG sweeps,
and RDM generation. The model accepts at most
`fixed_ci_restart_microsteps` steps (default `3`) with an orbital rotation
radius capped at `0.01`. For large orbital
charts the augmented Hessian subspace starts from the gradient and grows
along projected residuals, avoiding a Hessian action for every coordinate.
Large polynomial panels use the execution context's OpenMP budget.
On large singles charts, the prepared Super-CI or Super-CIPT step goes
first to avoid building the additional mixed integral panels. If it
fails the exact checks, the frozen snapshot is available for orbital
polishing before the remaining backtracks. The snapshot is discarded
before verifying the frozen-CI proposal with a fresh active-space solve.
For scalar exact CI and for the wide two-component quaternion sectors
described below using BinSim or STP, a Super-CI or Super-CIPT trial
may accept an energy rise
bounded by both the requested energy tolerance and 32 machine epsilons
times the magnitude of the accepted energy. This requires an exact CI
solve with root tracking and either a decrease of at least 20% in the
physical maximum gradient or a gradient within the requested tolerance.
Convergence still requires both original tolerances.

For real reduced orbital charts, `gradient_max` and `gradient_rms`
refer to physical energy derivatives in the normalized chart coordinates.
For example, project the socutils packed gradient onto those coordinates
and multiply by two to compare it with AutoQC. A same-frame comparison
also needs a converged CI vector residual `‖Hc − Ec‖` for every selected
root. Energy agreement alone is insufficient for this derivative check.

The proposed macro step is verified using the new orbital integrals,
a fresh solve of the target states, root tracking, and the physical
gradient. WMK requires at least a 20% decrease in the maximum gradient
and retries with coupled optimization in the same macroiteration if this
check fails. When a frozen-CI trial yields less than a 20% decrease, the
next frozen-CI phase waits until the gradient is at most half its value
before the trial. If the model cannot reproduce the accepted energy at
its origin, its step is rejected, or its workspace is unavailable,
the selected algorithm resumes from the accepted macro frame. DMRG
retains its site order and the interspace-only rotation chart. Set
`fixed_ci_restart_gradient` to zero to disable this path. Compare
`active_evaluations` across runs to count active-space evaluations.
`fixed_ci_model_evaluations` and `fixed_ci_microsteps` include model work
on proposals later rejected by the macro check. `fixed_ci_restarts`
counts proposals that pass that check. This follows the fixed-CI orbital
microiterations and macro refresh of the
[PySCF two-step driver](https://pyscf.org/_modules/pyscf/mcscf/mc2step.html).

`wall_seconds` and `cpu_seconds` cover `Run(context, ...)` on the calling
process, including optional checkpoint I/O. CPU time sums work across
threads in that process. `peak_scratch_bytes` is the high-water mark of
allocations through the method's scratch budget allocator. The reference,
retained orbital and CI buffers, and separately reserved workspaces have
their own accounting. `native_reservation_bytes` reports the estimated
Block2 stack and one native 2-RDM allocation admitted by that budget.
These fields are rank-local and describe the current invocation.

With HDF5 enabled, the driver can save an accepted frame to disk, including
when a run reaches its iteration limit. An explicit `ScratchSession` owns
the checkpoint directory and publishes each completed generation atomically.
Use a shared session for an MPI run. Exact CI results also support
`SaveMCSCFCheckpoint(session, result)` after the run.

```cpp
autoqc::ScratchPath path;
const autoqc::MCSCFCheckpointOutput output{session, path};
auto save = options;
save.checkpoint_output = &output;
const auto partial = mc.Run(context, targets, algorithm, save);
session.Finish(true);
auto resume = options;
resume.restart_checkpoint = path.View();
// For DMRG, start with a fresh solver or clear its live sectors.
const auto continued = mc.Run(context, targets, algorithm, resume);
```

Resume with the original SCF reference, orbital partition, integral backend,
and target weights. The checkpoint carries accepted AO coefficients, symmetry
and Kramers metadata, active site order, root diagnostics, and determinant
states or accepted native MPS. On restore the driver checks the reference
fingerprint and the allowed orbital rotations, reads the states for root
homing, and verifies the root energies against a fresh active solve.
CASSCF accepts earlier exact STP checkpoints for spin-adapted and spinor
references with the same determinant addresses and phases. The checkpoint
header distinguishes fixed Sz from fixed total spin even at identical
electron counts.
Iteration counts and accelerator history start fresh. DMRG uses bounded
transfer buffers and a temporary seekable file for its native serialization.
The MPS byte stream is inside the HDF5 generation and its digest is checked
before native restoration. The reader may use a different MPI rank count
with the same SCF reference and a compatible Block2 build. MPI runs use
shared MPS scratch.

AutoQC uses `D1[p,q] = ⟨q† p⟩` and
`D2[p,q,r,s] = ⟨r† s† q p⟩` in the active CI adapter. In chemists' notation
the two-electron contribution is `g[p,q,r,s] D2[q,s,p,r] / 2`, summed over
all indices. Spatial RDMs are summed over spin.
Before using the weighted density in a gradient or orbital model, the
driver checks `Tr(D1) = N` and
`sum_s D2[p,s,q,s] = (N - 1) D1[p,q]` for the active electron count.
The trace and elementwise defects use a relative tolerance of `1e-8`
with an absolute floor of `1e-8`. An invalid orbital trial follows the
same backtracking path as a failed root match.

The WMK-QN occupied-space phase optimizes inactive–active rotations with
exact integrals and a fresh active-space solve at each step. Scalar
orbitals and the two-component Coulomb transform can restrict this phase
to the occupied block, including frozen, inactive and active orbitals.
The external phase normally uses the second-order expansion in `T = U - I`
on a fixed macro frame.

Single-state C₁ CASSCF with CSF Graph or BinSim can instead retain all
terms available from the mixed integral panels. Write the occupied
columns of the trial rotation as `Uo = [I; W] A`, where `A` is the
occupied block. Expanding only in `W` through second order retains every
integral with at most two external indices. The occupied rotation is
applied to all orders. Differentiating with
`dW = (dUext - W dA) A⁻¹` gives the corresponding orbital gradient.
The model reuses trial scratch and solves for `W` without forming an
inverse. It falls back to the displacement expansion if the optional
panels do not fit, the electronic space exceeds 128 orbitals, the solve
fails, or `||W||²_F > 3`. The bound implies a minimum singular value of
at least 1/2 for accepted `A`. Available fitted spinor factors can also
retain terms with three and four external indices as described above.

For the lowest scalar C₁ root, these solvers try the joint fit first
with up to 32 orbitals, or up to 64 orbitals
and 16 occupied orbitals. This avoids a separate occupied refit. A
rejected step can still retry the exact occupied phase. Other scalar
single-state exact CI runs in C1 can start with the joint fit when the
external generalized Fock skew RMS is at most `0.006 Eh`, corresponding
to an orbital energy-derivative RMS of `0.012 Eh`. This applies to the first
macro with up to 32 orbitals, 129–256 rotation coordinates and a limit
of at least 12 microsteps. A rejected joint trial retries the exact
occupied-space step.

For an even-electron C₁ spinor BinSim ground state with at most 512
determinants, the occupied warm start takes at most two microsteps when
the joint fit can continue optimizing the same coordinates. A fallback
after rejection retains the requested microstep limit.
Multistate two-component exact CI with ordinary spinor coordinates tries
the joint fit first above 128 complex rotations when external rotations
are present. The two-leg integral expansion can predict an energy increase
even when the first augmented Hessian step predicts a decrease
`−g·s − s·Hs/2`. In that case the driver discards the fitted CI state and
tests the direction with exact integrals and a fresh CI solve. This proposal
does not count as an accepted microstep. A failed root match cannot produce
the proposal. The exact occupied step remains available if the joint
trial fails.
For two or three two-component levels using BinSim or STP in a quaternion
double group with time reversal, the joint fit starts above 256 real coordinates
when external rotations are present. Both rows of a rotation share the
same HF energy gap in the stationary-step preconditioner. Every proposed
step still passes the physical CI and root matching checks.
For fitted four-component C1 ground states with an even electron count,
WMK with BinSim or STP also checks the gradient when the energy difference is below
roundoff. Within ten times the gradient tolerance, a marginal step must
reach the tolerance or lower the largest gradient component by at least
20%. Any uphill allowance is capped at both the energy tolerance and
`128 ε |E|`. The final energy and maximum-gradient tests still apply.
The default rotation radius is 1.0 for two-component spinors and 1.2
for scalar and four-component references. Super-CI and Super-CIPT use
0.15. Set `MCSCFOptions::radius` to override the selected default.
Real integrals use two panel arrangements. For two-component spin-free
Coulomb in a spinor MO basis, a compact frame stores
`(ij|pq)` for one triangle of arbitrary `p,q`. Only pairs of two
external spinors need the two additional orders `(iv|jw)` and `(iv|wj)`,
with one triangle of external `v,w` for each. The electrons can be
exchanged. Reversing both within-pair orders conjugates the integral.
The occupied list may be reordered and the coefficients may be complex.
The transform tiles its first MO index to the available memory, shares a
half transform between the two ket orders, and owns independent AO or MO
rows per OpenMP worker. MPI ranks publish disjoint contiguous output slabs.
From 24 spherical AOs, the ranks also share the shell-quartet work that
builds the real AO pair matrix. Two-component WMK with exact CI can
retain this matrix across frames when it fits in one eighth of available
workspace. A failed frame admission releases it before retrying. The
physical transform puts three occupied indices first and uses pair
exchange to expose the free ket as a strided view.
In a verified Kramers frame with adjacent, complete pairs, the compact
and exchanged transforms share the first-index transform between partners.
Time reversal flips all four indices and conjugates the value with the
product of their partner signs. Incomplete selections use the full transform.
The multistate quaternion fit with BinSim or STP can retain real pair blocks
for a macro step when the panels satisfy the required row relations and fit the
workspace. It checks the rotation weights before using real GEMM and
otherwise contracts the complex panels directly.
When the occupied quartet fits in the Fock workspace, the packed active
transform also retains the differentiated panels until the new RDM is
available. This saves a second contraction for the gradient.
Dense shifts in a compact frame contract two fixed spectator indices at a
time with GEMM, with one triangular stream per spectator pair and ket order.
For `L`, the sum of the three single-leg changes, the active Hamiltonian
uses `G + L/2` before contracting the fourth change. When the Fock scratch
can hold the occupied quartet, the gradient reuses these terms as
`G + L = 2(G + L/2) − G`. Tighter budgets recompute the derivative.
For a fitted two-component frame without required time reversal, WMK
prefers the three full panels when they fit in a third of available
memory. This leaves room to prepare the density-dependent response maps.
The factor transform needs no AO half tensor.
The 4C panels are restricted to the fixed positive-energy projector.
For scalar frames with at least 24 basis functions, MCSCF can stage the real
AO pair matrix for one frame and use the packed AO-to-MO transform. The
pair matrix must fit within one quarter of the available phase workspace.
It is released before the frame is passed to the solver. If preparation
runs out of workspace, the same frame uses the streamed AO-to-MO path.
MPI ranks divide the shell and MO row work and share the resulting panels.
The mixed model can pack its two-electron panels and contract the quadratic
terms with GEMM, including during a frozen-CI restart. This is available
on full spinor panels with up to 128 electronic orbitals or a fitted
Coulomb interaction. Scalar frames are eligible up to 32 orbitals, up to
64 with at most 16 occupied orbitals, or with a fitted interaction. In 4C
the second half of the mixed buffer holds the temporary trial panel.
In 2C this panel uses a separate allocation of `n × occupied³` elements.
Panels and scratch share the MCSCF budget. The solver can release optional
buffers and retry with the direct transform.
Local real gradients and Hessian responses with contiguous panels stream
the occupied-leg shifts from the same panels and preserve the polynomial's
sum order.
For a scalar Hessian direction with at most two occupied-leg shifts,
the direct active 2-RDM contraction skips exact zero integrals when the
density is finite and contiguous.
For contiguous mixed outputs from an occupied-only model, the response
fills the free virtual ket blocks with zeros in contiguous runs.
For fitted spinor responses with more than 16 occupied orbitals and at
least half inactive, each ket visits the inactive determinant's allowed
columns and the full active density. No list of nonzeros or numerical
screening threshold is needed. Other densities use the dense product.
For mixed models with at least 64 electronic and eight active orbitals,
the generalized Fock contraction packs the active 2-RDM and mixed ERIs
for GEMM when the same budget admits its workspace. Workspace pressure
restores the direct contraction. With at least 65,536 mixed integrals,
OpenMP workers can build distinct Fock rows. Each worker keeps the
original order of the sums within its rows, including complex exchange.
The external WMK fit can also cache all Hessian basis images for
two-component Kramers charts with 129–256 real coordinates, 64–128
electronic orbitals, at least eight active orbitals, and at least eight
microsteps. This path is available to exact CI and DMRG when the
budget admits the pair panels. MPI ranks construct disjoint image
columns and reduce them once per fit.

When exact CI uses a collective solve with at least six active
orbitals and multiple independent target sectors, the driver can split
the ranks among sectors. All roots of a given irrep and spin sector stay
in the same eigensolve. Each subgroup leader contributes its densities
with the original physical weights. The parent context verifies every
sector before sharing the weighted densities, root reports, and CI
coefficients. Native DMRG runs on the communicator bound to its solver.
On one node with four single-threaded ranks, two scalar sectors with
six active orbitals and at most 512 determinants per target can use
one rank each for CI. The other ranks still take part in the parent
calculation. If an owner runs out of workspace, the driver discards
the tentative contributions and switches to the full subgroups.
For multistate WMK using BinSim or STP in a single ordinary spinor
sector of up to 16 modes,
two ranks with at least four outer workers each can solve on one owner,
then share the selected coefficients, root reports and densities. A
workspace failure clears the owner-local seeds and restores the distributed
solve. The same protocol applies to single-state C1 WMK with CSF Graph,
BinSim or STP for the lowest root, up to 512 spatial determinants or 64 ordinary
two-component determinants. For the lowest C₁ singlet, CSF Graph can
also use one owner through eight active orbitals. The largest such graph
has 1764 rows and uses one row worker. This avoids Davidson reductions
between ranks. The owner solves the small CI problem while
the parent ranks retain their orbital and integral work. This placement
does not change the target roots or occupations.

Across nodes, small scalar exact CI fits run on rank zero from the
replicated mixed panels and accepted CI vectors. This applies to at
most four target levels, 128 fit coordinates, and 512 determinants
per level in the alpha/beta product basis. For a single lowest root
in C1 with 257–1024 rotation coordinates and the same determinant limit,
rank zero also handles external fits while the maximum orbital gradient
exceeds 100 times its tolerance. Ranks share the resulting step, fit
status, and any diagonal needed for later refits. Larger model fits
near convergence use the full communicator.
A two-component C1 lowest-root exact CI model fit can use rank zero
on one or multiple nodes when the fit has at most 64 complex rotation
coordinates and the active space has at most 64 determinants.
Internal fits with compact spinor panels and at least 12 complex rotation
coordinates distribute their independent Hessian columns across ranks.
Fixed-CI fits use the full communicator in this spinor case.
For the lowest C1 spinor root with BinSim or STP, WMK assigns the CI solve to one
rank through 64 determinants on a single node and 1024 across nodes.
Two ranks on one node also use the 1024 limit for fitted spinor
ground states with even electron counts and 8–16 active spinors.
This avoids many short Davidson collectives. For 8–16 spinors above
the dense cutoff, the solver can reuse up to 16 MiB of excitation links
within its CI budget. Its page buffers cover at most the requested roots
and their tracking guards. Scalar exact CI with up to
four target levels uses the same physical solve across nodes if all
target sectors satisfy the compact-sector bounds below. On one node
with two ranks, Super-CI and Super-CIPT also use this path for the
lowest direct-FCI root in a compact sector with more than 512
unprojected determinants. All ranks form
the current physical integral frame and receive the verified CI report,
coefficients and RDMs before evaluating the orbital gradient and accepting
the trial.
A workspace failure in either owner-local solve retries with the full
communicator from the same accepted state. For the larger scalar
single-root case within ten times the gradient tolerance, an energy change
within roundoff
must also improve the physical maximum gradient by at least 20% or
bring it within tolerance.

For scalar exact CI, when the physical gradient passes and the
previous energy change still exceeds tolerance, WMK first rechecks
the same orbitals with the exact CI solver. The recheck remains a
physical macro iteration and uses the existing acceptance criteria.

Each model step re-solves the target CI states, computes their weighted
RDMs and pulls the gradient back through the finite rotation chart.
Mixed gradient and Hessian contractions traverse contiguous
integral rows directly for real spatial and complex spinor frames.
RKB uses the electronic index for every panel access. Shifts must stay
inside that space and the negative-energy rows of the full chart stay zero.
For real Coulomb panels, the fourth-leg response is the
transpose of the third-leg response in the last pair of indices, so
both can share the same contributions. The spinor path applies the bra
and opposite-panel conjugations before accumulating each term in polynomial
order.
With an OpenMP fit context and at least 32,768 elements in the mixed
response, workers take disjoint occupied rows. Workers share the prepared
input, and each row keeps its serial summation order with the same scratch.
For C1 lowest-root exact-CI external fits with eight to sixteen occupied
orbitals and up to 64 electronic columns, admitted mixed panels turn the
gradient and Hessian response contractions into GEMMs. The real Coulomb
route reuses the right-pair transpose. The complex route keeps the two
right legs distinct. Panels belong to the current orbital model and are
released first if workspace pressure requires a retry with streamed rows.
The spinor response also streams shifts with at most one nonzero row per
occupied column on average, where the dense multiply would do mostly
zero work.
Active model transforms reuse the real cross-pair block and apply the
orbital rotations as successive GEMMs when their intermediate fits the
same workspace. RKB fits and scalar fits with at most 16 occupied
orbitals can use these transforms with up to 128 electronic columns.
The unshifted term uses the compact index of
each occupied spinor, even when the selected columns are nonconsecutive.
For dense RKB shifts, the gradient and Hessian reuse the transposed
panels from the active transform. The second half of the full-chart
workspace holds one extra electronic leg during the multiply. The map
back to the full chart is applied only after the Fock contraction.

Fitted spinor WMK uses two different contraction domains. In the
orbital model, the products of `B[Q,p,i]` with `B[Q,q,j]` and with
its conjugate share the four real dot products. With at least 16 occupied
spinors, the opposite-pair workspace can hold a real Gram tile. Columns
in the occupied prefix already occur in `(pq|ij)`. The other columns
retain their explicit MO indices.

The physical normal-ordering and Fock step can evaluate just the required
entries of `(ib|jk)`. All i contribute for closed diagonals and active
pairs. Otherwise a closed k requires only i = k, and an active k requires
only active i. The b leg still spans the full chart. This path requires
at least 12 occupied spinors, at least as many closed as active spinors,
one auxiliary slab per rank and scratch for `(c + a²) o n` complex
numbers, with c closed, a active, o = c + a and n total columns.
It falls back to full blocks if the workspace is tight. General callers
continue to receive every integral by default.

The scalar lowest-root exact CI paths for all three
strategies can retain the immutable spherical AO Coulomb matrix for the
method's lifetime. This applies to 48–64 spherical AOs, at most 16
occupied orbitals, and a compact scalar CI sector. Iterative WMK also
allows 65–128 AOs. With at most 16 occupied orbitals, single-state C₁
WMK targeting the lowest root with CSF Graph or BinSim can reuse this
matrix across 24–128 AOs regardless of CI dimension.
The matrix must fit within one eighth of the remaining workspace on every
rank. For cached matrices above 64 AOs the real transform
uses 16-row panels. Putting the occupied pair first reduces the half
transform for the physical gradient and the Hessian. The initial
open-shell Hessian retains the original pair order because roundoff
can change root selection near degeneracies. Once trial orbitals are
available, the same exchange applies. Each rank publishes only the rows
it computed.

For a real common frame the WMK exchange pass already produces
`(pj|μν)` before its second half transform. If every occupied column has
a unique producer, WMK keeps the occupied rows in the unused space of
the direct output, before applying the Coulomb scale. The direct pass
reads `(ji|μν)` there to retain the occupied-first summation order.
Ranks combine these disjoint rows once. The final transpose overwrites
the buffer with the completed direct output. Different coefficient
frames, missing columns and insufficient space use independent half
transforms. The temporary block is budgeted. If scratch is unavailable,
the packed transform tries the original order. Fitted complex panels
retain their conjugation rules. Each rank checks a disjoint range of
their published rows for nonfinite values.

A scalar sector is compact with up to 512 alpha/beta determinants.
In a nontrivial point
group it also qualifies with up to 512 spin- and symmetry-adapted CSFs,
4,096 unprojected determinants and 16 occupied orbitals. The CSF count
uses the fixed occupations, spin and orbital irreps. The matrix
must fit within one eighth of available workspace. The driver charges
it to the method budget and releases it on mixed-frame workspace failure
before publishing any output.

For Super-CI and Super-CIPT, a matching in-core SCF response borrows this
same matrix to build the Fock from each current density. The J/K kernel
reads the canonical pair rows in place. Borrowing requires the same AO
frame and integral backend. Other responses use their regular preparation.
In wide two-component Kramers sectors using BinSim or STP and libcint
MCSCF integrals, Super-CI and Super-CIPT use the direct spin-free Coulomb response for
their effective Fock. This reuses the exact real-spherical J/K kernel
and avoids building a full complex AO ERI tensor at each trial. This
selection applies to the MCSCF response, while the reference calculation
retains its configured J/K strategy.
The driver checks Hermiticity and permutation symmetry in the real
active Hamiltonian and removes small roundoff defects before passing it to CI.
For the lowest scalar C₁ WMK root with CSF Graph, averaging the validated
one-body entries and eight equivalent Coulomb permutations also makes
pair folding exact. A fourfold orbit with distinct pair directions keeps
its directed channels. The projection applies to generated active integrals
only and does not relax the graph's equality check for external inputs.
The exact solvers seed later model steps from the last accepted owner-local Ritz
vectors, including guard roots. For the lowest scalar C₁ CASSCF root
the CI row order stays fixed across macrosteps. With up to ten active
orbitals for CSF Graph or eight for BinSim, the model and physical solves
can share these guesses when memory permits.
On one node, a fixed C₁ CSF sector can also reuse the expansion from
CSF rows to signed determinant components. The first pass counts terms,
the second records their indices and recoupling coefficients. This table
is limited to 1/64 of the remaining budget per rank. Each expansion uses
the current CI amplitudes. A different local row range bypasses the table.
The local row range and number of roots must match on
every participating rank. Only the initial vector is reused. The solver
recomputes its image and verifies the residual with the current Hamiltonian.
Other runs keep guesses within the model phase. An optional Ritz bank
can be discarded to retry a solve under memory pressure.

For a single lowest C₁ CASSCF root (scalar or even-electron spinor), the
unshifted WMK model may reuse the physical one- and two-body densities.
The orbital frame and revision must match and the model expectation
must reproduce the accepted energy. Rebasing, fixed-CI restart and a
new orbital trial invalidate this shortcut. The method retains the
existing density buffer only with sufficient headroom, releases it on
mixed-frame admission failure and recomputes the orbital gradient.

The augmented Hessian starts
with the fixed-density action and uses direct BFGS updates from relaxed CI
gradients. The lowest scalar C₁ CASSCF target uses
a matrix-free augmented Hessian with the analytic diagonal at the origin.
When the packed pairs and a response matrix fit, even a small valence
space can reuse the frozen-density response. Ranks apply the same
trial direction to disjoint ket rows and sum the orbital differential.
Other fits with 13–128 real rotation coordinates can use the complete
orbital subspace and reuse fixed-density Hessian products in that phase.
Native two-component exact CI fits use LAPACK divide-and-conquer for
complete augmented matrices of order 32 or larger when the workspace fits.
If preparation fails, all ranks retry with QR in the same orbital subspace.
At the origin of an ordinary orbital chart, each coordinate diagonal
uses only the two rotated generalized Fock elements and the chart curvature.
OpenMP workers evaluate independent real and imaginary directions within
each rank, followed by one MPI reduction when the ranks share the diagonal.
General trial vectors use the full Hessian action.
For a real quaternion coordinate, the two disjoint partner rotations
contribute separate chart curvatures. Each Fock derivative includes
both rotations, retaining the cross terms. The Hessian action at the
identity sums both row generators and projects the result back to one
real coordinate.
When a complete AH fit uses ordinary complex coordinates, its real and
imaginary axes are already orthonormal. The fit stores their Hessian images
and reads the projected matrix directly in that basis. Internal fits
can distribute the independent columns even with occupied-only panels.
On ordinary complex spinor charts, the zero-origin Hessian uses
the ordered pair generators and a reverse sweep for the chart curvature.
The sweep skips the trailing square beyond all occupied columns and
the smaller endpoint of every rotation. No seed column or rotation can
contribute within that square, even for a noncontiguous active space.
For packed C1 single-root fits, a frozen density can contract the three
shifted integral legs once. The two resulting linear maps act on the
rotation and its complex conjugate separately. Compact triangular panels
use these maps up to 128 spinors and 16 occupied spinors. Full panels can
also use them at larger sizes when the budget permits. Without a fit the
driver requires at least eight occupied spinors. Each rank reserves
`2 × local_kets × occupied² × spinors` complex values. Each freeze
rebuilds both maps, including after in-place density changes. When the
budget fits three more blocks of the same size, the model also keeps the
three integral legs in local ket order. The active transformation and
the frozen response share them within one orbital frame. With less memory
the driver packs the legs on demand or streams the full action.
Displaced origins keep the general chart differentiation.
Matrix-free fits with an analytic diagonal or above 128 real coordinates use it and
the current AH shift to precondition residual expansion. The real and
imaginary parts of a complex residual use their own diagonal entries.
The accepted AH image follows every scaling of the step, including
backtracking, and can supply the BFGS update without another Hessian
action. Replacing a history pair recomputes the image from the retained
history. A dependent
preconditioned vector retries with the original residual.
For packed spinors, ranks can partition the free ket of a common trial
direction and sum the resulting orbital differential before applying the
chart curvature. For a dense trial with room to retain the gradient terms,
the same partition produces additive active-space Hamiltonians. One owner
includes the constant and one-body terms, then all ranks combine the
active blocks before the CI solve and sum the gradient after it. Rank-local
coordinate probes remain independent.
In a compact scalar exact CI external fit with 129–256 coordinates and up
to 32 electronic orbitals, a displacement of at least one quarter of the
rotation radius after six model steps refreshes the base Hessian at the
current density and discards the old secants. This refresh uses the
existing prepared integral panels and is enabled for fits with a limit
of at least 12 model steps.
In wide scalar C1 single-root direct FCI fits, a full curvature history can
refresh its last pair once the model has moved at least a quarter of its
rotation radius. The Hessian image for the new pair uses the retained prefix.
These fits can use the owner-local model solve down to ten times the physical
gradient tolerance. Near a stationary point, the external model can accept a
gradient-reducing trial within a bounded energy rounding allowance. Physical
acceptance still uses exact integrals and the configured convergence checks.
The projected augmented Hessian scales its gradient coupling to fit the
remaining rotation radius. The divide-and-conquer path interpolates inside
the scale bracket and uses bisection when interpolation stalls. When the lowest
eigenvalues agree within roundoff, projecting the reference onto their
eigenspace selects a step independently of the basis returned by the eigensolver.
If the additional workspace prevents execution, the compact subspace
retries from the same accepted orbitals. A macro trial re-solves on exact
integrals before acceptance. Convergence checks the physical gradient and
the energy change over the accepted macro. If the gradient already meets
its tolerance, WMK can try a small downhill orbital rotation and re-solve
the exact CI problem. The trial must satisfy both convergence thresholds
and change the orbital rotation before it can count in `iterations`.
For the large multistate two-component joint fit, this last correction
divides each gradient component by `max(1, |εp − εq|)` using reference
orbital energies in hartrees. This limits stiff rotations without reducing
the entire step to the scale of the highest virtual orbital.
For compact single-level C1* Kramers exact fits, the final physical check
allows energy roundoff up to 128 machine epsilons times the total energy
magnitude, capped by the requested energy tolerance. The physical
gradient and exact CI checks still govern acceptance.
Compact lowest-root spatial point-group exact CI with 48–64 orbitals, at least
eight active orbitals and a complete external WMK chart uses the same bounded
roundoff rule near convergence. With the default 12-step fit budget, it tries
up to six external microsteps before one exact physical trial. A rejected
trial returns to the full fit and its occupied-frame refits.
For a single lowest root in a nontrivial scalar point group with this
orbital and active-space size, CSF Graph model solves first try the lowest
root alone. For a single lowest scalar C₁ target, CSF Graph and BinSim
try this in both model and physical trials that normally need two guard
roots. Spinor BinSim does the same for a single even-electron C₁ ground
state above the dense CI cutoff. This shortcut excludes odd-electron
spinors and state averages. The trial uses the root only when its
squared overlap with the accepted state exceeds 0.55. The remaining
orthogonal roots share at
most the remaining squared norm. Otherwise the solver restores the
search state and retries with the ordinary two guard roots. This saves
work on root tracking. It does not relax the CI residual tolerance.

For density-fitted spinor WMK with a single even-electron C₁ ground
state, 8–16 active spinors and a CI dimension above the dense cutoff,
one initial internal microstep anchors the state before fitting all rotations
together. Subsequent macrosteps retry the internal fit only if the joint
proposal fails. For a fitted even-electron C1 ground state near stationarity,
the dense CI path also tries all rotations together first. The internal
energy gain alone can fall below roundoff. A rejected joint step retains
the internal fallback and the same energy and gradient tests. A truncated
fit can use 24 real directions to resolve both quadratures of a spinor
rotation. If workspace is tight it retries with the usual 12.

For an odd number of electrons, an equal-weight average of the two
lowest C1 roots using BinSim or STP with 8–16 active spinors can use
the fitted two- or four-component response. At up to 64 determinants a local
solve can diagonalize the sector and check the roots by a fresh action.
In this range the fits stay separate and can use the wider subspace.
If the initial microgradient norm is below 0.01, a full BFGS history
can replace its last correction while retaining the first five.
Once the energy change
is at roundoff, a trial can make progress by reducing the gradient
by more than 0.1%. Final acceptance still requires the specified
energy and maximum-gradient tolerances. Root homing still checks
the entire target space. If a degeneracy spans more than two states,
select the complete multiplet.

Spatial root homing uses the same exterior overlap on both spin axes
when the active alpha and beta occupations have the same size. Larger
single-rank determinant solves factor the closed block once and form the
remaining minors in the active Schur complement. Small closed pivots or
insufficient optional workspace select the full-determinant calculation.
On one node with two ranks and two threads per rank, compact CSF Graph
uses rank zero for the exact CI solve and shares the verified roots and
density matrices. Every rank still checks the physical trial. If the
rank-zero solve runs out of workspace, the solve retries on all ranks.
For wider two-component quaternion fits with a small odd CAS and two or
three low levels, the first stationary WMK trial with BinSim or STP scales
its gradient step by
the reference orbital energy span. It uses the same exact trial checks and
backtracking. On two ranks across nodes or four ranks with at most two
per node, all three algorithms can solve the exact physical CI on rank zero
from the replicated mixed panels. The same ownership applies on one node
with two ranks and two OpenMP threads per rank in outer-parallel mode.
WMK uses rank zero for its external model on these layouts. The owner shares
the verified levels, coefficients and weighted density matrices. Super-CI
receives the individual one-body densities and Super-CIPT receives the
active Hamiltonian for the Dyall block.
The physical integrals, gradient verification and macro acceptance use the
full communicator. Insufficient owner workspace retries collectively.
Across nodes, all three strategies can solve the exact physical scalar
exact CI on rank zero for up to four targets with compact CI sectors.
The current physical integrals are formed
collectively. Rank zero shares the verified roots, coefficients and
densities. Super-CIPT also receives the projected one- and two-electron
active integrals for its Dyall block. Workspace exhaustion retries on
the full communicator.
For compact C1* fits, the lowest target with at most 64 determinants can
use an owner-local orbital model on two or four ranks for exact CI.
For the same compact space across nodes and on the
two- and four-rank layouts within a node, rank zero solves the exact CI problem
on the current physical integrals and broadcasts the verified root and
completed Kramers densities. Workspace exhaustion retries collectively.
Integral evaluation and macro acceptance remain collective.
For the lowest Kramers doublet in a local C1* sector of at most 64
determinants, the exact solvers can form the current operator matrix and use
dense diagonalization. BinSim and STP apply the selected operator to the
identity. Direct FCI enumerates Slater–Condon columns in the sector's
determinant order. Each solver verifies the
roots against a fresh application of its operator and retains the root window
and Kramers closure checks. If the dense workspace is unavailable, the
selected solver uses its iterative path.
For a compact lowest odd Kramers doublet, the external WMK fit can rebuild
its fixed-density curvature once using the accepted microstep's CI densities.
It then regenerates the Hessian images and starts a new BFGS history. The
physical macro still reevaluates the integrals, CI roots and orbital gradient.
The result also reports internal and external model steps and solves,
Hessian actions, secant updates and the last predicted and actual energy
reductions.

An unconstrained matrix-free fit can stop its microiterations when the
gradient has dropped by a factor of 20 and is below the squared displacement.
On the first coupled step, a rejected trial keeps its direction for the
half step. After two rejections the same projected augmented Hessian can
be solved at a smaller radius, without recalculating its Hessian images.
Neither shortcut bypasses the physical macrostep or its convergence tests.

`MCSCFOptions::wmk_microsteps` limits accepted model steps per fit and
defaults to 12. Outside the compact joint-first case above, for scalar
exact CI with at most 32 orbitals, an external fit
well above convergence can pause after eight steps to refine its origin up
to twice. This also applies with up to 64 electronic and 16 occupied
orbitals. The fit limit must be at least 12
steps. The first refinement requires a trial displacement of at
least a quarter of the rotation radius. Each refinement rotates the
mixed panels within the occupied space (Kreplin, Knowles and Werner 2019,
Eq. 27) and starts a fresh quadratic fit. Its workspace is charged to the
same budget, and the final trial still has to pass the exact macro check.
For a single lowest scalar C₁ state with more than 256 rotation
coordinates, the driver limits each eligible fit to six microsteps and
tries at most two refinements. The driver retains the previous direction and
origin when a refinement fails to improve the predicted energy decrease.
The later fits can reuse the initial fit's diagonal for subspace
selection and preconditioning. The Hessian action still uses the
current model.
Single-root scalar C₁ exact CI fits with 48–64 orbitals use a default
radius of 1.4. An explicit `MCSCFOptions::radius` takes precedence.
With two ranks and two threads per rank on one node, eligible larger
fits use the existing rank-zero model fit and broadcast the trial.
Physical macro steps still solve and validate the current integrals.
Insufficient workspace, loss of the target root at the new origin, or
rejection of the trial returns to the fit in the accepted frame.
In a nontrivial scalar point group, compact exact CI fits targeting only
the lowest root of the requested irrep also use rank zero for the WMK
model when there are at most 128 rotation coordinates and the CI sector
is compact. All ranks still construct the mixed panels and verify the
physical macro. If rank zero runs out of workspace, the model retries on
the full communicator.

For the lowest root in a scalar symmetry sector with five to eight active
orbitals, CSF Graph can cache spin-adapted links within each solve. The
links encode the allowed transitions, and each new CI problem uses
the current integrals. With STP, a native 2C C1 root with eight to twelve
active spinors and at most 64 determinants can also retain determinant
links. Both caches have a 1 MiB limit per rank. Larger determinant
spaces with eight to sixteen active spinors, and native multiroot
problems, use up to 16 MiB of links per rank. The latter paths bound
the vector block size by the number of roots plus root-homing guards.
The cache uses the solver's existing workspace budget. A workspace
failure before publishing a solution or an unconverged Ritz window
retries with streamed links.
In a single-rank solve of that native spinor sector, BinSim and STP can
form a small matrix by applying the current operator to the identity.
The solver checks the roots and root-homing guards by applying the
operator again before publishing them. Insufficient workspace
or an unverified dense result falls back to the iterative solver. Both
coefficient banks and the LAPACK work buffers count against the solver budget.

With the optional `autoqc::dmrg` component, pass `MCSCFDMRG{solver}` to
use a caller-owned `DMRGSolver<>` in C1. Use `MCSCFDMRG<Group>{solver}`
for spatial symmetry. Scalar MCSCF selects total spin `2S` through SU(2).
For fixed-orbital CASCI in a `2M_S` sector, the SZ solver also provides
`SpinFreeRDMInto` for spin-summed density comparisons. Spinors use a complex
SGF solver and can bind a parent representation with
`MCSCFDMRG<Group, Antiunitary>{solver}`.
The solver, its scratch directories and its execution context must live
through `Run`. Pass each rank its own operator scratch path as the first
constructor argument and pass one writable path visible to all ranks as
`DMRGOptions::mps_directory`. For a single node, place both on
node-local storage. For multiple nodes, use node-local operator scratch
and a shared filesystem for the MPS path. A rank reopening an MPS file
after the writer closes it and the ranks synchronize must see the latest
contents. Create the shared directory before launching the solver and use
a unique path for each run.
If scratch is on a RAM-backed filesystem, include its use in the node or
job memory budget alongside the solver's memory. Keep persistent
checkpoints on durable storage.

Cross-node complex SGF behavior depends on the Block2 build and case.
With the tested installation, the six-state 2C fluorine calculation
converged across two nodes. Small 2C and 4C H₂ runs timed out in
native sweeps. The H₂ cases passed on a single node with two ranks.
For scalar D₂h H₂ with the tested Block2 build, native SU(2) reproduces
the dense energies on one node. In an independent Block2-only sweep
test across two nodes, the B₁u singlet develops a non-finite energy.

The caller can select an accepted MPS sector with
`dmrg_sector` from each root report. Within that sector `sector_root`
identifies a native root unless the report describes a Kramers pair in a
self-dual rank-one irrep. The two native rows are `2 * sector_root` and
`2 * sector_root + 1`. In a higher degeneracy, combine all rows of the
cluster to recover its projector. Determinant buffers are empty on
this path. Roots in one sector share a weighted MPS and distinct sectors
retain separate MPS generations. The solver owns those generations. Use
its accepted sectors and scratch files for live density access, or save the
accepted MPS with `MCSCFCheckpointOutput` for access after clearing the solver.
`MatchesAcceptedMPSVersion(context, result.native_mps_version)` checks that
the solver still has the result's accepted state. Checkpoint saving checks
this before opening a file. A physical commit or a solver clear invalidates
the prior live version. A rejected trial leaves it valid.

For scalar SU(2) or SZ, pass a `DMRGStateRoot` for each side of
`SpinFreeRDMInto` to read accepted states across sectors. For example, with
`bra` and `ket` taken from the same live MCSCF result:

```cpp
context.Require(solver.MatchesAcceptedMPSVersion(context, result.native_mps_version),
                autoqc::ArrayErrorCode::kLayout);
solver.SpinFreeRDMInto(autoqc::DMRGStateRoot{bra.dmrg_sector, bra.sector_root},
                       autoqc::DMRGStateRoot{ket.dmrg_sector, ket.sector_root},
                       one, two);
```

All ranks in the solver context participate and only the destination rank
supplies output. The two states must share the orbital frame, active site
order and projection. The call uses accepted MPSs during a trial. A
spin-forbidden transition returns zero. After checkpoint restoration, the
orbital-frame check is enabled by the physical solve that rebinds the MPS.

For SGF, pass two `DMRGStateRoot` values to `RawRDMInto<degree>`.
The output axes follow the written creation and annihilation operators.
These indices address native MPS rows. To obtain a parent-irrep or
Kramers property, contract the required native rows with the corresponding
symmetry transformation.

For exact RDM-based correlation, construct
`DMRGReference(solver, result)` with the accepted DMRG-SCF result and
keep the solver, result, context and MPS files live. See
[Native DMRG references](icmr.md#5-native-dmrg-references) for supported layouts,
MPI behavior and molecular examples.

DMRG keeps the active site order fixed and excludes active–active rotations
and natural-orbital canonicalization. WMK re-solves the MPS with exact
occupied-space integrals in its inactive–active phase. When rotations
involving external orbitals are available, the subsequent two-leg model
includes the coupling to the allowed inactive–active coordinates.
The default DMRG cap is `1e-16` on
block2's squared local Davidson residual. The default sweep energy check
is `1e-8` Eh. Warm physical trials use eight zero-noise sweeps at the
configured final bond dimension. WMK model trials use two sweeps, with
a third available for the lowest 2C C1 root with 8–16 active spinors.
This extra sweep is used when the last two sweep energies differ by at
least the minimum of `1e-10` Eh, `energy_tolerance` and
`dmrg_energy_accuracy`. The active energy is checked against the returned
RDMs. The report gives the sweep energy change, discarded weight, Davidson
threshold and bond dimension.
The orbital-overlap test gives a lower bound on physical root fidelity.
In the lowest-root C1 two-component model with at most eight active
spinors, a successful determinant expansion for root tracking can also
provide the trial MPS density on the owner rank. The density contraction
uses the same trial coefficients and existing RDM buffers. If the compact
contraction exceeds the workspace budget, the overlap remains valid and
the solver obtains both densities independently through the native MPS path.
For other native spinor model densities with at least two active electrons,
the owner obtains the 1-RDM by partially tracing the 2-RDM and dividing
by the active electron count minus one. Physical frames obtain both
densities independently. Each density still passes the active-energy
check against its current sweep result.

For one-dimensional spinor representations, the particle number fixes
the common spinor character. Relative signs define the block2 site
charges and uniquely select the requested parent sector. For odd-electron
quaternion double groups, the diagonal charge picks one row of a unique
parent doublet. The driver completes the partner density by the parent
row exchange and checks time-reversal consistency when required. The
parent irrep and working `dmrg_charge` are both available in the root
report.

For even-electron quaternion double groups, adjacent active sites must
be the two rows of each doublet. The diagonal working charge and the
sign of the lifted row exchange jointly specify the parent irrep.
The solver adds `lambda * (1 - sign * row_exchange)` in that working
charge, where `lambda` exceeds an integral-norm bound on the active
Hamiltonian without its scalar constant. The allowed parent sector
has zero shift, and the other parent sector lies above it. The MPO
adds at most eight channels per cut and preserves the native orbital
order. Before using an MPS density, the driver computes the wrong-parent
probability independently at the chosen bond dimension and reports it as
`dmrg_parent_leakage`. This verifies the parent irrep. The sweep energy,
discarded weight and RDM energy check still govern active-state accuracy.

Near-degenerate, equal-weight roots in the same sector are tracked as a
subspace. The report gives its dimension and a lower bound on the
smallest squared overlap between the old and proposed subspaces.
The exact solvers use determinant overlaps in the rotated orbital frames.
DMRG bounds the error between the MPS site overlap and the physical one.
For two-component WMK with up to 16 active spinors, large trial rotations
can use the physical overlap of the accepted and trial MPS. This covers
a single lowest C1 root and quaternion Kramers sectors with up to eight
native roots per sector. Rank zero
contracts their fixed-particle determinant coefficients through the
orbital overlap and broadcasts the root scores. The solver retains the
MPS representation for all sweeps and RDMs. The MCSCF budget preflights
the coefficient workspace and reserves additional Block2 memory for
the extraction. If the remaining budget cannot admit this path, the
solver uses the site-overlap bound.
For quaternion Kramers DMRG, the row-exchange and time-reversal density
check uses each equal-weight sector's ensemble density at the current
orbital frame. The check remains valid when a trial splits nearby roots.
A root with a distinct weight is checked individually.

For odd-electron exact CI in a self-dual rank-one irrep, a root
ordinal counts complete Kramers pairs. An isolated pair must agree in
energy and close under time reversal. For higher degeneracies, the
determinant-space projector defines a common Kramers basis independently
of the eigensolver's mixing within the cluster. The target must cover
the full cluster at equal weights. Selection with only part of the
cluster or unequal weights is ambiguous and is rejected. An additional
CI level marks the boundary when the solved spectrum is incomplete.
Root tracking uses the physical projector overlap. The reported energy
is the cluster mean and the density averages each representative and
its time reverse.

Odd-electron DMRG accepts isolated Kramers pairs and complete,
equal-weight higher degeneracies in the same self-dual rank-one irrep.
Supply adjacent Kramers partners in the active site order. The driver
checks the spectral boundary and contracts the time-reversal overlap
on the MPS chain, including the fermionic sign of a doubly occupied
pair. For a higher degeneracy it also checks the ordinary Gram matrix.
The squared time-reversal overlaps sum to the cluster dimension when
its projector is closed. Homing and the weighted density use this full
subspace. Isolated pairs use one native RDM and its time reverse.
Guard roots carry zero physical weight. The native MPS truncation
retains them at the smallest positive target weight so the driver can
resolve the spectral boundary.

Super-CI uses one Fock energy origin for a completely selected
same-irrep Kramers cluster. It is the trace of the projected Fock
operator divided by the cluster dimension. A rotation within that
cluster can give each member this same diagonal expectation. The
centered density term then depends only on the cluster projector.
