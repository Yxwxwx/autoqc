# AVAS and Pipek–Mezey localization

Include `orbitals/prepared.hpp` to select an active space from a converged
RHF, ROHF, GHF, X2C or DHF reference and localize its orbitals. A label such
as `"N 2p"` selects the whole shell on every matching center.
Use `AtomicOrbitalTarget` to identify individual centers or components.
For a different reference basis, pass the target metric, target-to-working
overlap and working `AOFrame` explicitly. The caller supplies a symmetry-closed
target set, and AVAS checks the projected operator for the declared symmetry.
`AtomicTargets()` returns the actual matched labels and reference basis
identity when AutoQC builds the targets.

String literals such as `"Br 4p"` are parsed at compile time. For a
`constexpr` molecule specification, `static_assert(AVASLabel{"Br 4p"}.Count(spec) == 1);`
checks the number of matching centers. Use `std::string_view` for runtime input.
The orbital weights and the selected space depend on the converged SCF result.

```cpp
const auto selected = AVAS(hf, ref, {"N 2s", "N 2p"},
                           {.canonicalize = false});
const auto localized = SplitPM(selected);

const CASCI ci(hf, localized);
const MCSCF mc(hf, ref,
               MCSCFOrbitals{localized.ActiveOrbitals(),
                             localized.InactiveOrbitals()});
const auto result = mc.WithInitialOrbitals(localized).Run(ctx, States(0));
```

AVAS forms $B=S_{TB}C$ in each allowed occupied or virtual block and
selects eigenvalues of $B^† S_{TT}^+ B$ at or above the cutoff (default
0.2). The target metric rank cutoff is independent. ROHF keeps the singly
occupied subspace by default, equivalent to PySCF option 3.
`AVASOpenShell::kProjectTogether` uses the combined occupied projection of
option 2. A prepared frame holds the integer CAS electron count separately
from its density. For UHF, use the existing UNO path and the independent
`LocalizeOrbitalsInto` interface.

`SelectionWeights()` gives the AVAS-stage spectrum in source slots.
Canonicalization may change the orbitals attached to those slots.
`EnergyExpectations()` gives diagonal expectations of the reference orbital
energy operator in the current frame. `Rotation()` satisfies
$C_\mathrm{out}=C_\mathrm{ref}U$. Active indices define CAS site order.
`ncore` excludes closed orbitals from AVAS selection and counts them as
inactive. MCSCF freezing is specified separately.

`PM` localizes the active space together, subject to the frame symmetry.
`SplitPM` uses the current density diagonal to choose groups
$n\le l$, $l<n\le h$, and $n>h$, then holds the groups fixed. Its default
filling thresholds are 0.05 and 0.95, equivalent to 0.1 and 1.9 electrons
per spatial orbital. Use `SplitUnits::kOccupation` to set thresholds in
electrons. An explicit group list follows the active site order.
Mulliken populations use $(SE_A+E_AS)/2$ for an atomic AO mask $E_A$.
Löwdin populations use $S^{1/2}E_AS^{1/2}$.
`Localization()` reports the objective, sweep count, gradient norm,
unitarity defect and time-reversal defect.

The full density is stored as $\Gamma_{pq}=\langle a_q^† a_p\rangle$.
A rotation maps it to $U^†\Gamma U$, preserving $D=C\Gamma C^†$.
Spinor methods count individual spinors. For a certified Kramers frame,
AVAS preserves partner and multiplet slots. PM projects its gradient onto
the allowed tangent space. Pair-average filling determines splitting groups
without modifying the density. A split group must contain each relevant
partner and multiplet in full.

For DHF, `AVAS(mf, {"H 1s", "Br 4p"})` requires the latest SCF result to have converged.
The spinor labels include both $j$ blocks of the Br shell.
AutoQC projects the minimal atomic targets $T$ into the large-component
basis $L$ and constructs the seed $A=[S_{LL}^{+} S_{LT};0]$. With electronic
columns $E$ of the converged DHF reference, the target space is the span
of $E E^† S A$. The occupied and virtual weights determine the CAS size.
Inspect `Selection()` before interpreting energies or comparing geometries.

In the [HBr example](../examples/25_hbr_4c_nevpt2.cpp), the eight target
spinors give ten active spinors and eight active electrons. One pair of
directions has occupied and virtual weights of about 0.237 and 0.763.
Both pass the default 0.2 cutoff. For the same geometry and basis,
`AVAS(mf, {"H 1s", "Br 4p"}, {.threshold = 0.3})` excludes the weaker
occupied pair and selects six electrons in eight spinors.

For a user-defined seed, `NoPairProjectedAtomic` takes the full RKB layout and
projects it into the reference electronic space. The normalization uses
the complete four-component metric. This normalized electronic-space
target has a distinct projector identity and threshold meaning from
standard cross-basis AVAS. Negative-energy slots are excluded.

Preparation uses the molecule allocator and memory bound. The numerical
kernels run locally. In MPI, prepare on each participating rank before
calling a collective solver. A new active basis changes the integral and
active-space identity. Run a new DMRG solve for that basis or explicitly
transform a compatible MPS before reuse.

See [spatial and spinor AVAS and splitting](../examples/22_orbital_preparation.cpp),
the [explicit RKB target](../examples/23_orbital_preparation_rkb.cpp), and
[CASSCF, STP-CASSCF and DMRG-SCF from prepared orbitals](../examples/24_prepared_mcscf.cpp).

The spatial selection and spinor lift follow the published AVAS construction.
The splitting boundaries use the pyblock2 convention.
[AVAS paper](https://arxiv.org/abs/1701.07862) ·
[PySCF AVAS](https://pyscf.org/_modules/pyscf/mcscf/avas.html) ·
[Forte2 AVAS](https://github.com/evangelistalab/forte2/blob/c8881316d936a53e266f7b2f15f174fc4887c5de/forte2/orbitals/avas.py) ·
[pyblock2 splitting](https://github.com/block-hczhai/block2-preview/blob/master/pyblock2/_pyscf/mcscf/uno.py)
