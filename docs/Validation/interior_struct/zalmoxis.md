# zalmoxis.py Validation

## What this page checks

This page checks the liquidus that the `liquidus_super` initial condition of the Zalmoxis structure uses for a PALEOS mantle. The liquidus is the temperature above which a rock is fully molten at a given pressure. The `liquidus_super` mode starts the mantle on the coolest adiabat that is fully molten everywhere, with a margin of superheat above the liquidus. Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. If the liquidus is wrong, the initial temperature profile of the mantle is wrong. The case below says why the check exists, what it tests, how we know the right answer and why it matters. A box "Test details" ends the case.

## Source under test
`zalmoxis.melting_curves.paleos_liquidus`, the liquidus that the `liquidus_super` initial condition in `src/proteus/interior_struct/zalmoxis.py` uses for a PALEOS mantle.

## Reference-pinned tests

| Test ID | Reference | What is pinned |
|---|---|---|
| `test_liquidus_super_ic::TestPaleosLiquidusSourceOfTruth::test_paleos_liquidus_135gpa` | Fei et al. (2021)[^cite-fei2021], Nature Communications, 12, 876 | The MgSiO$_3$ liquidus that the `liquidus_super` IC solve uses, evaluated with `paleos_liquidus` at 135 GPa: `T_liq = 6000 * (135 / 140)^0.26 ~ 5943.5 K`, pinned to `abs=1.0` K. A drift in one fit constant (`6000`, `0.26`, `140` GPa reference) fails it. An exponent guard asserts that swapping `0.26` for `0.5` would land ~50 K low, well outside the tolerance. |

## MgSiO3 liquidus at 135 GPa

**Why this check exists.** The high-pressure liquidus is a power law with 3 fit constants. A drift in any of them, or a wrong exponent, moves the liquidus and with it the initial temperature profile, without an error message.

**What it tests.** The Fei et al. (2021) branch of the MgSiO$_3$ liquidus is $T_\mathrm{liq} = 6000\,(P / 140\ \mathrm{GPa})^{0.26}$ K. At 135 GPa this gives about 5943.5 K. The test evaluates `zalmoxis.melting_curves.paleos_liquidus` at 135 GPa and checks this value. It also checks that the result is positive, and that an exponent of 0.5 in place of 0.26, which gives about 5892 K, is more than 30 K away.

**How we know the right answer.** Fei et al. (2021), Nature Communications, 12, 876, give the fit and its constants; the value at 135 GPa follows by hand.

**Why it matters.** For a PALEOS mantle, the `liquidus_super` solve in `src/proteus/interior_struct/zalmoxis.py` takes its liquidus from `paleos_liquidus`, and so the initial temperature profile of the mantle.

**Known limit.** The test calls the Zalmoxis function directly. It does not run the `liquidus_super` solve of PROTEUS, and its single value at 135 GPa cannot see 2 drifts that cancel there, for example a larger prefactor together with a larger exponent.

![MgSiO3 liquidus temperature against pressure from 10 to 200 GPa](../../assets/validation/interior_struct_paleos_liquidus.svg#only-light){ width="80%" }
![MgSiO3 liquidus temperature against pressure from 10 to 200 GPa](../../assets/validation/interior_struct_paleos_liquidus_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the pressure and the y-axis the liquidus temperature of MgSiO$_3$. The line is `paleos_liquidus` (context), and the dashed line the same law with an exponent of 0.5, which the test rejects. The filled circle is the asserted code value at 135 GPa, and the hollow square the reference value of 5943.53 K. The test allows 1 K. That is too little to see at this scale. A pass means that the circle sits in the square, more than 30 K from the dashed line.

??? info "Test details"
    - Reference: Fei et al. (2021), Nature Communications, 12, 876.
    - Tolerance: absolute 1.0 K on 5943.53 K; more than 30 K from the exponent-0.5 value.
    - Test id: `tests/interior_struct/test_liquidus_super_ic.py::TestPaleosLiquidusSourceOfTruth::test_paleos_liquidus_135gpa`
    - Command: `pytest -m reference_pinned tests/interior_struct/test_liquidus_super_ic.py --validation-plots`

## Coverage

The `liquidus_super` mode solves for the coolest adiabat that is fully molten
everywhere with at least $\Delta T_\mathrm{super}$ of superheat above the
liquidus. For a PALEOS mantle the liquidus comes from the Zalmoxis
`melting_curves` fit: the Belonoshko et al. (2005)[^cite-belonoshko2005] branch below 2.55 GPa and the
Fei et al. (2021) branch above it. For a WolfBower2018 or RTPress100TPa mantle it
is the melting curve that `interior_struct.melting_dir` selects, from P-T files in
`FWL_DATA`; without `melting_dir` it is the same fit as for a PALEOS mantle.
Companion tests in the same file check branch continuity at the 2.55 GPa
crossover and monotonicity of the liquidus across the magma-ocean pressure
range.

## Last verified
2026-10-16

[^cite-fei2021]: Y. Fei, C. T. Seagle, J. P. Townsend, C. A. McCoy, A. Boujibar, P. Driscoll, L. Shulenburger, M. D. Furnish, *[Melting and density of MgSiO$_3$ determined by shock compression of bridgmanite to 1254 GPa](https://doi.org/10.1038/s41467-021-21170-y)*, Nature Communications, 12, 876, 2021. [SciX](https://scixplorer.org/abs/2021NatCo..12..876F/abstract).

[^cite-belonoshko2005]: A. B. Belonoshko, N. V. Skorodumova, A. Rosengren, R. Ahuja, B. Johansson, L. Burakovsky, D. L. Preston, *[High-pressure melting of MgSiO$_3$](https://doi.org/10.1103/PhysRevLett.94.195701)*, Physical Review Letters, 94(19), 195701, 2005. [SciX](https://scixplorer.org/abs/2005PhRvL..94s5701B/abstract).
