# zalmoxis.py Validation

## What this page checks

This page checks the liquidus that the `liquidus_super` initial condition of the Zalmoxis structure uses for a PALEOS mantle. The liquidus is the temperature above which a rock is fully molten at a given pressure. The `liquidus_super` mode starts the mantle on the coolest adiabat that is fully molten everywhere, with a margin of superheat above the liquidus. Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. If the liquidus is wrong, the initial temperature profile of the mantle is wrong. The page also checks the liquidus that Aragog reads from the entropy tables during the run, and that a run with the equilibrium melting curve reads this curve everywhere. Each case below says why the check exists, what it tests, how we know the right answer and why it matters. A box "Test details" ends each case.

## Source under test
`zalmoxis.melting_curves.paleos_liquidus`, the liquidus that the `liquidus_super` initial condition in `src/proteus/interior_struct/zalmoxis.py` uses for a PALEOS mantle, and `generate_spider_tables` in the same file, which writes the entropy tables with the setting `interior_struct.zalmoxis.liquidus_curve`. The last case also runs `check_melting_curve` in `src/proteus/interior_struct/melting_curve_check.py`, which stops a run with another melting curve.

## Reference-pinned tests

| Test ID | Reference | What is pinned |
|---|---|---|
| `test_liquidus_super_ic::TestPaleosLiquidusSourceOfTruth::test_paleos_liquidus_135gpa` | Fei et al. (2021)[^cite-fei2021], Nature Communications, 12, 876 | The MgSiO$_3$ liquidus that the `liquidus_super` IC solve uses, evaluated with `paleos_liquidus` at 135 GPa: `T_liq = 6000 * (135 / 140)^0.26 ~ 5943.5 K`, pinned to `abs=1.0` K. A drift in one fit constant (`6000`, `0.26`, `140` GPa reference) fails it. An exponent guard asserts that swapping `0.26` for `0.5` would land ~50 K low, well outside the tolerance. |
| `test_liquidus_curve_tables::test_aragog_reads_the_paleos_liquidus_with_the_exact_curve` | The PALEOS liquidus, the input of the tables | Melt temperature that Aragog reads at the liquidus for 10 Earth masses: within 5 K at 20000 pressures with `exact`, over 1000 K too hot at the highest pressure with `flat` |
| `test_mantle_melting_curve_tables::test_every_place_of_a_run_has_the_equilibrium_curve` | The equilibrium melting curve of Zalmoxis | Liquidus and solidus of each place that a run reads, at 20000 pressures up to 142 GPa: at most 0.01 K off for the functions and 5 K for the tables; tables of the published liquidus are up to 942 K away and stop the run |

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

## Liquidus that Aragog reads

**Why this check exists.** Aragog reads the liquidus as an entropy and takes the temperature of the melt from a table at this entropy. The entropy of the melt along the liquidus falls with pressure above about 145 GPa. The default setting, `liquidus_curve = "flat"`, holds the curve at its peak, because a falling curve can shorten the time step when the mantle starts to freeze. Deep in a large planet the melt temperature at this curve is then far above the liquidus. The setting `"exact"` follows the melt.

**What it tests.** PROTEUS writes the tables of a planet of 10 Earth masses with each setting. Aragog reads the entropy of the liquidus and then the temperature of the melt at that entropy, at 20000 pressures from 1 bar to 1699.9 GPa, just below the end of the tables. With `"exact"` the temperature must be the liquidus within 5 K at every pressure. With `"flat"` it must be more than 1000 K too hot at the highest pressure. The entropy of `"flat"` must not fall with pressure, apart from rounding. At the highest pressure the entropy of `"exact"` must be more than 100 J kg$^{-1}$ K$^{-1}$ below its peak. Both must lie above the entropy of the solidus.

**How we know the right answer.** The liquidus temperature is the input of the tables, a formula in pressure (the [case above](#mgsio3-liquidus-at-135-gpa) checks it at 1 pressure).

**Why it matters.** The liquidus sets when the magma ocean starts to freeze and how much heat it loses before that. With a liquidus that is too hot, the deep mantle of a large planet starts to freeze too early.

![Error of the melt temperature at the liquidus against pressure for both settings](../../assets/validation/interior_struct_liquidus_curve.svg#only-light){ width="80%" }
![Error of the melt temperature at the liquidus against pressure for both settings](../../assets/validation/interior_struct_liquidus_curve_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the pressure in GPa, the y-axis the magnitude of the temperature error in K, both on logarithmic scales. Each curve joins the largest errors in 100 equal parts of the logarithm of pressure, each at the middle of its part. Each colour is one setting. The grey line is the limit of 5 K. A pass means that the curve of `exact` stays below it. The curve of `flat` misses by tens of K near 3 GPa, where its fit cuts the bend of the liquidus, and rises to over 1000 K towards the highest pressure. The plot does not show the sign of the error, the error at the highest pressure alone or the entropies; the test checks these.

**Known limit.** The case checks the tables, not a run. It does not show how the setting changes the cooling time or the time step. The [Zalmoxis page](https://proteus-framework.org/Zalmoxis/Validation/equation_of_state.html#exact-liquidus-read-back-from-the-melt-table-for-6-planet-masses) shows the same error for 6 planet masses.

??? info "Test details"
    - Reference: the PALEOS liquidus.
    - Tolerance: 5 K at every pressure with `exact`; more than 1000 K at 1699.9 GPa with `flat`.
    - Test id: `tests/interior_struct/test_liquidus_curve_tables.py::test_aragog_reads_the_paleos_liquidus_with_the_exact_curve` (slow tier)
    - Command: `pytest -m reference_pinned tests/interior_struct/test_liquidus_curve_tables.py --validation-plots`

## One melting curve in the whole run

**Why this check exists.** With `interior_struct.zalmoxis.mantle_melting_curve = "equilibrium"` a run uses a liquidus that is up to 942 K colder than the published one. The structure solve, the melt model, the rheology and Aragog each get the curve in their own way. If one of them still read the published liquidus, the modules would disagree on the melt fraction, without an error message.

**What it tests.** The test writes the tables of a planet of 1 Earth mass with each curve, as a run does. It then reads the liquidus and the solidus from each place, at 20000 pressures from 1 bar to 142 GPa. The largest differences that the test allows are:

- 0.01 K for the functions of the structure, the melt model and the rheology.
- 5 K for the melt table at the entropy of the liquidus and for the solid table at the entropy of the solidus.
- 0.5 K for the pressure-temperature files of Aragog, at 5, 25, 60 and 135 GPa. These files have 125 pressures per factor of 10.

A run with the tables of the published liquidus must stop.

**How we know the right answer.** This is a consistency check. Every place must give back the function of Zalmoxis. The [Zalmoxis page](https://proteus-framework.org/Zalmoxis/Validation/mantle_melting_curve.html) checks this function against measured melting points and against the Gibbs energies of the tables.

**Why it matters.** The melt fraction sets the viscosity of the mantle, and with it the cooling of the planet.

![Distance of the liquidus and the solidus of the tables from the curve, against pressure](../../assets/validation/interior_struct_equilibrium_curve.svg#only-light){ width="80%" }
![Distance of the liquidus and the solidus of the tables from the curve, against pressure](../../assets/validation/interior_struct_equilibrium_curve_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the pressure in GPa, the y-axis the magnitude of the temperature difference in K, both on logarithmic scales. Each line joins the largest differences in 100 equal parts of the logarithm of pressure. Differences below 0.001 K are drawn at 0.001 K. The grey line is the limit of 5 K. A pass means that the lines of the liquidus and the solidus stay below it. Their peak at 21.64 GPa is the change of slope of the curve, which lies between 2 pressures of the tables. The line "tables of the published liquidus" is the liquidus of the tables that PROTEUS makes with the default curve: it is up to 942 K away.

**Known limit.** The case checks that all places have one curve, not that the curve is right. The height of the peak at 21.64 GPa depends on where the pressures of the tables lie around it, and so on the planet mass and on `lookup_nP`. The test `test_the_tables_of_10_earth_masses_pass_the_check` allows 5 K at 10 Earth masses.

??? info "Test details"
    - Reference: `equilibrium_liquidus` of Zalmoxis.
    - Tolerance: 0.01 K for the functions, 5 K for the tables, 0.5 K for the pressure-temperature files at 4 pressures.
    - Test id: `tests/interior_struct/test_mantle_melting_curve_tables.py::test_every_place_of_a_run_has_the_equilibrium_curve` (slow tier)
    - Command: `pytest -m reference_pinned tests/interior_struct/test_mantle_melting_curve_tables.py --validation-plots`

## Coverage

The `liquidus_super` mode solves for the coolest adiabat that is fully molten
everywhere with at least $\Delta T_\mathrm{super}$ of superheat above the
liquidus. For a PALEOS mantle the liquidus comes from the Zalmoxis
`melting_curves` fit: the Belonoshko et al. (2005)[^cite-belonoshko2005] branch below 2.55 GPa and the
Fei et al. (2021) branch above it. For a WolfBower2018 or RTPress100TPa mantle it
is the melting curve that `interior_struct.melting_dir` selects, from P-T files in
`FWL_DATA`; without `melting_dir` it is the same fit as for a PALEOS mantle.
With `mantle_melting_curve = "equilibrium"` it is the equilibrium curve of Zalmoxis. The slow test
`test_a_start_has_its_superheat_above_the_curve_of_the_run` in
`tests/interior_struct/test_mantle_melting_curve_tables.py` checks the superheat of a start above
the curve of the run.
Companion tests in `tests/interior_struct/test_liquidus_super_ic.py` check branch continuity at the 2.55 GPa
crossover and monotonicity of the liquidus across the magma-ocean pressure
range.

## Last verified
2026-12-26

[^cite-fei2021]: Y. Fei, C. T. Seagle, J. P. Townsend, C. A. McCoy, A. Boujibar, P. Driscoll, L. Shulenburger, M. D. Furnish, *[Melting and density of MgSiO$_3$ determined by shock compression of bridgmanite to 1254 GPa](https://doi.org/10.1038/s41467-021-21170-y)*, Nature Communications, 12, 876, 2021. [SciX](https://scixplorer.org/abs/2021NatCo..12..876F/abstract).

[^cite-belonoshko2005]: A. B. Belonoshko, N. V. Skorodumova, A. Rosengren, R. Ahuja, B. Johansson, L. Burakovsky, D. L. Preston, *[High-pressure melting of MgSiO$_3$](https://doi.org/10.1103/PhysRevLett.94.195701)*, Physical Review Letters, 94(19), 195701, 2005. [SciX](https://scixplorer.org/abs/2005PhRvL..94s5701B/abstract).
