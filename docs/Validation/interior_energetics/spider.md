# Validation: the melting curves in SPIDER

## What this page checks

This page checks up to which pressure [SPIDER](../../Explanations/model.md#how-deep-the-melting-curves-reach-in-spider) can use each melting curve. SPIDER needs the solidus (where the mantle starts to melt) and the liquidus (where it is fully molten) at every depth. Validation means here that PROTEUS and SPIDER look up the same tables with separate codes, and that both must give the same answer. If the limit is wrong, a run of a large planet either starts with a negative heat capacity in its partly molten mantle, or stops although it is valid. The case below says why the check exists, what it tests, how we know the right answer and why it matters. A box "Test details" ends the case.

## The melting curves cross where the heat capacity of SPIDER turns negative

**Why this check exists.** PROTEUS stops a SPIDER run when the solidus and the liquidus cross on the mesh of the planet. It decides this from its own lookup of the tables. A wrong unit, a swap of the 2 curves or a check of the entropies alone would move the limit or remove it, and SPIDER would then start with a negative heat capacity.

**What it tests.** The test makes the tables of a run for the curves `Wolf_Bower+2018`, `Monteux+600` and `Monteux-600`. At 117 pressures per curve from 0 to 990 GPa it compares the entropy and the temperature on both curves with the values from SPIDER. It also compares the accepted pressures with the sign of the heat capacity that SPIDER computes halfway between the 2 entropies. The highest accepted pressure and the first refused one must be 0.01 GPa apart:

| Melting curve | Highest accepted | First refused |
|---|---|---|
| `Wolf_Bower+2018` | 474.05 GPa | 474.06 GPa |
| `Monteux+600` | 616.86 GPa | 616.87 GPa |
| `Monteux-600` | 862.07 GPa | 862.08 GPa |

**How we know the right answer.** The reference values come from the C functions of SPIDER that a run uses, called on the same tables. PROTEUS does its own lookup in Python, so the 2 codes share the tables but not the lookup. The comparison does not test the tables or the melting curves against experiments.

**Why it matters.** The limit decides which planets SPIDER can model with a given curve. Between the curves, the heat capacity sets how much heat the mantle releases as it freezes.

![Entropy and temperature gap between the liquidus and the solidus against pressure](../../assets/validation/interior_energetics_spider_melting_curves.svg#only-light)
![Entropy and temperature gap between the liquidus and the solidus against pressure](../../assets/validation/interior_energetics_spider_melting_curves_dark.svg#only-dark)

*Liquidus minus solidus in entropy (top) and in temperature (bottom) against pressure, for 3 melting curves.*

**How to read the plot.** The x axis is the pressure. The top panel shows the liquidus entropy minus the solidus entropy, the bottom panel the same difference in temperature. Lines are the lookup of PROTEUS and circles are the values from SPIDER; the test asserts the match at all 117 pressures, and the plot shows every 200 GPa. The melting curves cross where a line in the bottom panel passes through zero. The entropy difference stays positive there, so the entropies alone do not show the crossing.

**Known limit.** The test covers these 3 curves on the Wolf & Bower (2018)[^cite-wolf2018] tables. The PALEOS tables have no crossing up to 998 GPa, but this test does not include them.

??? info "Test details"
    - Reference: `EOSGetPhaseBoundary` and `EOSEval` of SPIDER 26.07.13 (commit `7c120115`), stored in `tests/validation/data/spider_melting_curves/spider_7c120115.csv`.
    - Last compared: 2026-12-27.
    - Tolerance: entropy and temperature to a relative $10^{-8}$; the same accepted and refused pressures; the limit on a grid of 0.01 GPa.
    - Test id: `tests/interior_energetics/test_spider_melting_curves.py::test_melting_curves_cross_where_the_heat_capacity_of_spider_turns_negative`
    - Command: `pytest tests/interior_energetics/test_spider_melting_curves.py --validation-plots` (slow tier; about 15 s when the tables are on disk)

[^cite-wolf2018]: A. S. Wolf, D. J. Bower, *[An equation of state for high pressure-temperature liquids (RTpress) with application to MgSiO$_3$ melt](https://doi.org/10.1016/j.pepi.2018.02.004)*, Physics of the Earth and Planetary Interiors, 278, 59-74, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..278...59W/abstract).
