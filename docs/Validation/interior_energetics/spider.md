# Validation: the melting curves in SPIDER

## What this page checks

This page checks up to which pressure [SPIDER](../../Explanations/model.md#how-deep-the-melting-curves-reach-in-spider) can use each melting curve. SPIDER needs the solidus (where the mantle starts to melt) and the liquidus (where it is fully molten) at every depth. It looks both up in tables that end at a highest entropy. Validation means here that SPIDER gives back the published curve at every pressure that PROTEUS accepts, and that PROTEUS refuses every pressure above. The case below says why the check exists, what it tests, how we know the right answer and why it matters. A box "Test details" ends the case.

## The liquidus is right until it reaches the end of the melt table

**Why this check exists.** Deep in a large planet the liquidus needs an entropy that the melt table does not hold. SPIDER then uses the last entropy of the table and gives no error, so its liquidus is too cold. PROTEUS must stop such a run. A wrong unit, or a swap of the 2 curves, would move the limit or remove it.

**What it tests.** The test makes the tables of a run for the curves `Wolf_Bower+2018`, `Monteux+600` and `Monteux-600`. At 117 pressures per curve from 0 to 990 GPa it checks 3 things:

- PROTEUS and SPIDER find the same entropy and the same temperature on both curves.
- PROTEUS accepts a pressure only below the limit in the table. The test tries the limit itself and the pressure 0.01 GPa below it.
- Below the limit, the liquidus temperature of SPIDER equals the published curve. The solidus equals it at every tested pressure.

| Melting curve | First refused pressure |
|---|---|
| `Wolf_Bower+2018` | 398 GPa |
| `Monteux+600` | 539 GPa |
| `Monteux-600` | 714 GPa |

**How we know the right answer.** There are 2 references. The first is SPIDER itself: a small program calls its C functions on the tables of the test, while PROTEUS does its own lookup in Python. The second is the file of each published curve, which gives temperature against pressure and does not use the entropy tables. The test does not compare the curves with experiments.

**Why it matters.** The liquidus sets the depth at which the magma ocean starts to freeze. It also sets the heat capacity of the partly molten mantle, and so how much heat the mantle releases as it freezes.

![Error of the liquidus temperature and heat capacity of the partly molten mantle against pressure](../../assets/validation/interior_energetics_spider_melting_curves.svg#only-light)
![Error of the liquidus temperature and heat capacity of the partly molten mantle against pressure](../../assets/validation/interior_energetics_spider_melting_curves_dark.svg#only-dark)

*Liquidus temperature of SPIDER minus the published curve (top), and heat capacity halfway between the solidus and the liquidus (bottom), for 3 melting curves.*

**How to read the plot.** The x axis is the pressure in both panels. A line is solid where PROTEUS accepts the curve and dotted where it refuses it. Lines are the lookup of PROTEUS and open symbols are the values from SPIDER, shown every 150 GPa. In the top panel, a line at zero means that SPIDER uses the published liquidus. The 2 Monteux curves leave zero where they become dotted. In the bottom panel, the heat capacity rises steeply after the same pressure, because the liquidus comes too close to the solidus. The panel ends at 100 kJ kg$^{-1}$ K$^{-1}$.

**Known limit.** The published `Wolf_Bower+2018` liquidus itself follows the edge of the melt table from 398 GPa on, so its error stays zero above the limit. PROTEUS refuses it there by the same rule, because its entropy is cut at the table end. The test does not cover the PALEOS tables.

??? info "Test details"
    - Reference 1: `EOSGetPhaseBoundary` and `EOSEval` of SPIDER 26.07.13 (commit `7c120115`), stored in `tests/validation/data/spider_melting_curves/spider_7c120115.csv`. The program `spider_curves.c` in the same folder prints them.
    - Reference 2: the solidus and liquidus files of each melting curve, temperature against pressure with a point at every 1 GPa, for the curves of Wolf & Bower (2018)[^cite-wolf2018] and Monteux et al. (2016)[^cite-monteux2016].
    - Last compared: 2026-12-28.
    - Tolerance: entropy and temperature against SPIDER to a relative $10^{-8}$. Solidus and liquidus against their files to 0.01 K, and the liquidus to 6 K in the last 1 GPa below the limit, where the table ends between 2 points of the file. These tolerances hold at the tested pressures, which lie on the points of the file or close to them. Between the points SPIDER interpolates the entropy and the file is linear in temperature, so the 2 differ by up to 1.4 K below 2 GPa and up to 1 K deeper, except in the last 1 GPa below the limit.
    - Test id: `tests/interior_energetics/test_spider_melting_curves.py::test_spider_follows_a_melting_curve_until_the_melt_table_ends`
    - Command: `pytest tests/interior_energetics/test_spider_melting_curves.py --validation-plots` (slow tier; about 15 s when the tables are on disk)

[^cite-wolf2018]: A. S. Wolf, D. J. Bower, *[An equation of state for high pressure-temperature liquids (RTpress) with application to MgSiO$_3$ melt](https://doi.org/10.1016/j.pepi.2018.02.004)*, Physics of the Earth and Planetary Interiors, 278, 59-74, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..278...59W/abstract).

[^cite-monteux2016]: J. Monteux, D. Andrault, H. Samuel, *[On the cooling of a deep terrestrial magma ocean](https://doi.org/10.1016/j.epsl.2016.05.010)*, Earth and Planetary Science Letters, 448, 140-149, 2016. [SciX](https://scixplorer.org/abs/2016E%26PSL.448..140M/abstract).
