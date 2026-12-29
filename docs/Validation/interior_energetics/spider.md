# Validation: melting curves and layer viscosity in SPIDER

## What this page checks

In runs with [SPIDER](../../Explanations/model.md#interior-energetics-aragog-spider-boundary), the melting curves set where the mantle starts to freeze, and the viscosity of the mantle layers tells Obliqua and LovePy where the tides deposit heat. This page checks 2 calculations of PROTEUS for these runs (`src/proteus/interior_energetics/spider.py`):

- **The pressure limit of the melting curves.** SPIDER looks up the solidus (where the mantle starts to melt) and the liquidus (where it is fully molten) at every depth. PROTEUS must stop a run whose mantle reaches the [pressure at which the liquidus arrives at the highest entropy of the melt table](../../Explanations/model.md#how-deep-the-melting-curves-reach-in-spider).
- **The viscosity of each mantle layer.** SPIDER writes the viscosity only at the edges between the layers, so PROTEUS applies the [viscosity law of SPIDER](../../Explanations/model.md#which-viscosity-do-the-tidal-modules-use) to each layer.

Validation means that a test compares the result with a known right answer within a stated tolerance. Here the right answers are the values of SPIDER itself and the published melting curves. Each case says why the check exists, what it tests, how we know the right answer and why it matters. A box "Test details" ends each case.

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

**How to read the plot.** The x axis is the pressure in both panels. A line is solid where PROTEUS accepts the curve and dotted where it refuses it. Lines are the lookup of PROTEUS and open symbols are the values from SPIDER, shown every 150 GPa. In the top panel, a line at zero means that PROTEUS gives SPIDER the published liquidus at the plotted pressures. The lines show a difference of up to $10^{-10}$ of the temperature (at most $1.5 \times 10^{-6}$ K) as zero. Such a difference comes from interpolation and rounding in PROTEUS, and the rounding can change from one computer to the next. The 2 Monteux curves leave zero where they become dotted. In the bottom panel, the heat capacity rises steeply after the same pressure, because the liquidus comes too close to the solidus. The panel ends at 100 kJ kg$^{-1}$ K$^{-1}$.

**Known limit.** The published `Wolf_Bower+2018` liquidus itself follows the edge of the melt table from 398 GPa on, so its error stays zero above the limit. PROTEUS refuses it there by the same rule, because its entropy is cut at the table end. The test does not cover the PALEOS tables.

??? info "Test details"
    - Reference 1: `EOSGetPhaseBoundary` and `EOSEval` of SPIDER 26.07.13 (commit `7c120115`), stored in `tests/validation/data/spider_melting_curves/spider_7c120115.csv`. The program `spider_curves.c` in the same folder prints them.
    - Reference 2: the solidus and liquidus files of each melting curve, temperature against pressure with a point at every 1 GPa, for the curves of Wolf & Bower (2018)[^cite-wolf2018] and Monteux et al. (2016)[^cite-monteux2016].
    - Last compared: 2026-12-28.
    - Tolerance: entropy and temperature against SPIDER to a relative $10^{-8}$. Solidus and liquidus against their files to 0.01 K, and the liquidus to 6 K in the last 1 GPa below the limit, where the table ends between 2 points of the file. These tolerances hold at the tested pressures, which lie on the points of the file or close to them. Between the points SPIDER interpolates the entropy and the file is linear in temperature, so the 2 differ by up to 1.4 K below 2 GPa and up to 1 K deeper, except in the last 1 GPa below the limit. The plotted liquidus lines have a point every 20 GPa from 0 to 980 GPa, at 470 and 610 GPa, and at the limit of the curve (398, 539 or 714 GPa). These pressures are points of the file, and below the limit the lines agree with it there to a relative $10^{-10}$.
    - Test id: `tests/interior_energetics/test_spider_melting_curves.py::test_spider_follows_a_melting_curve_until_the_melt_table_ends`
    - Command: `pytest tests/interior_energetics/test_spider_melting_curves.py --validation-plots` (slow tier; about 15 s when the tables are on disk)

## Viscosity of the layers against SPIDER

**Why this check exists.** A layer and its edge can have different phases. The lowest edge has the temperature of the core and can be liquid while the layer above it is frozen. With the edge value the frozen layer gets the viscosity of melt.

**What it tests.** PROTEUS reads three states of the [Earth-Moon tutorial](../../Tutorials/orbit_tides.md), with 60, 20 and 7 % of the mantle mass molten. In the run behind them SPIDER made the lowest layer too cold in its first long step. At 60 and 20 % melt this layer is frozen under a hot core; in the 7 % state it has 7 % melt. The viscosity that SPIDER gives this layer is still a valid reference, because the law uses only the entropy, the pressure and the melt fraction of the layer. PROTEUS reads the 60 % state a second time with other viscosity settings. For each state it calculates the viscosity of all 79 layers. Each value must agree with the layer viscosity of SPIDER to 0.002 in the decimal logarithm. The lowest edge must differ from its layer by more than 17 powers of ten, so the edge value fails the test.

**How we know the right answer.** We use SPIDER itself, with one added output field: the viscosity that SPIDER calculates at the centre of each layer.

PROTEUS interpolates the solidus and liquidus from the edges, and this causes the remaining difference. The tolerance of 0.002 holds for the four profiles of the test. For more states we evaluated the law twice: with the interpolated curves, and with the melting tables of SPIDER at the pressure of each layer. Over the 1,185 states of two runs of the tutorial with its default viscosity settings, the results differ by at most 0.033 in the decimal logarithm (8 %), in layers that have just frozen where the solidus curve bends. These two runs are not in the repository. In one of them PROTEUS also refused SPIDER states with an impossible entropy and repeated the step.

**Why it matters.** The tidal modules use the viscosity to separate solid from fluid layers and to calculate the heat in each. A frozen layer at the core that counts as fluid changes the tidal response of the whole planet.

![Viscosity of the mantle layers against pressure at 60 and 20 percent melt](../../assets/validation/spider_layer_viscosity.svg#only-light){ width="80%" }
![Viscosity of the mantle layers against pressure at 60 and 20 percent melt](../../assets/validation/spider_layer_viscosity_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The panels show the states with 60 and 20 % melt, without the 7 % state and the second set of settings. The x-axis is the decimal logarithm of the viscosity in Pa s. The y-axis is the pressure in GPa, with the core at the bottom. The line is the layer viscosity from PROTEUS; the circles are the layer values of SPIDER and the crosses its edge values, for every fourth node. A pass means that the circles lie on the line; the tolerance is too small to see. At the core the cross is at the viscosity of melt, 100 Pa s, and the layer is close to the solid, 10<sup>22</sup> Pa s.

**Known limit.** PROTEUS gives SPIDER one constant viscosity for the solid and one for the melt, and the law here has the same two constants. In a run with Obliqua or LovePy, PROTEUS also compares the law with SPIDER at every edge. The run stops with an error when the difference at an edge reaches 0.001 in the decimal logarithm, or when a layer gets no finite viscosity. With `interior_energetics.const_properties = true` each layer has the configured viscosity, and there is no such check.

SPIDER mixes the viscosities of solid and melt by the melt fraction (the blend). At the solidus and the liquidus it smooths the step from the blend to the pure phase, over a width in melt fraction (`spider.matprop_smooth_width`). The interpolated curves matter most where this step is large or sharp. On the same 1,185 states, a smoothing width of 0.001 in place of the default 0.01 raises the largest difference from 0.033 to 0.17, in a layer that has just frozen.

With `rfront_loc = 0.9` and `rfront_wid = 0.5` the blend is still far from the melt at the liquidus, so the step there is large. The results then differ by up to 0.38 in the decimal logarithm at the default smoothing width, and by up to 1.1 at 0.001, in layers that are only just liquid. The comparison at the edges does not detect this, because SPIDER writes the exact solidus and liquidus there. We did not run SPIDER with these settings.

??? info "Test details"
    - Reference: SPIDER `c9a3fd4301c7` with the additional output field `visc_s`; states in `tests/data/spider_layer_viscosity/states.json`. SPIDER 26.07.13 (commit `7c120115`), the version that PROTEUS installs, gives the same `visc_s` for these states to $2 \times 10^{-11}$ in the decimal logarithm.
    - Tolerance: 0.002 in log10 of the viscosity.
    - Test id: `tests/interior_energetics/test_spider.py::test_layer_viscosity_matches_the_layer_value_of_spider`
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_spider.py --validation-plots`
    - Last compared: 2026-12-28.

[^cite-wolf2018]: A. S. Wolf, D. J. Bower, *[An equation of state for high pressure-temperature liquids (RTpress) with application to MgSiO$_3$ melt](https://doi.org/10.1016/j.pepi.2018.02.004)*, Physics of the Earth and Planetary Interiors, 278, 59-74, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..278...59W/abstract).

[^cite-monteux2016]: J. Monteux, D. Andrault, H. Samuel, *[On the cooling of a deep terrestrial magma ocean](https://doi.org/10.1016/j.epsl.2016.05.010)*, Earth and Planetary Science Letters, 448, 140-149, 2016. [SciX](https://scixplorer.org/abs/2016E%26PSL.448..140M/abstract).
