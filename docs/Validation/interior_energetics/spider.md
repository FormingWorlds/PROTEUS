# Layer viscosity in SPIDER runs

## What this page checks

This page checks how `src/proteus/interior_energetics/spider.py` gives each mantle layer its viscosity. The tidal modules Obliqua and LovePy need one viscosity per layer. SPIDER writes it only at the edges between the layers. PROTEUS therefore applies the viscosity law of SPIDER to each layer. Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. If this part of the code is wrong, a tidal run heats the wrong layers. The case below says why the check exists, what it tests, how we know the right answer and why it matters.

## Viscosity of the layers against SPIDER

**Why this check exists.** A layer and its edge can have different phases. The lowest edge has the temperature of the core and can be liquid while the layer above it is frozen. With the edge value the frozen layer gets the viscosity of melt.

**What it tests.** Three states of the [Earth-Moon tutorial](../../Tutorials/orbit_tides.md), with 60, 20 and 7 % of the mantle mass molten. PROTEUS reads each state and calculates the viscosity of the 79 layers. Each value must agree with the layer viscosity of SPIDER to 0.002 in the decimal logarithm. The lowest edge must differ from its layer by more than 19 decades (powers of ten), so the edge value fails the test.

**How we know the right answer.** The reference comes from SPIDER itself. A copy of the SPIDER version that PROTEUS uses, with one added output field, writes the viscosity that its own routine calculates at the layer centres. The remaining difference comes from the solidus and liquidus, which PROTEUS interpolates from the edges.

**Why it matters.** The tidal modules use the viscosity to separate solid from fluid layers and to calculate the heat in each. A frozen layer at the core that counts as fluid changes the tidal response of the whole planet.

![Viscosity of the mantle layers against pressure at 60 and 20 percent melt](../../assets/validation/spider_layer_viscosity.svg#only-light){ width="80%" }
![Viscosity of the mantle layers against pressure at 60 and 20 percent melt](../../assets/validation/spider_layer_viscosity_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the decimal logarithm of the viscosity in Pa s. The y-axis is the pressure, with the core at the bottom. The line is the layer viscosity from PROTEUS. The circles are the layer values of SPIDER and the crosses its edge values, for every fourth node. A pass means that the circles lie on the line. At the core the cross is at the viscosity of melt, 100 Pa s, and the layer is close to that of the solid, 10<sup>22</sup> Pa s.

**Known limit.** The law has a constant viscosity for the solid and for the melt, as PROTEUS passes them to SPIDER. When a tidal module is active, the law must also give the edge values that SPIDER writes, to 0.001 in the decimal logarithm. A SPIDER version with another law stops the run with an error.

??? info "Test details"
    - Reference: SPIDER `c9a3fd4301c7` with the additional output field `visc_s`; states in `tests/validation/data/spider_layer_viscosity/states.json`.
    - Tolerance: 0.002 in log10 of the viscosity.
    - Test id: `tests/interior_energetics/test_spider.py::test_layer_viscosity_matches_the_layer_value_of_spider`
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_spider.py --validation-plots`
    - Last compared: 2026-12-27.
