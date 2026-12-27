# Layer viscosity in SPIDER runs

## What this page checks

Obliqua and LovePy need the viscosity of each mantle layer to calculate where the tides deposit heat. A wrong viscosity puts this heat in the wrong layers. SPIDER writes the viscosity only at the edges between the layers, so PROTEUS applies the viscosity law of SPIDER to each layer (`src/proteus/interior_energetics/spider.py`). Validation means that a test compares the result with a known right answer, here the layer value of SPIDER itself, within a stated tolerance. The case below says why the check exists, what it tests, how we know the right answer and why it matters.

## Viscosity of the layers against SPIDER

**Why this check exists.** A layer and its edge can have different phases. The lowest edge has the temperature of the core and can be liquid while the layer above it is frozen. With the edge value the frozen layer gets the viscosity of melt.

**What it tests.** PROTEUS reads three states of the [Earth-Moon tutorial](../../Tutorials/orbit_tides.md), with 60, 20 and 7 % of the mantle mass molten, and the first state again with other viscosity settings. It calculates the viscosity of all 79 layers. Each value must agree with the layer viscosity of SPIDER to 0.002 in the decimal logarithm. The lowest edge must differ from its layer by more than 18 powers of ten, so the edge value fails the test.

**How we know the right answer.** We use the SPIDER version of PROTEUS with one added output field, the viscosity that SPIDER calculates at the centre of each layer. The remaining difference comes from the solidus and liquidus, which PROTEUS interpolates from the edges. Over the whole tutorial run it is at most 0.03 in the decimal logarithm (7 %), in layers that have just frozen where the solidus curve bends.

**Why it matters.** The tidal modules use the viscosity to separate solid from fluid layers and to calculate the heat in each. A frozen layer at the core that counts as fluid changes the tidal response of the whole planet.

![Viscosity of the mantle layers against pressure at 60 and 20 percent melt](../../assets/validation/spider_layer_viscosity.svg#only-light){ width="80%" }
![Viscosity of the mantle layers against pressure at 60 and 20 percent melt](../../assets/validation/spider_layer_viscosity_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The panels show 60 and 20 % melt; the test also checks 7 % and the other settings. The x-axis is the decimal logarithm of the viscosity in Pa s. The y-axis is the pressure in GPa, with the core at the bottom. The line is the layer viscosity from PROTEUS. The circles are the layer values of SPIDER and the crosses its edge values, for every fourth node. A pass means that the circles lie on the line. At the core the cross is at the viscosity of melt, 100 Pa s, and the layer is close to the solid, 10<sup>22</sup> Pa s.

**Known limit.** PROTEUS gives SPIDER a constant viscosity for the solid and one for the melt, and the law here has the same two constants. In runs with Obliqua or LovePy, PROTEUS also applies the law to the edges. It must give the edge values of SPIDER to 0.001 in the decimal logarithm at every edge, or the run stops with an error.

??? info "Test details"
    - Reference: SPIDER `c9a3fd4301c7` with the additional output field `visc_s`; states in `tests/data/spider_layer_viscosity/states.json`.
    - Tolerance: 0.002 in log10 of the viscosity.
    - Test id: `tests/interior_energetics/test_spider.py::test_layer_viscosity_matches_the_layer_value_of_spider`
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_spider.py --validation-plots`
    - Last compared: 2026-12-27.
