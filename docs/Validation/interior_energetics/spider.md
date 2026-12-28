# Layer viscosity in SPIDER runs

## What this page checks

Obliqua and LovePy need the viscosity of each mantle layer to calculate where the tides deposit heat. A wrong viscosity puts this heat in the wrong layers. SPIDER writes the viscosity only at the edges between the layers, so PROTEUS applies the viscosity law of SPIDER to each layer (`src/proteus/interior_energetics/spider.py`). Validation means that a test compares the result with a known right answer, here the layer value of SPIDER itself, within a stated tolerance. The case below says why the check exists, what it tests, how we know the right answer and why it matters.

## Viscosity of the layers against SPIDER

**Why this check exists.** A layer and its edge can have different phases. The lowest edge has the temperature of the core and can be liquid while the layer above it is frozen. With the edge value the frozen layer gets the viscosity of melt.

**What it tests.** PROTEUS reads three states of the [Earth-Moon tutorial](../../Tutorials/orbit_tides.md), with 60, 20 and 7 % of the mantle mass molten. In the run behind them SPIDER made the lowest layer too cold in its first long step. At 60 and 20 % melt this layer is frozen under a hot core; in the 7 % state it has 7 % melt. The viscosity that SPIDER gives this layer is still a valid reference, because the law uses only the entropy, the pressure and the melt fraction of the layer. PROTEUS reads the 60 % state a second time with other viscosity settings. For each state it calculates the viscosity of all 79 layers. Each value must agree with the layer viscosity of SPIDER to 0.002 in the decimal logarithm. The lowest edge must differ from its layer by more than 17 powers of ten, so the edge value fails the test.

**How we know the right answer.** We use the version of SPIDER that PROTEUS calls, with one added output field: the viscosity that SPIDER calculates at the centre of each layer.

PROTEUS interpolates the solidus and liquidus from the edges, and this causes the remaining difference. The tolerance of 0.002 holds for the four profiles of the test. For more states we evaluated the law twice: with the interpolated curves, and with the melting tables of SPIDER at the pressure of each layer. Over the 1,185 states of two runs of the tutorial with its default viscosity settings, the results differ by at most 0.033 in the decimal logarithm (8 %), in layers that have just frozen where the solidus curve bends. These two runs are not in the repository. In one of them PROTEUS also refused SPIDER states with an impossible entropy and repeated the step.

**Why it matters.** The tidal modules use the viscosity to separate solid from fluid layers and to calculate the heat in each. A frozen layer at the core that counts as fluid changes the tidal response of the whole planet.

![Viscosity of the mantle layers against pressure at 60 and 20 percent melt](../../assets/validation/spider_layer_viscosity.svg#only-light){ width="80%" }
![Viscosity of the mantle layers against pressure at 60 and 20 percent melt](../../assets/validation/spider_layer_viscosity_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The panels show the states with 60 and 20 % melt, without the 7 % state and the second set of settings. The x-axis is the decimal logarithm of the viscosity in Pa s. The y-axis is the pressure in GPa, with the core at the bottom. The line is the layer viscosity from PROTEUS; the circles are the layer values of SPIDER and the crosses its edge values, for every fourth node. A pass means that the circles lie on the line; the tolerance is too small to see. At the core the cross is at the viscosity of melt, 100 Pa s, and the layer is close to the solid, 10<sup>22</sup> Pa s.

**Known limit.** PROTEUS gives SPIDER one constant viscosity for the solid and one for the melt, and the law here has the same two constants. In a run with Obliqua or LovePy, PROTEUS also compares the law with SPIDER at every edge. The run stops with an error when the difference at an edge reaches 0.001 in the decimal logarithm, or when a layer gets no finite viscosity. With `interior_energetics.const_properties = true` each layer has the configured viscosity, and there is no such check.

SPIDER mixes the viscosities of solid and melt by the melt fraction (the blend). At the solidus and the liquidus it smooths the step from the blend to the pure phase, over a width in melt fraction (`spider.matprop_smooth_width`). The interpolated curves matter most where this step is large or sharp. On the same 1,185 states, a smoothing width of 0.001 in place of the default 0.01 raises the largest difference from 0.033 to 0.17, in a layer that has just frozen.

With `rfront_loc = 0.9` and `rfront_wid = 0.5` the blend is still far from the melt at the liquidus, so the step there is large. The results then differ by up to 0.38 in the decimal logarithm at the default smoothing width, and by up to 1.1 at 0.001, in layers that are only just liquid. The comparison at the edges does not detect this, because SPIDER writes the exact solidus and liquidus there. We did not run SPIDER with these settings.

??? info "Test details"
    - Reference: SPIDER `c9a3fd4301c7` with the additional output field `visc_s`; states in `tests/data/spider_layer_viscosity/states.json`.
    - Tolerance: 0.002 in log10 of the viscosity.
    - Test id: `tests/interior_energetics/test_spider.py::test_layer_viscosity_matches_the_layer_value_of_spider`
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_spider.py --validation-plots`
    - Last compared: 2026-12-27.
