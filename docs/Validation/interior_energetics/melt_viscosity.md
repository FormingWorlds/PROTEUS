# Validation: the melt viscosity in the coupled planet

## What this page checks

This page checks how PROTEUS uses the viscosity of the melt in the surface layer of a magma ocean. The option `interior_energetics.melt_viscosity` sets the viscosity to a constant or to [a law in temperature and pressure](../../Explanations/model.md#the-viscosity-of-the-melt). Validation means here that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. If this part were wrong, the surface would have the wrong temperature, and the planet would lose heat at the wrong rate. The law itself is checked in Aragog, against laboratory data and simulations: see its page [The viscosity of the melt](https://proteus-framework.org/aragog/Validation/melt_viscosity.html). Each case below says why the check exists, what it tests, how we know the right answer and why it matters. A box "Test details" ends the case.

## Source under test

`src/proteus/utils/melt_viscosity.py` (`melt_viscosity`), `src/proteus/atmos_clim/surface_skin.py` (`update_surface_skin`)

## Surface layer over MgSiO3 melt

**Why this check exists.** The [surface layer](../../Explanations/surface_layer.md) must take the law at the magma temperature. The melt at the cold surface is stiffer, so a layer that used the surface temperature would be too thick, and it would look plausible.

**What it tests.** The test calls the step of a run that sets the layer thickness, at magma temperatures of 2000, 2500 and 3000 K and heat losses of 10$^4$ and 10$^5$ W m$^{-2}$, with a gravity of 10 m s$^{-2}$. It asserts these results:

- the 6 thicknesses with the law equal the table below;
- with a constant of 0.1 Pa s the layer is 4.9205 mm thick at 10$^5$ W m$^{-2}$;
- against this constant case, each of the 6 thicknesses goes with the viscosity to the power 1/4 and with the heat loss to the power -1/4;
- the viscosity at the surface temperature, or at the middle of the layer, would give a layer that is more than 5 % thicker at 2000 K and 10$^5$ W m$^{-2}$.

| Magma temperature | Layer at 10$^4$ W m$^{-2}$ | Layer at 10$^5$ W m$^{-2}$ |
|---|---|---|
| 2000 K | 10.125 mm | 5.6934 mm |
| 2500 K | 5.9344 mm | 3.3372 mm |
| 3000 K | 4.5434 mm | 2.5550 mm |

**How we know the right answer.** The table comes from a separate calculation with 2 formulas: the flux law of Solomatov (2015)[^cite-solomatov2015], Eqs. 19 and 20, and the law of the melt viscosity as its page gives it. It shares no code with PROTEUS or Aragog.

**Why it matters.** The thickness sets how much colder than the magma the surface is, and so how much heat the planet loses.

![Layer thickness against magma temperature at 2 heat losses, for the law and for 2 constants](../../assets/validation/atmos_clim_surface_layer_melt_viscosity.svg#only-light){ width="80%" }
![Layer thickness against magma temperature at 2 heat losses, for the law and for 2 constants](../../assets/validation/atmos_clim_surface_layer_melt_viscosity_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the magma temperature in K and the y-axis the thickness in mm on a log scale. Each colour is 1 heat loss. The solid lines are the code with the law, and the points are the separate calculation. A pass means that the points lie on the solid lines; the tolerance is far too small to see. The dotted lines are the code with a constant viscosity: 100 Pa s, the default, is the upper one of each colour, and 0.1 Pa s the lower one. They are flat because a constant does not know the temperature. The test checks the lower one at 10$^5$ W m$^{-2}$; the others are there for comparison.

??? info "Test details"
    - Inputs: surface pressure 0, conductivity 2 W m$^{-1}$ K$^{-1}$, gravity 10 m s$^{-2}$.
    - Reference: Solomatov (2015), Eqs. 19 and 20, with the formula of the [melt viscosity](https://proteus-framework.org/aragog/Explanations/melt_viscosity.html#the-law).
    - Tolerance: relative 1e-4 on each thickness, the digits of the table in the test; relative 1e-10 on the power 1/4.
    - Test id: `tests/atmos_clim/test_surface_skin.py::test_the_layer_over_mgsio3_melt_has_the_calculated_thickness`
    - Command: `pytest -m reference_pinned tests/atmos_clim/test_surface_skin.py --validation-plots`

Last verified: 2026-12-26

[^cite-solomatov2015]: V. Solomatov, *[Magma Oceans and Primordial Mantle Differentiation](https://doi.org/10.1016/B978-0-444-53802-4.00155-X)*, Treatise on Geophysics (Second Edition), 9, 81-104, 2015.
