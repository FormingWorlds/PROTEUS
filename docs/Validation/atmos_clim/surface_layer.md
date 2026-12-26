# Surface layer from convection

## What this page checks

With `atmos_clim.surface_d = "convection"`, PROTEUS derives the thickness of the thin conductive layer on top of the magma ocean from its heat loss ([how it works](../../Explanations/surface_layer.md)). Validation means here that we run this code on cases where another source gives the right answer: a closed formula, 7 cooling curves from 2 papers, and a published fit for a bare surface. If this part were wrong, a run would have the wrong surface temperature and heat loss, and the planet would cool at the wrong speed. Each case below says why the check exists, what it tests, how we know the right answer and why it matters, and then shows the plot.

## Source under test

`src/proteus/atmos_clim/surface_skin.py` (`convective_layer_thickness`, `update_surface_skin` and `assert_skin_carries_flux`)

The layer over a melt whose viscosity follows its temperature is on the page [Melt viscosity in the coupled planet](../interior_energetics/melt_viscosity.md).

## Layer thickness against the heat flux law

**Why this check exists.** The inputs of the law have powers from 1/4 to 3/4. A wrong power, a flux in cgs units or a kinematic in place of a dynamic viscosity gives a layer of a few millimetres that looks plausible and is wrong.

**What it tests.** The test calculates the thickness $d$ at 24 states: a heat loss $F$ of 10$^3$, 10$^4$, 10$^5$ and 10$^6$ W m$^{-2}$, a melt viscosity of 0.01, 0.1 and 100 Pa s, and a gravity of 10 and 23 m s$^{-2}$. The expected $d$ is the thickness of a layer that conducts exactly the convective flux.

**How we know the right answer.** Solomatov (2015)[^cite-solomatov2015] gives the convective flux $F = 0.089\,k\,\Delta T/D\,\mathrm{Ra}^{1/3}$ (Eqs. 19 and 20), with the conductivity $k$, the temperature drop $\Delta T$, the depth $D$ of the melt and the Rayleigh number Ra. The test solves this equation for $\Delta T$ with a root search, at depths of 1 m, 1 km and 3000 km, and takes $d = k\,\Delta T/F$. It uses its own copy of the melt density, heat capacity and expansivity, so a changed constant in the code fails too. Seven wrong forms of the law miss the result by more than 15 %.

**Why it matters.** The temperature drop from the magma to the surface is proportional to $d$.

![Layer thickness against heat loss for 3 melt viscosities, code and solved flux law](../../assets/validation/atmos_clim_surface_layer_closed_form.svg#only-light){ width="80%" }
![Layer thickness against heat loss for 3 melt viscosities, code and solved flux law](../../assets/validation/atmos_clim_surface_layer_closed_form_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the heat loss in W m$^{-2}$ and the y-axis the layer thickness in mm, both on log scales, at a gravity of 10 m s$^{-2}$. Each line is the code for one viscosity. The circles are the solved flux law at the 4 tested fluxes. A pass means that the circles lie on the lines; the relative tolerance of 1e-10 is too small to see. The 12 states with a gravity of 23 m s$^{-2}$ are tested but not drawn.

??? info "Test details"
    - Reference: Solomatov (2015), Eqs. 19 and 20.
    - Tolerance: relative 1e-10 at each of the 24 states and 3 depths.
    - Test id: `tests/atmos_clim/test_surface_skin.py::test_layer_thickness_is_the_closed_form_of_the_nusselt_law`
    - Command: `pytest -m reference_pinned tests/atmos_clim/test_surface_skin.py --validation-plots`

## Cooling of a molten surface without gas

**Why this check exists.** In a run the thickness and the heat loss depend on each other: a hotter magma loses more heat, which makes the layer thinner. A layer that does not respond in this way gives a heat loss with the wrong temperature dependence.

**What it tests.** The test repeats the coupling step until the surface no longer changes: the thickness comes from the heat loss of the step before, and the surface temperature from the balance of the conducted heat and the black-body emission. It does this for 21 magma temperatures from 1500 to 2500 K, with a melt of 0.1 Pa s. The heat loss and the surface temperature must follow the published curve.

**How we know the right answer.** Solomatov (2015) shows both quantities in his Fig. 4 for a "soft" turbulent magma ocean that radiates as a black body. We read the curve 2 times independently; the readings differ by at most 0.34 % in the heat loss and 0.56 K in the surface temperature.

**Why it matters.** This balance sets the cooling rate of a planet that has lost its atmosphere.

![Heat loss and surface temperature against magma temperature, layer law and Solomatov (2015)](../../assets/validation/atmos_clim_surface_layer_solomatov2015.svg#only-light){ width="100%" }
![Heat loss and surface temperature against magma temperature, layer law and Solomatov (2015)](../../assets/validation/atmos_clim_surface_layer_solomatov2015_dark.svg#only-dark){ width="100%" }

**How to read the plot.** The x-axis of both panels is the magma temperature in K. The left y-axis is the heat loss in MW m$^{-2}$, the right one the surface temperature in K. The points are the published curve, and the solid line is the code. The dashed line is a layer of fixed thickness that agrees with the paper at 2000 K. A pass means that the solid line misses no point by more than 5 % on the left and 5 K on the right. The largest differences are 0.9 % and 0.8 K.

**Known limit.** The paper does not print the conductivity of its figure. The test takes a product of conductivity and density of 6000 W kg m$^{-4}$ K$^{-1}$, which we fitted to this figure. So the case checks how the heat loss changes with temperature, not the coefficient 0.089 on its own.

??? info "Test details"
    - Reference: Solomatov (2015), Fig. 4, curve "soft", with the melt properties of Table 1; data in `tests/validation/data/surface_layer/solomatov2015_fig4.csv`.
    - Tolerance: relative 5 % on the heat loss, absolute 5 K on the surface temperature.
    - Fixed layer: the heat loss of the dashed line must miss the paper by more than 5 % in at least one place. The largest difference is 11 %.
    - Test id: `tests/atmos_clim/test_surface_skin.py::test_cooling_of_a_molten_surface_follows_solomatov_2015`
    - Command: `pytest -m reference_pinned tests/atmos_clim/test_surface_skin.py --validation-plots`

## Cooling with and without steam at 3 viscosities

**Why this check exists.** The viscosity of the melt is the most uncertain input, and its power in the law is small. A wrong power hides in a comparison at one viscosity.

**What it tests.** The test repeats the coupling steps of the case above for melts of 1, 100 and 10,000 Pa s, under 2 surfaces: one that radiates to space as a black body, and one below a steam atmosphere. The heat loss must follow 6 published curves.

**How we know the right answer.** Solomatov & Stevenson (1993)[^cite-solomatovstevenson1993] show these curves in their Fig. 1a and give the heat loss through steam in Eq. 40. We read each curve 2 times independently; the readings differ by at most 1.8 %.

**Why it matters.** The case covers a change of the viscosity by 10,000 times and of the heat loss by 380 times, so a small error in a power shows.

![Heat loss against magma temperature for 3 viscosities, without gas and below steam](../../assets/validation/atmos_clim_surface_layer_solomatov1993.svg#only-light){ width="100%" }
![Heat loss against magma temperature for 3 viscosities, without gas and below steam](../../assets/validation/atmos_clim_surface_layer_solomatov1993_dark.svg#only-dark){ width="100%" }

**How to read the plot.** The x-axis is the magma temperature in K and the y-axis the heat loss in kW m$^{-2}$ on a log scale; the 2 panels have different scales. Each colour is one viscosity. The lines are the code. The circles are every second reading of the published curves; the test compares all 78. A pass means that no line misses a reading by more than 5 %. The largest difference is 2.9 %.

**Known limit.** The paper uses effective properties of a melt with crystals: an expansivity of 10$^{-3}$ K$^{-1}$ and a heat capacity of 10$^4$ J kg$^{-1}$ K$^{-1}$. The test takes these values, and the same fitted product of conductivity and density as the case above.

??? info "Test details"
    - Reference: Solomatov & Stevenson (1993), Fig. 1a and Eqs. 40 and 41; data in `tests/validation/data/surface_layer/solomatov1993_fig1a.csv`.
    - Tolerance: relative 5 % at each of the 78 points.
    - Viscosity: a melt of 1 Pa s must lose more than 3 times the heat of each 10,000 Pa s curve in at least one place.
    - Test id: `tests/atmos_clim/test_surface_skin.py::test_cooling_through_steam_follows_solomatov_and_stevenson_1993`
    - Command: `pytest -m reference_pinned tests/atmos_clim/test_surface_skin.py --validation-plots`

## Temperature drop of a bare surface

**Why this check exists.** The 2 cases above solve the surface balance in the test. This case uses the functions of a run: `update_surface_skin` and the flux of the dummy atmosphere. A layer that depends on the heat loss in another way gives another power.

**What it tests.** The magma temperature is 1500 to 3500 K, with no gas and no star light. After 40 coupling steps the drop from the magma to the surface must grow with the cube of the surface temperature.

**How we know the right answer.** Bower et al. (2018)[^cite-bower2018] give the temperature drop over the layer as $\Delta T = b\,T_\mathrm{surf}^3$ (Eq. 18), with the surface temperature $T_\mathrm{surf}$ and a constant $b$. The cube follows from the law on this page: the layer conducts the heat loss $F$, so $\Delta T = F d/k$; its thickness $d$ scales with $F^{-1/4}$; and a black body emits $F = \sigma T_\mathrm{surf}^4$, where $\sigma$ is the Stefan-Boltzmann constant.

**Why it matters.** SPIDER, and Aragog with a grey-body surface, can use this fit inside the interior (`interior_energetics.param_utbl`), so the case ties the 2 descriptions of the layer together.

![Temperature drop against surface temperature, code and the fit of Bower et al. (2018)](../../assets/validation/atmos_clim_surface_layer_bare_surface.svg#only-light){ width="80%" }
![Temperature drop against surface temperature, code and the fit of Bower et al. (2018)](../../assets/validation/atmos_clim_surface_layer_bare_surface_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the surface temperature and the y-axis the temperature drop, both in K. The points are the code at 0.1 Pa s and $k$ = 2 W m$^{-1}$ K$^{-1}$. The dashed line is the published fit with $b$ = 10$^{-7}$ K$^{-2}$. The points do not lie on the line: their $b$ is 1.6 times larger. A pass means that the points follow a cube, that $b$ is within a factor of 2 of the paper, and that it keeps the value in the details below.

**Known limit.** The case tests the settled state, so it does not show which step the heat loss came from; `tests/integration/test_integration_surface_layer.py` tests that. It is also a weak check of the size of the drop. The paper gives $b$ with 1 digit, for a conductivity of 4 W m$^{-1}$ K$^{-1}$ and a melt of 100 Pa s. With these 2 values the law gives a $b$ of 6.4 $\times$ 10$^{-7}$ K$^{-2}$, 6 times the value of the paper. So the case confirms the cube, and the size only for a melt of about 0.1 Pa s.

??? info "Test details"
    - Reference: Bower et al. (2018), Eq. 18 and Table 2.
    - Tolerance: relative 1e-6 on the power 3; $b$ within a factor of 2 of 1e-7 K$^{-2}$, and within 0.1 % of 1.608e-7 K$^{-2}$, the value of the code.
    - Test id: `tests/atmos_clim/test_surface_skin.py::test_bare_surface_has_a_drop_with_the_cube_of_its_temperature`
    - Command: `pytest -m reference_pinned tests/atmos_clim/test_surface_skin.py --validation-plots`

Last verified: 2026-12-26

[^cite-bower2018]: D. J. Bower, P. Sanan, A. S. Wolf, *[Numerical solution of a non-linear conservation law applicable to the interior dynamics of partially molten planets](https://doi.org/10.1016/j.pepi.2017.11.004)*, Physics of the Earth and Planetary Interiors, 274, 49-62, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..274...49B/abstract).
[^cite-solomatov2015]: V. Solomatov, *[Magma Oceans and Primordial Mantle Differentiation](https://doi.org/10.1016/B978-0-444-53802-4.00155-X)*, Treatise on Geophysics (Second Edition), 9, 81-104, 2015.
[^cite-solomatovstevenson1993]: V. S. Solomatov, D. J. Stevenson, *[Suspension in convective layers and style of differentiation of a terrestrial magma ocean](https://doi.org/10.1029/92JE02948)*, Journal of Geophysical Research: Planets, 98, 5375-5390, 1993. [SciX](https://scixplorer.org/abs/1993JGR....98.5375S/abstract).
