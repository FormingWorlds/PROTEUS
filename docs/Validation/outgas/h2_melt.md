# Validation: hydrogen dissolved in the melt

## What this page checks

How much hydrogen leaves the atmosphere when the magma ocean dissolves H$_2$, and where does that mass go? The setting `outgas.calliope.solubility_H2` names a law, and the outgassing module CALLIOPE solves it together with the gas chemistry. We check the element budgets and the mass of the interior against mass balance. If this part of the code were wrong, a run would lose or gain hydrogen, or use another law than its config names, and the surface pressure and the oxygen fugacity (fO$_2$) would be wrong.

[Hydrogen dissolved in the melt](../../Explanations/h2_melt.md) explains the model. The CALLIOPE page [H$_2$ in the melt](https://proteus-framework.org/CALLIOPE/Validation/h2_melt.html) compares the laws with laboratory data and simulations.

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/outgas/test_h2_law_validation.py::test_the_melt_holds_the_h2_of_the_law_and_every_budget_closes` | Mass balance; the law of the config | 2 planets with 3 settings, from 4000 K to 1700 K | 2026-12-24 |
| `tests/outgas/test_h2_law_validation.py::test_the_simulated_law_gives_the_solution_of_its_equations` | 40-digit solution of the published equations | `"basalt_gilmore26"` at 4 states | 2026-12-24 |
| `tests/interior_struct/test_slow_structure_h2.py::test_the_mantle_gains_the_mass_of_the_h2_that_the_gas_loses` | Mass balance | Structure solve of 1 hydrogen-rich state, without and with a law | 2026-12-24 |

## The melt holds the H$_2$ of the law and every budget closes { #budgets-close }

**Why this check exists.** The config names the law, but CALLIOPE computes the dissolved mass. If the name did not reach CALLIOPE, all H$_2$ would stay in the gas and the run would look normal. If the wrapper dropped the dissolved H$_2$ from a budget, the planet would lose hydrogen.

**What it tests.** An Earth-mass planet cools from 4000 K to 1700 K in 8 states. The mantle is fully molten down to 2200 K and then freezes to a melt fraction of 0.1. The test solves the path with each of the 3 settings of the law, for 1 Earth ocean of H and for 5000 ppmw (parts per million by weight of the mantle) of H. The first solve makes the oxygen budget. The later solves keep it and start from the state before, as in a run. In each of the 48 states:

- the gas and the melt together must hold the whole budget of H, C, N, S and O;
- the H of the gas and the H of the melt must each be the H of the species that are there;
- the dissolved H$_2$ must be the content of the law, at the H$_2$ pressure, the total pressure and the temperature of that state, times the melt mass.

The test also checks the sign of 2 effects of `"basalt_gilmore26"`. The gas must be more oxidised than without H$_2$ in the melt above 2173 K, where the oxygen budget is made, and more reduced below. At 4000 K the hydrogen-rich planet must lose more than half of its surface pressure.

**How we know the right answer.** The budgets follow from mass balance alone. For `"basalt_chaudhari25"` the test takes the 0.0515 ppmw per bar of Chaudhari et al. (2025)[^cite-chaudhari2025] directly. For `"basalt_gilmore26"`, which adds the simulations of Gilmore & Stixrude (2026)[^cite-gilmore2026], it takes the function of CALLIOPE. A second test compares this function at 4 states with a solution of the equations that does not use CALLIOPE. The sign of the fO$_2$ change follows from the oxygen balance: H$_2$ that dissolves takes no O with it, so the O that is left oxidises the gas.

**Why it matters.** The gas mass sets the surface pressure, the greenhouse effect and the mass that escape can remove. The fO$_2$ sets the ratio of H$_2$O to H$_2$ and of CO$_2$ to CO.

<figure markdown>
![H in dissolved H2, fO2 offset and surface pressure against the magma temperature for 5000 ppmw of H with 3 laws](../../assets/validation/outgas_h2_melt_h_rich.svg#only-light)
![H in dissolved H2, fO2 offset and surface pressure against the magma temperature for 5000 ppmw of H with 3 laws](../../assets/validation/outgas_h2_melt_h_rich_dark.svg#only-dark)
<figcaption>Hydrogen-rich planet, 5000 ppmw of H, with each of the 3 settings of the law.</figcaption>
</figure>

<figure markdown>
![H in dissolved H2, fO2 offset and surface pressure against the magma temperature for 1 Earth ocean of H with 3 laws](../../assets/validation/outgas_h2_melt_one_ocean.svg#only-light)
![H in dissolved H2, fO2 offset and surface pressure against the magma temperature for 1 Earth ocean of H with 3 laws](../../assets/validation/outgas_h2_melt_one_ocean_dark.svg#only-dark)
<figcaption>Planet with 1 Earth ocean of H, with each of the 3 settings of the law.</figcaption>
</figure>

**How to read the plot.** The x axis is the magma temperature; the planet cools from left to right. The left panel is the share of all H that is in dissolved H$_2$, in %. The middle panel is the fO$_2$ offset from the iron-wüstite buffer (IW), in dex. The right panel is the surface pressure in bar. The squares are `"none"`, the circles are `"basalt_chaudhari25"` (basalt) and the triangles are `"basalt_gilmore26"` (basalt + DFT: density functional theory, the method of the simulations). In the middle panel the triangles must lie above the squares at the 5 states above 2173 K, and not above them at the last 3. The test also checks the pressure of the hydrogen-rich planet at 4000 K; the other pressures are there for context. The budget errors are below 1 part in 10$^9$, too small to draw.

??? info "Test details"
    - Reference: mass balance of H, C, N, S and O; `calliope.solubility.SolubilityH2` at the pressures of the same row; the sign of the oxygen balance.
    - Tolerance: 10$^{-9}$ of each element budget; 10$^{-9}$ on the dissolved H$_2$; 10$^{-4}$ on the H of the species, because CALLIOPE and PROTEUS round the molar masses apart by up to 6 $\times$ 10$^{-5}$; the O budget of all states equal within 10$^{-12}$. The root tolerance of the solve is 10$^{-10}$. The 4 states of the simulated law agree within 10$^{-8}$.
    - Pressure of the hydrogen-rich planet at 4000 K: $P_\mathrm{none} > 1.03\,P_\mathrm{basalt} > 2\,P_\mathrm{basalt+DFT}$.
    - Test ids: `tests/outgas/test_h2_law_validation.py::test_the_melt_holds_the_h2_of_the_law_and_every_budget_closes` and `::test_the_simulated_law_gives_the_solution_of_its_equations`
    - Command: `pytest tests/outgas/test_h2_law_validation.py -m reference_pinned`

## The mantle gains the mass that the gas loses { #interior-mass }

**Why this check exists.** The structure module Zalmoxis has no volume for the H$_2$ of a CALLIOPE law. PROTEUS therefore leaves this H$_2$ out of the melt density, but its mass must still count. If the mass were left out too, the planet would lose it. If it were counted twice, the planet would be too heavy.

**What it tests.** The state is a stored Earth-mass planet with a molten mantle at 4182 K. It gets 10 000 ppmw of H and a reduced oxygen budget. CALLIOPE splits the volatiles without a law and with `"basalt_gilmore26"`, at the same element budgets, and Zalmoxis solves the structure of both. The core mass is fixed, as in a run after its start. The test asserts that:

- the interior and the atmosphere add up to 1 Earth mass in both solves;
- the melt gains the mass that the atmosphere loses, and the mantle gains the same mass;
- the melt density gets the mass fraction of the dissolved water in both solves, and no H$_2$;
- the integral of the density over the volume agrees with the enclosed mass.

**How we know the right answer.** The planet mass is fixed, and so is the core mass, so the mass that leaves the gas must arrive in the mantle.

**Why it matters.** The interior mass sets the pressure in the mantle and the gravity at the surface. Both enter the melting temperature and the surface pressure.

<figure markdown>
![Mass that the gas loses and that the mantle gains when a law dissolves H2](../../assets/validation/outgas_h2_melt_interior_mass.svg#only-light)
![Mass that the gas loses and that the mantle gains when a law dissolves H2](../../assets/validation/outgas_h2_melt_interior_mass_dark.svg#only-dark)
<figcaption>Change of the gas, melt and mantle mass when the law is switched on.</figcaption>
</figure>

**How to read the plot.** The left bar is the mass that the atmosphere loses when the law acts, and the middle bar is the mass that the melt gains; both come from CALLIOPE. The right bar is the gain of the mantle mass in the structure solve of Zalmoxis. The 3 bars must have the same height within the tolerance; the plot rounds them to 0.01 $\times$ 10$^{21}$ kg.

**Known limit.** The test does not check the radius. Without a volume for the H$_2$ the radius is too small ([Hydrogen dissolved in the melt](../../Explanations/h2_melt.md#where-the-dissolved-hydrogen-counts)).

??? info "Test details"
    - Reference: mass balance at a fixed planet mass.
    - Tolerance: 10$^{-5}$ of the planet mass for each solve, the tolerance of the structure solve in this test, and twice that on the core mass and 4 times that on the gain of the mantle, which compare 2 solves; 10$^{-4}$ between the density integral (trapezoid rule, without the 1 cell that holds the density jump of the core-mantle boundary) and the enclosed mass.
    - Test id: `tests/interior_struct/test_slow_structure_h2.py::test_the_mantle_gains_the_mass_of_the_h2_that_the_gas_loses`
    - Command: `pytest tests/interior_struct/test_slow_structure_h2.py -m reference_pinned`

[^cite-chaudhari2025]: A. Chaudhari, M. Masotta, S. Shcheka, H. Keppler, *[The solubility of molecular hydrogen in silicate melts and the origin of hydrogen in the interiors of terrestrial planets](https://doi.org/10.1007/s00410-025-02272-y)*, Contributions to Mineralogy and Petrology, 180, 84, 2025.
[^cite-gilmore2026]: T. Gilmore, L. Stixrude, *[Core-envelope miscibility in sub-Neptunes and super-Earths](https://doi.org/10.1038/s41586-025-09970-4)*, Nature, 650, 60-64, 2026.
