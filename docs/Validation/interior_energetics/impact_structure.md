# Validation: structure of the planet after a giant impact

## What this page checks

This page checks the structure of a planet, its radius and its core pressure, right after a giant impact (`src/proteus/interior_energetics/impact_structure.py`).
An impact adds mass to the planet and melts part of its mantle.
PROTEUS then solves the structure until its temperature is that of the re-melted planet ([the structure of the planet after an impact](../../Explanations/model.md#the-structure-of-the-planet-after-an-impact)).
Validation here means that we run the code on a case where a second, independent solution gives the right answer, and check that both agree within a stated tolerance.
If this part of the code is wrong, the planet has the radius, the gravity and the core pressure of an interior with another temperature, until the next structure update.
The case below checks the whole impact with the real interior and structure modules.
It says why the check exists, what it tests, how we know the right answer and why it matters, and ends with a box "Test details".

**Terms of this page.**

- $f$: the mass fraction of the mantle that an impact melts, from the surface down.
- Cell: the interior solver Aragog divides the mantle into cells, thin spherical shells. Each cell has its own entropy.
- $R_\mathrm{int}$: the radius of the solid or molten surface of the planet, without the atmosphere.
- $R_\mathrm{core}$: the radius of the metal core.
- $P_\mathrm{cmb}$: the pressure at the core-mantle boundary (CMB).
- EOS: equation of state, the density as a function of pressure and temperature.

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/integration/test_slow_impact_structure.py::test_the_structure_after_an_impact_is_that_of_the_remelted_mantle` | Hydrostatic balance on a mass grid, solved by `tests/helpers/_mass_grid_structure.py`, with the EOS tables of the run | Slow tier. 3 impacts of 0.1 Earth masses each on a planet of 1 Earth mass with a cooled mantle, with $f$ = 0.1, 0.3 and 1, through the real `apply_impact`, Aragog and Zalmoxis. $R_\mathrm{int}$ and $R_\mathrm{core}$ agree within 0.1 %, $P_\mathrm{cmb}$ and the pressure of the cells within 1 % and the mean temperature within 0.5 %. | 2026-12-24 |

## The radius after an impact that melts part of the mantle

**Why this check exists.** The structure solve that adds the mass of the impactor runs before the re-melt, so it takes a fully molten mantle. After an impact with $f$ below 1, the deep mantle is colder than that, and a planet without a new solve keeps a radius that is too large. This first solve also takes the core temperature from before the impact. After an impact with $f$ = 1 the core is hotter than that, and a planet without a new solve keeps a core that is too small.

**What it tests.** A planet of 1 Earth mass starts molten. The test cools its mantle to one entropy, 3600 J kg$^{-1}$ K$^{-1}$, so that it is partly solid. Then 3 impacts of 0.1 Earth masses each melt 10 %, 30 % and all of the mantle. After each impact the test compares $R_\mathrm{int}$, $R_\mathrm{core}$ and $P_\mathrm{cmb}$ of the output row, and the pressure and the temperature of the cells, with the independent solution. It also solves the planet with a fully molten mantle: this radius must miss the right one by more than 0.4 % after the impacts with $f$ = 0.1 and 0.3.

**How we know the right answer.** The balance of pressure and gravity gives the structure: $\mathrm{d}P/\mathrm{d}m = -Gm/(4\pi r^4)$ and $\mathrm{d}r/\mathrm{d}m = 1/(4\pi r^2 \rho)$, with the enclosed mass $m$, the radius $r$, the pressure $P$ and the density $\rho$. The test solves these 2 equations by iteration on a grid in mass. Zalmoxis integrates them on a grid in radius, from the centre outwards. The 2 solutions share the EOS tables, the core temperature and the pressure of the atmosphere on the surface, and nothing else. In the independent solution, each share of the mantle mass has the entropy that it had after the re-melt, on the planet before the impact.

**Why it matters.** $R_\mathrm{int}$ and $P_\mathrm{cmb}$ after an impact set the gravity, the size of the core and the pressure at which the mantle melts. The interior solver takes its mesh from this structure for the evolution after the impact.

![Radius and mantle temperature after an impact against the independent solution](../../assets/validation/accretion_impact_structure.svg#only-light){ width="100%" }
![Radius and mantle temperature after an impact against the independent solution](../../assets/validation/accretion_impact_structure_dark.svg#only-dark){ width="100%" }

**How to read the plot.** Left: the radius after each impact minus the radius of the independent solution, as a percentage. The circles are PROTEUS, and the grey band is the tolerance of 0.1 %. The squares are a planet with a fully molten mantle, as the first solve of the impact assumes: it is 3.5 % too large after the impact with $f$ = 0.1. Right: the temperature in the mantle after the impact with $f$ = 0.1. The outer 10 % of the mantle mass is molten and hot, the mantle below it is colder. The circles are the cells of PROTEUS and must lie on the solid line, the independent solution.

**Known limit.** The test shares the EOS tables and the core temperature profile with the code, so it does not check them. It does check that the temperature at the core-mantle boundary is that of the lowest cells at the new pressure. The [core temperature page](../interior_struct/core_temperature.md) checks the core table. Aragog reads the density of its cells from its entropy tables. In a partly solid mantle this density is 0.4 % lower than that of the structure, so the test compares the total mass of the cells only after the impact with $f$ = 1.

??? info "Test details"
    - Reference: hydrostatic balance on a mass grid (`tests/helpers/_mass_grid_structure.py`).
    - Tolerance: relative 1e-3 on $R_\mathrm{int}$ and $R_\mathrm{core}$, relative 1e-2 on $P_\mathrm{cmb}$, 1e-2 of $P_\mathrm{cmb}$ on the pressure of each cell, relative 1e-3 on the temperature at the core-mantle boundary, relative 5e-3 on the temperature of the cells (mean over the mass), relative 2e-3 on the mass of the cells for $f$ = 1.
    - Test id: `tests/integration/test_slow_impact_structure.py::test_the_structure_after_an_impact_is_that_of_the_remelted_mantle`
    - Command: `pytest -m reference_pinned tests/integration/test_slow_impact_structure.py --validation-plots`
