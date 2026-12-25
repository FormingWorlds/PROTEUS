# Validation: structure of the planet after a giant impact

## What this page checks

Does the planet have the right radius and core pressure right after a giant impact?

An impact adds mass to the planet and melts part of its mantle.
PROTEUS then solves the structure until its temperature is that of the re-melted planet ([the structure of the planet after an impact](../../Explanations/model.md#the-structure-of-the-planet-after-an-impact)).
We compare this structure with a second solution of the balance of pressure and gravity, for the same mass and the same entropy.
If this part of the code (`src/proteus/interior_energetics/impact_structure.py`) is wrong, the planet has the radius, the gravity and the core pressure of an interior with another temperature, until the next structure update.

**Terms of this page.**

- $f$: the mass fraction of the mantle that an impact melts, from the surface down.
- Cell: the interior solver Aragog divides the mantle into cells, thin spherical shells. Each cell has its own entropy.
- $R_\mathrm{int}$: the radius of the solid or molten surface of the planet, without the atmosphere.
- $R_\mathrm{core}$: the radius of the metal core.
- $P_\mathrm{cmb}$: the pressure at the core-mantle boundary (CMB).
- EOS: equation of state, the density as a function of pressure and temperature.

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/integration/test_slow_impact_structure.py::test_the_structure_after_an_impact_is_that_of_the_remelted_mantle` | Hydrostatic balance on a mass grid, solved by `tests/helpers/_mass_grid_structure.py`, with the EOS tables of the run | Slow tier. 3 impacts of 0.1 Earth masses each on a planet of 1 Earth mass with a cooled mantle, with $f$ = 0.1, 0.3 and 1, through the real `apply_impact`, Aragog and Zalmoxis. $R_\mathrm{int}$ and $R_\mathrm{core}$ agree within 0.1 % and $P_\mathrm{cmb}$ within 1 %. The pressure of each cell agrees within 1 % of $P_\mathrm{cmb}$, and the mean temperature within 0.5 %. | 2026-12-24 |

## The radius after an impact that melts part of the mantle

**Why this check exists.** The structure solve that adds the mass of the impactor runs before the re-melt, so it takes a fully molten mantle. After an impact with $f$ below 1, the deep mantle is colder than that, and a planet without a new solve keeps a radius that is too large. This first solve also takes the core temperature from before the impact. After an impact with $f$ = 1 the core is hotter than that, and a planet without a new solve keeps a core that is too small.

**What it tests.** A planet of 1 Earth mass starts molten. The test cools its mantle to one entropy, 3600 J kg$^{-1}$ K$^{-1}$, so that it is partly solid. Then 3 impacts of 0.1 Earth masses each melt 10 %, 30 % and all of the mantle. After each impact the test compares $R_\mathrm{int}$, $R_\mathrm{core}$ and $P_\mathrm{cmb}$ of the output row, and the pressure and the temperature of the cells, with the independent solution. It also solves the planet with a fully molten mantle: this radius must be more than 0.4 % larger than the PROTEUS radius after the impacts with $f$ = 0.1 and 0.3.

**How we know the right answer.** The balance of pressure and gravity gives the structure: $\mathrm{d}P/\mathrm{d}m = -Gm/(4\pi r^4)$ and $\mathrm{d}r/\mathrm{d}m = 1/(4\pi r^2 \rho)$, with the enclosed mass $m$ (kg), the radius $r$ (m), the pressure $P$ (Pa), the density $\rho$ (kg m$^{-3}$) and the gravitational constant $G$. The test solves these 2 equations by iteration on a grid in mass. Zalmoxis integrates them on a grid in radius. The 2 solutions share the inputs: the EOS tables, the masses of the core and of the planet, the entropy after the re-melt, the core temperature and the pressure of the atmosphere on the surface. In the independent solution, each share of the mantle mass has the entropy that it had after the re-melt, on the planet before the impact.

**Why it matters.** $R_\mathrm{int}$ and $P_\mathrm{cmb}$ after an impact set the gravity, the size of the core and the pressure at which the mantle melts. The interior solver takes its mesh from this structure for the evolution after the impact.

![Radius and mantle temperature after an impact against the independent solution](../../assets/validation/accretion_impact_structure.svg#only-light){ width="100%" }
![Radius and mantle temperature after an impact against the independent solution](../../assets/validation/accretion_impact_structure_dark.svg#only-dark){ width="100%" }

**How to read the plot.** Left: the radius after each impact minus the radius of the independent solution, as a percentage. The circles are PROTEUS, and the grey band is the tolerance of 0.1 %. The squares are a planet with a fully molten mantle, as the first solve of the impact assumes: it is 3.5 % too large after the impact with $f$ = 0.1. Right: the temperature in the mantle after the impact with $f$ = 0.1. The outer 10 % of the mantle mass is molten and hot, the mantle below it is colder. The circles are cells of PROTEUS (every second one) and the solid line is the independent solution. The test compares the mean difference of all cells with its tolerance of 0.5 %, not each circle.

The plot draws stored values, because the solves differ a little between computers. The test compares its own values with them: within 0.01 % for the radius offsets, and within 0.1 % of the largest value for the temperatures and pressures.

**Known limit.** The test does not check the inputs that the 2 solutions share. It does check that the temperature at the core-mantle boundary is that of the lowest cells at the new pressure. The [core temperature page](../interior_struct/core_temperature.md) checks the core table. Aragog reads the density of its cells from its entropy tables. In a partly solid mantle this density is 0.4 % lower than that of the structure, so the test compares the total mass of the cells only after the impact with $f$ = 1.

??? info "Test details"
    - Reference: hydrostatic balance on a mass grid (`tests/helpers/_mass_grid_structure.py`).
    - Tolerance: relative 1e-3 on $R_\mathrm{int}$ and $R_\mathrm{core}$, relative 1e-2 on $P_\mathrm{cmb}$, 1e-2 of $P_\mathrm{cmb}$ on the pressure of each cell, relative 1e-3 on the temperature at the core-mantle boundary, relative 5e-3 on the temperature of the cells (mean over the mass), relative 2e-3 on the mass of the cells for $f$ = 1.
    - Test id: `tests/integration/test_slow_impact_structure.py::test_the_structure_after_an_impact_is_that_of_the_remelted_mantle`
    - Command: `pytest -m reference_pinned tests/integration/test_slow_impact_structure.py --validation-plots`
