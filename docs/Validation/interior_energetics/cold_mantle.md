# Validation: solid mantle below 300 K

## What this page checks

This page checks how a solid mantle cools below 300 K in Aragog, the interior solver.
Aragog reads the state of the mantle from tables with 2 axes, pressure and specific entropy.
Zalmoxis builds these tables from the PALEOS equation of state of MgSiO$_3$[^cite-attia2026], whose solid table starts at 100 K.
Validation here means that we run the code on a case where another source gives the right answer.
The test then checks that the code gives that answer within a stated tolerance.
Here the right answer comes from the conservation of energy and from the PALEOS states themselves.
If this part of the model is wrong, the surface of a cold planet stays near 300 K while the planet loses heat.
The case below says why the check exists, what it tests, how we know the right answer and why it matters.
The box "Test details" at its end gives the reference, the tolerance, the test id and the command.

**Terms of this page.**

- Specific entropy $S$: the entropy of 1 kg of rock, in J kg$^{-1}$ K$^{-1}$. A solid that loses heat loses entropy.
- $C_P$: the specific heat capacity at constant pressure, in J kg$^{-1}$ K$^{-1}$; $\rho$: the density in kg m$^{-3}$.
- Level: a cell of the solver, a thin spherical shell at a fixed pressure.
- PALEOS states: the values of the PALEOS solid table at a pressure and a temperature, before Zalmoxis changes the axis to entropy.

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/interior_energetics/test_cold_solid_mantle.py::test_a_cold_solid_column_loses_the_heat_of_the_paleos_table` | Conservation of energy with $\rho C_P$ of the PALEOS solid table (Attia et al. 2026)[^cite-attia2026] | Slow tier. Aragog alone, on the tables that Zalmoxis builds to 350 GPa. A solid column of 40 nodes loses 40 W/m$^2$ for 0.7 Myr and cools from 400 K to 160-250 K. | 2026-12-23 |

## Heat that a solid column loses below 300 K

**Why this check exists.** The entropy tables need states colder than the surface of the planet. Without them the table holds its coldest temperature at every lower entropy. The mantle then loses heat, but its temperature does not change.

**What it tests.** A solid mantle of the size of the Earth starts at 400 K at every level. It loses a fixed 40 W/m$^2$ at the surface for 0.7 Myr. There is no heat from the core, no convection, no melt and no radioactive heat. The thermal conductivity is $10^7$ W/m/K, far above the value of rock, so that all levels cool together. The test compares 2 things:

- the heat lost through the surface with the drop in the heat content of the column;
- the temperature of each level with the PALEOS state of the same pressure and entropy.

It makes both comparisons every 0.02 Myr. A second run uses tables from a copy of the PALEOS solid table without the states below 297 K.

**How we know the right answer.** Energy is conserved: the heat lost through the surface must equal the integral of $\rho C_P\,\mathrm{d}T$ over the column. The surface flux and the area give the first number. The PALEOS states give the second one: $\rho$ and $C_P$ at each temperature, without the entropy tables.

**Why it matters.** Cold planets far from their star, or old ones, reach surface temperatures below 300 K. The surface temperature sets the heat that they lose and the state of their atmosphere.

![Temperature of 3 levels and heat lost against time for a cooling solid column](../../assets/validation/interior_energetics_cold_solid_column.svg#only-light){ width="80%" }
![Temperature of 3 levels and heat lost against time for a cooling solid column](../../assets/validation/interior_energetics_cold_solid_column_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the time in Myr. The upper panel gives the temperature in K of the levels at 2, 47 and 140 GPa. Solid lines are the run with the states from 100 K, which the test asserts. Dots are the PALEOS states at the entropy of the level, every 0.14 Myr. Dashed lines are the run on the tables without the states below 297 K. They become flat near 300 K. This run leaves its tables and stops before 0.7 Myr, so the lines end at 0.56 Myr. The lower panel gives the lost heat: the line is the flux times the area and the time, and the dots are the drop in heat content. A pass means that the dots lie on the solid lines.

**Known limits.**

- The levels at pressures below 12 GPa cool by about 80 K in the first 0.02 Myr, while the deeper levels stay about 80 K warmer. This step is not a property of rock. Aragog finds the conductive heat flux from the entropy gradient. Where one solid phase changes to another, near 12 and 113 GPa, the entropy steps at a constant temperature, and Aragog treats this step as a temperature gradient. Heat then flows until the entropy is almost continuous. The check above does not depend on this flow, because heat that moves inside the column does not leave it.
- The test covers the tables and the energy balance of Aragog. It does not show that $C_P$ of the PALEOS solid is right below 300 K: see [heat capacity of cold pyroxene](https://proteus-framework.org/Zalmoxis/Validation/equation_of_state.html#heat-capacity-of-cold-pyroxene) in the Zalmoxis documentation.

??? info "Test details"
    - Reference: conservation of energy, with $\rho$ and $C_P$ of the PALEOS MgSiO$_3$ solid table (Attia et al. 2026)[^cite-attia2026].
    - Tolerance: 0.2 % for the heat. For the temperature 0.1 K below 11.8 GPa, 1.7 K from 11.8 to 113 GPa and 7.5 K above.
    - At the end every level must be between 160 and 260 K. On the tables without the states below 297 K, no level must cool below 297 K, and the run must stop before the end.
    - Test id: `tests/interior_energetics/test_cold_solid_mantle.py::test_a_cold_solid_column_loses_the_heat_of_the_paleos_table` (slow tier)
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_cold_solid_mantle.py --validation-plots`

[^cite-attia2026]: M. Attia, T. Lichtenberg, E. Jungová, M. Sastre, *[PALEOS: Multiphase equations of state and mass-radius relations for exoplanet interiors](https://doi.org/10.1051/0004-6361/202660790)*, Astronomy & Astrophysics, 713, A225, 2026. [SciX](https://scixplorer.org/abs/2026A%26A...713A.225A/abstract).
