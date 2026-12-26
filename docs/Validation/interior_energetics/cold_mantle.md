# Validation: solid mantle below 300 K

## What this page checks

Can a solid mantle keep cooling below 300 K as it loses heat?
Aragog, the interior solver, reads the state of the mantle from tables of pressure and specific entropy.
Zalmoxis builds these tables from the PALEOS equation of state. Attia et al. (2026)[^cite-attia2026] describe its states from 300 K up; the solid MgSiO$_3$ table of PALEOS v2, which this test uses, starts at 100 K.
The test runs Aragog on a mantle that loses a known amount of heat, and compares the result with the conservation of energy and with the PALEOS table.
If this part of the model is wrong, a cold planet keeps a surface that is too warm, or its run stops near 300 K.
The case below says why the check exists, what it tests, how we know the right answer and why it matters; its box "Test details" gives the tolerance and the command.

**Terms of this page.**

- Specific entropy $S$: the entropy of 1 kg of rock, in J kg$^{-1}$ K$^{-1}$. A solid that loses heat loses entropy.
- $C_P$: the specific heat capacity at constant pressure, in J kg$^{-1}$ K$^{-1}$.
- Level: a cell of the solver, a thin spherical shell with a fixed pressure and a fixed mass.
- PALEOS states: the values of the PALEOS solid table at a pressure and a temperature, before Zalmoxis changes the axis to entropy. Zalmoxis corrects the entropy and the heat capacity of bridgmanite and post-perovskite in these values.

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/interior_energetics/test_cold_solid_mantle.py::test_a_cold_solid_column_loses_the_heat_of_the_paleos_table` | Conservation of energy with $C_P$ of the PALEOS solid table of Attia et al. (2026) | Slow tier. Aragog alone, on the tables that PROTEUS has Zalmoxis build for its default mantle and 1 Earth mass (to 350 GPa). A solid column of 40 nodes loses 40 W/m$^2$ for 0.7 Myr and cools from 400 K to 223-276 K. | 2026-12-25 |

## Heat that a solid column loses below 300 K

**Why this check exists.** The entropy tables need states colder than the surface of the planet. PROTEUS stops a run whose mantle leaves the tables, so without these states it cannot follow a mantle that cools below about 300 K. A fault in the cold part of the tables gives a wrong temperature for the heat that the mantle has lost.

**What it tests.** A solid mantle of the size of the Earth starts at 400 K at every level. It loses a fixed 40 W/m$^2$ at the surface for 0.7 Myr. There is no heat from the core, no convection, no melt and no radioactive heat. The thermal conductivity is $10^7$ W/m/K, far above the value of rock, which keeps the temperatures close within each solid phase. The test compares 2 things:

- the heat lost through the surface with the drop in the heat content of the column;
- the temperature of each level with the PALEOS state of the same pressure and entropy.

It makes both comparisons every 0.02 Myr. A second run uses tables from a copy of the PALEOS solid table without the states below 297 K. Aragog must stop this run at the edge of its tables, between the 2 top levels, at the time when the first run reaches the temperature of that edge at the same pressure.

**How we know the right answer.** Energy is conserved: the heat lost through the surface must equal the integral of $C_P\,\mathrm{d}T$ of each level times its mass, summed over the column. The surface flux and the area give the first number. The second one uses $C_P$ of the PALEOS states at each temperature, without the entropy tables, and the masses that Aragog gives to its levels.

**Why it matters.** Cold planets far from their star, or old ones, reach surface temperatures below 300 K. The surface temperature sets the heat that they lose and the state of their atmosphere.

![Temperature of 3 levels and heat lost against time for a cooling solid column](../../assets/validation/interior_energetics_cold_solid_column.svg#only-light){ width="80%" }
![Temperature of 3 levels and heat lost against time for a cooling solid column](../../assets/validation/interior_energetics_cold_solid_column_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the time in Myr. The upper panel gives the temperature in K of the levels at 2, 47 and 140 GPa: the lines are the run, and the dots are the PALEOS states at the entropy of the level, every 0.14 Myr. The cross marks the time at which the run on the tables without the states below 297 K stops. Its height is 308 K, the lowest temperature of these tables at 3.6 GPa, the pressure at which the run leaves them. The lower panel gives the lost heat in $10^{29}$ J: the line is the flux times the area and the time, and the dots are the drop in heat content. A pass means that the dots lie on the lines.

**Known limits.**

- The levels at pressures below 12 GPa cool by about 42 K in the first 0.02 Myr, while the deeper levels stay 43 to 52 K warmer. This step is not a property of rock. Aragog finds the conductive heat flux from the entropy gradient. Where one solid phase changes to another, near 12 and 113 GPa, the entropy steps at a constant temperature, and Aragog treats this step as a temperature gradient. Heat then flows until the entropy is almost continuous, also from colder to warmer rock. The heat balance above does not show this error, because heat that moves inside the column does not leave it.
- Aragog keeps the volume, the pressure and the mass of each level, so the contraction of the cooling rock is left out. The masses come from a simple density profile (Adams-Williamson), which gives the column 7 % more mass than the PALEOS densities at 400 K. A PROTEUS run takes them from its structure module.
- The test covers the tables and the energy balance of Aragog. It does not show that $C_P$ of the PALEOS solid is right below 300 K: see [heat capacity of cold pyroxene](https://proteus-framework.org/Zalmoxis/Validation/equation_of_state.html#heat-capacity-of-cold-pyroxene) in the Zalmoxis documentation.

??? info "Test details"
    - Reference: conservation of energy, with $C_P$ of the PALEOS MgSiO$_3$ solid table of Attia et al. (2026).
    - Tolerance: 0.2 % for the heat, from the PALEOS states and from the temperatures that Aragog returns; the test counts both from the temperatures at the start. For the temperature 0.1 K below 11.8 GPa, 1.7 K from 11.8 to 113 GPa and 3 K above.
    - At the end every level must be between 215 and 285 K. The run on the tables without the states below 297 K must stop with the error "cold solid" between the 2 top levels. At this pressure the tables must start at 308 K, within 3 K, and the first run must be within 2 K of this limit.
    - Test id: `tests/interior_energetics/test_cold_solid_mantle.py::test_a_cold_solid_column_loses_the_heat_of_the_paleos_table` (slow tier)
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_cold_solid_mantle.py --validation-plots`

[^cite-attia2026]: M. Attia, T. Lichtenberg, E. Jungová, M. Sastre, *[PALEOS: Multiphase equations of state and mass-radius relations for exoplanet interiors](https://doi.org/10.1051/0004-6361/202660790)*, Astronomy & Astrophysics, 713, A225, 2026. [SciX](https://scixplorer.org/abs/2026A%26A...713A.225A/abstract).
