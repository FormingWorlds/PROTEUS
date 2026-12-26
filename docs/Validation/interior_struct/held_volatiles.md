# Validation: the dissolved water of a wet structure

## What this page checks

Does a planet that gains rock in a giant impact still hold the right amount of dissolved water?

The right amount is the booked mass: the water that the output row puts into the mantle.
The structure module Zalmoxis spreads it over the shells of the mantle ([the dissolved mass in the structure](../../Explanations/model.md#the-dissolved-mass-in-the-structure)).
We solve real structures, add up the water of all shells with a separate formula, and compare the sum with the booked mass.
If this part of the code (`src/proteus/interior_struct/held_volatiles.py`) is wrong, the mantle holds too much or too little water, and the radius and the gravity of the planet belong to another composition.

**Terms of this page.**

- Melt fraction: the mass fraction of the mantle that is liquid, from 0 to 1.
- Growth: the mass that a giant impact adds, relative to the mass of the planet before it.

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/interior_struct/test_slow_held_volatiles.py::test_a_grown_wet_structure_holds_the_booked_water` | Mass conservation: the booked mass, against the integral of $4\pi r^2 \rho w$ over radius | Slow tier. 4 wet Zalmoxis structures with a growth of 5 to 100 % and a melt fraction of 0.05 to 1. The held water agrees with the booked water within 1 %. | 2026-12-24 |

## The structure of a planet that grew holds the booked water

**Why this check exists.** Zalmoxis takes the water as a mass fraction of the melt, not as a mass. When a giant impact adds rock, the melt mass of the new planet is not the melt mass of the output row. With the mass fraction of the row, the planet would gain water that no impactor brought.

**What it tests.** The output row describes a planet of 1 Earth mass whose melt holds 2 % water. The test solves the wet structure of the planet after it grew by 5, 50 and 100 %. In 3 of the 4 cases the mantle is partly molten: the melt fraction that sets its temperature rises from the base to the top, with a mean of 0.05, 0.5 or 0.7. In the case of 5 % growth all of it is molten. The solver gets no earlier structure, so it starts from the melt fraction of the row and must find the melt mass of the new mantle itself.

**How we know the right answer.** The solve moves no water into or out of the planet, so the shells together must hold the booked mass. The test integrates $4\pi r^2 \rho w$ over the radius $r$ (m) on the written structure, with the density $\rho$ (kg m$^{-3}$) and the water mass fraction $w$ of each level. PROTEUS checks itself with another sum, over the enclosed mass of the solver.

**Why it matters.** The water makes the mantle less dense. The radius, the gravity and the surface pressure of a wet planet follow from the amount that the structure holds.

![Held water over booked water for 4 planets that grew](../../assets/validation/interior_struct_held_water.svg#only-light){ width="80%" }
![Held water over booked water for 4 planets that grew](../../assets/validation/interior_struct_held_water_dark.svg#only-dark){ width="80%" }

The plot compares the water in the shells with the booked water for the 4 planets.

**How to read the plot.** Each position on the x-axis is one planet, with its growth above and the melt fraction of the test case below. The y-axis is the water in the shells over the booked water. Circles are the solved structures: they must lie in the shaded band, the tolerance of 1 %. Squares show the same structures with the mass fraction of the output row. They lie above 1 by about the growth of the planet, and the test checks this too: a check that cannot tell the 2 apart would prove nothing. The plot rounds the circles to 0.01 and the squares to 0.001; the test compares the masses themselves.

**Known limit.** The test checks the mass of the water, not the density of the mixture. [The surface gravity with dissolved volatiles](dissolved_volatiles.md) discusses the density of dissolved water.

??? info "Test details"
    - Reference: the booked water mass of the output row.
    - Tolerance: relative 1e-2 for the held water. With the mass fraction of the row, the excess must be more than 0.9 times the growth.
    - Test id: `tests/interior_struct/test_slow_held_volatiles.py::test_a_grown_wet_structure_holds_the_booked_water`
    - Command: `pytest -m reference_pinned tests/interior_struct/test_slow_held_volatiles.py --validation-plots`
