# Validation: the dissolved water of a wet structure

## What this page checks

Does a solved planet hold the right amount of dissolved water, also after a giant impact and when only a thin melt layer is left?

The right amount is the booked mass: the water that the output row puts into the mantle.
The structure module Zalmoxis spreads it over the mantle ([the dissolved mass in the structure](../../Explanations/model.md#the-dissolved-mass-in-the-structure)).
We check the code on cases where another source gives the answer: the booked mass, against a separate integration, and the melt share of the interior solver Aragog.
If this part of the code (`src/proteus/interior_struct/held_volatiles.py`) is wrong, the mantle holds too much or too little water, and the radius and the gravity of the planet belong to another composition.
Each case below says why it exists, what it tests, how we know the answer and why it matters, then shows a plot and the test details.

**Terms of this page.**

- Melt fraction: the mass fraction of the rock at one place that is liquid, from 0 to 1.
- Melt share: the mean melt fraction over the mantle mass.
- Levels and cells: a structure is stored at levels, tens of kilometres apart; a cell is the space between 2 levels.
- Fine grid: the small steps inside each cell on which PROTEUS takes the melt share ([how it is built](../../Explanations/model.md#the-melt-share-of-a-thin-melt-layer)).
- Growth: the mass that a giant impact adds, relative to the mass of the planet before it.

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/interior_struct/test_slow_held_volatiles.py::test_a_grown_wet_structure_holds_the_booked_water` | Mass conservation: the booked mass, against an integration of $4\pi r^2 \rho w$ over radius | Slow tier. 4 wet Zalmoxis structures with a growth of 5 to 100 % and a melt fraction of 0.05 to 1. The held water agrees with the booked water within 1 %. | 2026-12-27 |
| `tests/interior_struct/test_held_volatiles.py::test_a_melt_layer_as_thick_as_a_cell_has_the_melt_of_the_interior` | Cross-code check: the melt share of Aragog on its own mesh | Unit tier. 1 stored state of a coupled run with a melt layer of 55 km and levels 54 km apart. The melt share agrees within 2 %, and a shift of the radius by 1 km moves it by less than 2 %. | 2026-12-27 |
| `tests/interior_struct/test_slow_held_volatiles.py::test_a_melt_layer_thinner_than_a_cell_holds_the_booked_water` | Mass conservation: the booked mass, against an integration of $4\pi r^2 \rho w$ over radius | Slow tier. 4 wet Zalmoxis structures with a molten layer of 0.3 to 1.2 % of the mantle mass and 10 % water in the melt. The held water agrees with the booked water within 1 %. | 2026-12-27 |

## The structure of a planet that grew holds the booked water

**Why this check exists.** Zalmoxis takes the water as a mass fraction of the melt, not as a mass. When a giant impact adds rock, the melt mass of the new planet is not the melt mass of the output row. With the mass fraction of the row, the planet would gain water that no impactor brought.

**What it tests.** The output row describes a planet of 1 Earth mass whose melt holds 2 % water. The test solves the wet structure of the planet after it grew by 5, 50 and 100 %. In 3 of the 4 cases the mantle is partly molten: the melt fraction that sets its temperature rises from the base to the top, with a mean of 0.05, 0.5 or 0.7. In the case of 5 % growth all of it is molten. The solver gets no earlier structure, so it starts from the melt fraction of the row and must find the melt mass of the new mantle itself.

**How we know the right answer.** The solve moves no water into or out of the planet, so the solved mantle must hold the booked mass. The test integrates $4\pi r^2 \rho w$ over the radius $r$ (m), with the density $\rho$ (kg m$^{-3}$) and the water mass fraction $w$ at each step. It starts at the base of the solved mantle and computes the pressure along the way. Its steps are at most 2 km. PROTEUS checks itself with another sum, on its fine grid.

**Why it matters.** The water makes the mantle less dense. The radius, the gravity and the surface pressure of a wet planet follow from the amount that the structure holds.

![Held water over booked water for 4 planets that grew](../../assets/validation/interior_struct_held_water.svg#only-light){ width="80%" }
![Held water over booked water for 4 planets that grew](../../assets/validation/interior_struct_held_water_dark.svg#only-dark){ width="80%" }

The plot compares the water in the shells with the booked water for the 4 planets.

**How to read the plot.** Each position on the x-axis is one planet, with its growth above and the melt fraction of the test case below. The y-axis is the water in the shells over the booked water. Circles are the solved structures: they must lie at 1, within the tolerance of 1 %, which is too narrow to read at this scale. Squares show the same structures with the mass fraction of the output row. They lie above 1 by about the growth of the planet, and the test checks this too: a check that cannot tell the 2 apart would prove nothing. The plot rounds the circles to 0.01 and the squares to 0.001; the test compares the masses themselves.

**Known limit.** The test checks the mass of the water, not the density of the mixture. The integration uses the equation of state, the melting curves and the temperature of the solve, so the test does not check these. [The surface gravity with dissolved volatiles](dissolved_volatiles.md) discusses the density of dissolved water.

??? info "Test details"
    - Reference: the booked water mass of the output row.
    - Tolerance: relative 1e-2 for the held water. With the mass fraction of the row, the excess must be more than 0.9 times the growth.
    - Test id: `tests/interior_struct/test_slow_held_volatiles.py::test_a_grown_wet_structure_holds_the_booked_water`
    - Command: `pytest -m reference_pinned tests/interior_struct/test_slow_held_volatiles.py --validation-plots`

## With a thin melt layer, the structure finds the melt share of the interior solver

**Why this check exists.** Late in the crystallization the melt is a layer below the surface, about as thick as 1 cell or thinner. A mean over the levels then sees 1 molten level and 1 that is solid or partly molten, and does not know where the layer ends. The melt would hold the wrong amount of water. A small change of the radius would also move the melt share so much that the structure solve finds no solution that holds the booked water.

**What it tests.** The test takes 1 state of a coupled run. The melt fraction is 1 down to 51 km below the surface, about 0.5 at 55 km and 0 below 68 km. This is called a melt layer of 55 km. The levels are 54 km apart, so the first level below the surface lies in this transition. PROTEUS computes the melt share from the levels of the structure and the temperature profile. The test then moves the surface by up to 6 km in both directions and keeps the temperature profile in place.

**How we know the right answer.** The interior solver Aragog has a finer mesh of its own near the surface and stores the melt fraction of each of its cells. Their mass-weighted mean is 1.254 %. For the shift, 1 km is 1.8 % of the thickness of the layer, so the melt share cannot move by much more than that.

**Why it matters.** The melt share sets the water mass fraction of the melt. If it is 13 % too large, the melt holds about 11 % too little water per kilogram, and the density of the outer mantle is wrong.

![Melt share against a shift of the surface radius](../../assets/validation/interior_struct_thin_melt_layer.svg#only-light){ width="80%" }
![Melt share against a shift of the surface radius](../../assets/validation/interior_struct_thin_melt_layer_dark.svg#only-dark){ width="80%" }

The plot shows the melt share of the structure while its surface moves.

**How to read the plot.** The x-axis is the shift of the surface radius in km, the y-axis the melt share of the mantle in %. The solid line ("Structure, fine grid") is the value that PROTEUS uses. It must rise smoothly and pass through the point of the interior solver at zero shift. The bar of that point is the tolerance of 2 %. The dashed line is the mean over the levels alone: 13 % too high at zero shift, and it moves by up to 13 % per kilometre. This is the error that the test catches.

**Known limit.** Both melt shares use the same temperature profile and the same melting curves. The test does not check these. It takes the density as linear between the levels, so it does not check the density from the equation of state.

??? info "Test details"
    - Reference: the mass-weighted melt fraction of the Aragog mesh in the stored state `tests/data/structure_melt/thin_melt_layer.json`.
    - Tolerance: relative 2e-2 for the melt share and for its change over 1 km. The share must also rise at each step of the shift, by more than 0.5 % per km. The mean over the levels must change by more than 10 % per km somewhere.
    - Test id: `tests/interior_struct/test_held_volatiles.py::test_a_melt_layer_as_thick_as_a_cell_has_the_melt_of_the_interior`
    - Command: `pytest -m reference_pinned tests/interior_struct/test_held_volatiles.py --validation-plots`

## A structure with a thin melt layer holds the booked water

**Why this check exists.** Melt with much water is far lighter than the solid below it. In a cell that holds both, the density and the pressure do not follow a straight line between the levels. In 2 cells with 10 % water in the melt, a density that is linear between the levels gives a melt share that is 11 and 17 % too large. The solved planet would then hold another water mass than the booked one.

**What it tests.** The planet has 1 Earth mass. Its mantle is solid, with a molten layer below the surface that has about 0.3, 0.6, 0.9 or 1.2 % of the mantle mass, less than the outer cell of the structure. The melt holds 10 % water. The temperature profile that the solver gets belongs to the same wet planet, from a separate calculation. The solver finds the structure and the melt mass itself.

**How we know the right answer.** As in the case of the planet that grew, the solve moves no water, so the solved mantle must hold the booked mass. The same integration with steps of at most 2 km adds up its water.

**Why it matters.** A run that cools to its last per cent of melt passes through this state. Each structure update there needs a solution that holds its water.

![Held water over booked water for 4 thin melt layers](../../assets/validation/interior_struct_held_water_layer.svg#only-light){ width="80%" }
![Held water over booked water for 4 thin melt layers](../../assets/validation/interior_struct_held_water_layer_dark.svg#only-dark){ width="80%" }

The plot compares the water in the solved mantle with the booked water for the 4 layers.

**How to read the plot.** The x-axis is the mass of the molten layer in % of the mantle mass. The y-axis is the held water over the booked water. The circles ("Fine grid") are the solved structures. They must lie in the shaded band, the tolerance of 1 %. The squares ("Levels alone") show the same structures if the levels alone set the mass fractions. The levels see 1 molten level at the surface, so they count half of the outer cell as melt, whatever the thickness of the layer. The plot rounds to 0.01; the test compares the masses themselves.

??? info "Test details"
    - Reference: the booked water mass of the output row.
    - Tolerance: relative 1e-2 for the held water. The melt mass must be within 20 % of the intended layer and below the mass of the outer cell. The levels alone must miss the booked water by more than 10 % for at least 1 layer.
    - Test id: `tests/interior_struct/test_slow_held_volatiles.py::test_a_melt_layer_thinner_than_a_cell_holds_the_booked_water`
    - Command: `pytest -m reference_pinned tests/interior_struct/test_slow_held_volatiles.py --validation-plots`
