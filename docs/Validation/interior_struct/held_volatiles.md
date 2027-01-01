# Validation: the dissolved water of a wet structure

## What this page checks

Does a solved planet hold the right amount of dissolved water, also after a giant impact and when only a thin melt layer is left?

The structure module Zalmoxis spreads the booked water, which the output row puts into the mantle, over the mantle ([the dissolved mass in the structure](../../Explanations/model.md#the-dissolved-mass-in-the-structure)).
To check this, we compare a separate sum of that water with the booked water, and the melt share with the interior solver Aragog and with a separate integration.
If this part of the code (`src/proteus/interior_struct/held_volatiles.py`) is wrong, the mantle holds too much or too little water.
The radius and the gravity of the planet then belong to another composition.
Each case below says why it exists, what it tests, how we know the answer and why it matters, then shows a plot and the test details.

**Terms of this page.**

- Booked water: the mass of water that the output row puts into the mantle.
- Held water: the mass of water in the mantle of the solved structure.
- Melt fraction: the mass fraction of the rock at one place that is liquid, from 0 to 1.
- Melt share: the mean melt fraction over the mass, here of the mantle or of its outer cells.
- Melting front: the depths over which the melt fraction falls from 1 to 0.
- Levels and cells: a structure is stored at levels, tens of kilometres apart; a cell is the space between 2 levels.
- Fine grid: the small steps inside each cell on which PROTEUS takes the melt share ([how it is built](../../Explanations/model.md#how-proteus-builds-the-fine-grid)).
- Growth: the mass that a giant impact adds, relative to the mass of the planet before it.

## The structure of a planet that grew holds the booked water

**Why this check exists.** Zalmoxis takes the water as a mass fraction of the melt, not as a mass. When a giant impact adds rock, the melt mass of the new planet is not the melt mass of the output row. With the mass fraction of the row, the planet would gain water that no impactor brought.

**What it tests.** The output row describes a planet of 1 Earth mass whose melt holds 2 % water. The test solves the wet structure of this planet after it grew, in 4 cases:

- growth 5 %, melt share 1 (all molten);
- growth 50 %, melt share 0.5;
- growth 100 %, melt share 0.05;
- growth 100 %, melt share 0.7.

In the last 3 cases the mantle is partly molten: the melt fraction that sets its temperature rises from the base to the top. The solver gets no earlier structure, so it starts from the melt share of the row and must find the melt mass of the new mantle itself.

**How we know the right answer.** The solve moves no water into or out of the planet, so the solved mantle must hold the booked mass. The test integrates $4\pi r^2 \rho w$ over the radius $r$ (m), with the density $\rho$ (kg m$^{-3}$) and the water mass fraction $w$ at each step. It starts at the base of the solved mantle and computes the pressure along the way. Its steps are at most 2 km. This sum is separate from the one that PROTEUS makes on its fine grid.

**Why it matters.** The water makes the mantle less dense. The radius, the gravity and the surface pressure of a wet planet follow from the amount that the structure holds.

![Held water over booked water for 4 planets that grew](../../assets/validation/interior_struct_held_water.svg#only-light){ width="80%" }
![Held water over booked water for 4 planets that grew](../../assets/validation/interior_struct_held_water_dark.svg#only-dark){ width="80%" }

The plot compares the held water with the booked water for the 4 planets.

**How to read the plot.** Each position on the x-axis is one planet, with its growth above and the melt share of the case below. The y-axis is the held water over the booked water. Circles ("Structure") are the solved structures and must lie in the grey band, the tolerance of 1 %. Squares ("Row") use the mass fraction of the output row and lie above 1 by about the growth of the planet. The test checks this too: a check that cannot tell the 2 apart would prove nothing. The plot rounds the circles to 0.01 and the squares to 0.001; the test compares the masses themselves.

**Known limit.** The test checks the mass of the water, not the density of the mixture. The integration uses the equation of state, the melting curves and the temperature of the solve, so the test does not check these. [The surface gravity with dissolved volatiles](dissolved_volatiles.md) discusses the density of dissolved water.

??? info "Test details"
    - Reference: the booked water mass of the output row.
    - Tolerance: relative 1e-2 for the held water. With the mass fraction of the row, the excess must be more than 0.9 times the growth.
    - Test id: `tests/interior_struct/test_slow_held_volatiles.py::test_a_grown_wet_structure_holds_the_booked_water`
    - Command: `pytest -m reference_pinned tests/interior_struct/test_slow_held_volatiles.py --validation-plots`

## With a thin melt layer, the structure finds the melt share of the interior solver

**Why this check exists.** Late in the crystallization the melt is a layer below the surface, about as thick as 1 cell or thinner. A mean over the levels then sees 1 molten level and 1 that is solid or partly molten, and does not know where the layer ends. The melt would hold the wrong amount of water. A small change of the radius would also move the melt share so much that the structure solve finds no solution that holds the booked water.

**What it tests.** The test takes 1 state of a coupled run. The melt fraction is 1 down to 51 km below the surface, about 0.5 at 55 km and 0 below 68 km. This is called a melt layer of 55 km. The levels are 54 km apart, so the first level below the surface lies in this transition. PROTEUS computes the melt share on its fine grid, from the structure stored at the levels and from the temperature profile. The test then moves the surface by up to 6 km in both directions and keeps the temperature profile in place.

**How we know the right answer.** The interior solver Aragog has a finer mesh of its own near the surface and stores the melt fraction of each of its cells. Their mass-weighted mean is 1.254 %. For the shift, 1 km is 1.8 % of the thickness of the layer, so the melt share cannot move by much more than that.

**Why it matters.** The melt share sets the water mass fraction of the melt. If it is 13 % too large, the melt holds about 11 % too little water per kilogram, and the density of the outer mantle is wrong.

![Melt share against a shift of the surface radius](../../assets/validation/interior_struct_thin_melt_layer.svg#only-light){ width="80%" }
![Melt share against a shift of the surface radius](../../assets/validation/interior_struct_thin_melt_layer_dark.svg#only-dark){ width="80%" }

The plot shows the melt share of the structure while its surface moves.

**How to read the plot.** The x-axis is the shift of the surface radius in km, the y-axis the melt share of the mantle in %. The solid line ("Structure, fine grid") is the value that PROTEUS uses. It must rise smoothly and pass through the point of the interior solver ("Interior solver") at zero shift. The bar of that point is the tolerance of 2 %. The dashed line ("Mean over the levels") uses the levels alone: it is 13 % too high at zero shift and moves by up to 13 % per kilometre. This is the error that the test catches.

**Known limit.** Both melt shares use the same temperature profile and the same melting curves. The test does not check these. The test takes the density as linear between the levels, so it does not check the density from the equation of state.

??? info "Test details"
    - Reference: the mass-weighted melt fraction of the Aragog mesh in the stored state `tests/data/structure_melt/thin_melt_layer.json`.
    - Tolerance: relative 2e-2 for the melt share and for its change over 1 km. The share must also rise at each step of the shift, by more than 0.5 % per km. The mean over the levels must change by more than 10 % per km somewhere.
    - Test id: `tests/interior_struct/test_held_volatiles.py::test_a_melt_layer_as_thick_as_a_cell_has_the_melt_of_the_interior`
    - Command: `pytest -m reference_pinned tests/interior_struct/test_held_volatiles.py --validation-plots`

## A structure with a thin melt layer holds the booked water

**Why this check exists.** Melt with much water is far lighter than the solid below it. In a cell that holds both, the density and the pressure do not follow a straight line between the levels. A melt share that ignores this is wrong, and the solved planet then holds another water mass than the booked one.

**What it tests.** The planet has 1 Earth mass. Its mantle is solid below a molten layer, which is thinner than the outer cell of the structure. The melt holds about 10 % water. The test updates the structure 3 times, with a layer of 12, then 20, then 28 km. As in a run, each update takes the temperature at the radii and the pressures of the structure before it. The solver finds the structure and the melt mass itself. One update before these 3 gives the first radii and pressures.

**How we know the right answer.** As in the case of the planet that grew, the solve moves no water, so the solved mantle must hold the booked mass. The same integration with steps of at most 2 km adds up its water.

**Why it matters.** A run that cools to its last per cent of melt passes through this state. Each structure update there needs a solution that holds its water.

![Held water over booked water for 3 thin melt layers](../../assets/validation/interior_struct_held_water_layer.svg#only-light){ width="80%" }
![Held water over booked water for 3 thin melt layers](../../assets/validation/interior_struct_held_water_layer_dark.svg#only-dark){ width="80%" }

The plot compares the held water with the booked water for the 3 layers.

**How to read the plot.** The x-axis is the thickness of the molten layer in km. The y-axis is the held water over the booked water. The circles ("Fine grid") are the solved structures. They must lie in the grey band, the tolerance of 1 %. The squares ("Levels alone") show the held water if the mass fractions came from the melt fractions at the levels. The levels see 1 molten level at the surface, so they count about half of the outer cell as melt, whatever the thickness of the layer. The plot rounds to 0.01; the test compares the masses themselves.

**Known limit.** The integration uses the equation of state, the melting curves and the temperature of the solve. The test does not check these.

??? info "Test details"
    - Reference: the booked water mass of the output row.
    - Tolerance: relative 1e-2 for the held water, and less than 1e-2 of it in the solid. The melt mass must be below the mass of the outer cell. The levels alone must miss the booked water by more than 10 % for at least 1 layer.
    - Test id: `tests/interior_struct/test_slow_held_volatiles.py::test_a_melt_layer_thinner_than_a_cell_holds_the_booked_water`
    - Command: `pytest -m reference_pinned tests/interior_struct/test_slow_held_volatiles.py --validation-plots`

## The melt share of a thin melting front is that of a separate integration

**Why this check exists.** PROTEUS compares the held water with the booked water by means of its own melt share. If this share is wrong, that comparison is wrong by the same amount and shows no error. The melt share therefore needs a check of its own.

**What it tests.** The test takes the outer 108 km of a planet, with 3 levels that lie 54 km apart. Molten rock with 10 % water lies above solid rock. Going down, the temperature falls by 750 K over 2 km, and there the melt fraction falls from 1 to 0. The test puts this melting front at 12 depths from 0 to 60 km. PROTEUS gets the 3 levels and the temperature, and computes the melt share of the 2 cells on its fine grid.

**How we know the right answer.** A separate solver with adaptive steps of at most 50 m integrates the mass, the pressure and the melt mass from the surface down. The 2 calculations share the density and the melting curves, and no other code.

**Why it matters.** The melt share sets the water mass fraction of the melt, and it decides whether PROTEUS accepts a solved structure.

![Melt share against the depth of a thin melting front](../../assets/validation/interior_struct_melt_front.svg#only-light){ width="80%" }
![Melt share against the depth of a thin melting front](../../assets/validation/interior_struct_melt_front_dark.svg#only-dark){ width="80%" }

The plot shows the melt share of the 2 cells while the melting front moves down.

**How to read the plot.** The x-axis is the depth of the top of the front in km. The y-axis is the melt share of the 2 cells in %. The solid line ("Separate integration") is the right answer. The points ("Fine grid") are the values of PROTEUS and must lie on this line; the tolerance of 0.2 % is smaller than a point. The dashed line ("Mean over the levels") falls slowly while the right value rises, and the 2 lines cross. It then jumps up when the front reaches the second level at 54 km. For a front at the surface it is about 25 times the right value.

**Known limit.** The test does not check the equation of state or the melting curves, because both calculations use the same ones.

??? info "Test details"
    - Reference: `tests/helpers/_melt_cells.py`, an integration with the Runge-Kutta solver of SciPy.
    - Tolerance: relative 2e-3 for the melt share. For the fronts at 0 to 20 km depth, the mean over the levels must be off by more than 50 %.
    - Test id: `tests/interior_struct/test_slow_held_volatiles.py::test_the_melt_share_of_a_thin_front_is_that_of_a_separate_integration`
    - Command: `pytest -m reference_pinned tests/interior_struct/test_slow_held_volatiles.py --validation-plots`

## The tests of this page

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/interior_struct/test_slow_held_volatiles.py::test_a_grown_wet_structure_holds_the_booked_water` | Mass conservation: the booked mass, against an integration of $4\pi r^2 \rho w$ over radius | Slow tier. 4 wet Zalmoxis structures with a growth of 5 to 100 % and a melt share of 0.05 to 1. The held water agrees with the booked water within 1 %. | 2026-12-27 |
| `tests/interior_struct/test_held_volatiles.py::test_a_melt_layer_as_thick_as_a_cell_has_the_melt_of_the_interior` | Cross-code check: the melt share of Aragog on its own mesh | Unit tier. 1 stored state of a coupled run with a melt layer of 55 km and levels 54 km apart. The melt share agrees within 2 %, and a shift of the radius by 1 km moves it by less than 2 %. | 2026-12-27 |
| `tests/interior_struct/test_slow_held_volatiles.py::test_a_melt_layer_thinner_than_a_cell_holds_the_booked_water` | Mass conservation: the booked mass, against an integration of $4\pi r^2 \rho w$ over radius | Slow tier. 3 updates of a wet Zalmoxis structure, with a molten layer of 12, 20 and 28 km and about 10 % water in the melt. The held water agrees with the booked water within 1 %. | 2026-12-28 |
| `tests/interior_struct/test_slow_held_volatiles.py::test_the_melt_share_of_a_thin_front_is_that_of_a_separate_integration` | Separate method: an adaptive integration of the mass, the pressure and the melt mass over radius | Slow tier. A melting front of 2 km at 12 depths from 0 to 60 km, with levels 54 km apart. The melt share agrees within 0.2 %. | 2026-12-28 |
