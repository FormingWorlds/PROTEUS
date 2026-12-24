# Validation: separation of melt and crystals (Aragog)

## What this page checks

This page checks how melt and crystals separate in the mantle of a coupled PROTEUS run with the interior module Aragog.
In a mush, a mixture of crystals and melt, the crystals sink and the melt rises, and the melt carries latent heat upward.
Validation here means that we run the code on a case where another source gives the right answer.
The test then checks that the code gives that answer within a stated tolerance.
Here the right answer comes from a separate solution of the same problem, and from limits that follow from the physics.
If this part of the code is wrong, a mush can heat a clear magma ocean that has no crystals to give in return, and the planet cools too slowly.
Each case below says why the check exists, what it tests, how we know the right answer and why it matters.
The box "Test details" at the end of each case gives the reference, the tolerance, the test id and the command.
The [validation page of Aragog](https://proteus-framework.org/aragog/Validation/separation_flux.html) checks the same flux on single columns.

**Terms of this page.**

- Cell and face: the interior solver divides the mantle into cells, thin spherical shells; a face lies between 2 cells.
- Melt fraction $x$: the mass share of melt in a cell, from 0 (solid) to 1 (clear melt without crystals).
- Flux law $j(x)$: the mass flux of the melt against the crystals at the pressure of a face, in kg m$^{-2}$ s$^{-1}$. It is 0 at $x = 0$ and at $x = 1$ and has 1 peak in between. The heat flux is $j$ times the latent heat.

The table lists the tests, with the reference and the date of the last comparison.

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/interior_energetics/test_separation_flux_validation.py::test_the_flux_at_the_deposit_is_the_solution_of_the_two_cell_problem` | Separate solution of the 2-cell problem: the lowest or the highest value of the flux law at 16,385 melt fractions between the 2 cells | The heat flux of Aragog matches it to 0.1 W m$^{-2}$ on 2 states of a coupled run, with the 2 melt fractions exchanged, and for cells on 1 side of the peak. In the 2 states the law at the mean melt fraction gives more than 300 W m$^{-2}$ too much. | 2026-12-23 |
| `tests/interior_energetics/test_separation_flux_runs.py::test_separation_never_heats_the_clear_magma_of_a_coupled_run` | Upper bound on the entropy of the clear magma, and zero flux out of a cell without the phase | In 2 coupled runs no cell loses a phase that it does not hold, and each step with a clear top above a mush ends at most 0.1 J kg$^{-1}$ K$^{-1}$ above the bound. With the flux at the face state such cells lose more than 1 kW m$^{-2}$. | 2026-12-23 |

## Flux at the top of a mush

**Why this check exists.** Crystals collect at the base of a magma ocean, and the melt between them rises. The flux at the top of this deposit follows from the melt fractions of both cells at the face. Where the melt fraction rises upward, a flux that uses only their mean is too large when the mean lies near the peak of the flux law.

**What it tests.** Two states come from a coupled run of a planet of 1 Earth mass at 3.16 au, with 1 ocean of water and the oxygen fugacity of the iron-wüstite buffer, at 39,392 and 39,655 yr. In both, a mush with a melt fraction of 0.8 lies below a cell with a melt fraction of 0.91, at a pressure of 3 GPa. The test gives the entropies of the 2 cells, the equation-of-state tables of the run and the settings of the run to Aragog, and compares the heat flux that separation adds between the cells with the reference.

**How we know the right answer.** The flux law $j(x)$ is the mass flux; times the latent heat of melting it is a heat flux in W m$^{-2}$. The solution of the conservation law for 2 cells is given by Bürger et al. (2012)[^cite-buerger2012] in their Eq. 9. Where the melt fraction rises upward, as here, it is the lowest value of $j(x)$ between the 2 melt fractions. Where the melt fraction falls upward, it is the highest value.

- **The 2 states.** The NumPy version of the flux law of Aragog, taken at 16,385 melt fractions between the cells, is lowest at the lower cell: 1,649.88 and 1,582.43 W m$^{-2}$. The flux under test comes from the JAX version, which searches only the peak and then takes the law at the 2 cells or at the peak. It lies 0.02 W m$^{-2}$ lower.
- **The melt fractions exchanged.** The highest value of the law then lies at its peak between the 2 cells, 2,051 and 2,058 W m$^{-2}$. The law at either cell gives at most about 1,652 and 1,708 W m$^{-2}$.
- **Cells on 1 side of the peak.** The melt fractions 0.70 and 0.80, 0.80 and 0.75, 0.88 and 0.94, 0.95 and 0.90 (lower cell first) do not include the peak at about 0.852. The solution is then the law at the lower cell (first 2 pairs) or at the upper cell (last 2 pairs).
- **A clear upper cell.** The law is 0 for clear melt, so the flux must be 0, although the law at the lower cell is still above 1,000 W m$^{-2}$.
- **The outer faces.** Separation must add exactly 0 there, because no melt and no crystals pass the core or the surface.

Both versions of the law read the melt and crystal properties from the same tables. So this case checks the choice of the flux and not the properties.

**Why it matters.** The heat that leaves the deposit sets how fast it cools and grows. The flux at the mean melt fraction is 2,050 and 2,057 W m$^{-2}$, 24 and 30 % more.

![Heat flux of separation against the melt fraction at the face, with the 2 cells, the 2-cell solution and the flux of Aragog](../../assets/validation/interior_energetics_separation_flux_deposit.svg#only-light){ width="80%" }
![Heat flux of separation against the melt fraction at the face, with the 2 cells, the 2-cell solution and the flux of Aragog](../../assets/validation/interior_energetics_separation_flux_deposit_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x axis is the melt fraction and the y axis the heat flux at the face in W m$^{-2}$, for the state at 39,655 yr. The line is the flux law. The circles are the melt fractions of the 2 cells, and the square is the law at their mean. The dashed line is the reference. A pass is a cross within 0.1 W m$^{-2}$ of the dashed line, closer than the plot can show. The cross is also on the circle of the lower cell, because the law is lowest there.

??? info "Test details"
    - Reference: the lowest value of the flux law at 16,385 melt fractions between the 2 cells, 1649.8816 and 1582.4343 W m$^{-2}$; with the melt fractions exchanged the highest value, which the test takes from the law.
    - Tolerance: 0.1 W m$^{-2}$ for the flux between the cells, exactly 0 at the outer faces, $10^{-9}$ for the melt fractions of the cells.
    - Discrimination: in the 2 states the law at the mean melt fraction gives more than 300 W m$^{-2}$ above the reference. With the melt fractions exchanged the mean is close to the reference (1.2 and 0.2 W m$^{-2}$ below it), and there a flux that takes the lower value of the law at the 2 cells, or that exchanges the cells, fails. On 1 side of the peak a flux that always takes the peak fails.
    - Data: `tests/data/separation_flux/two_cells.npz`, written by `tools/verification/separation_flux/two_cells.py`.
    - Test id: `tests/interior_energetics/test_separation_flux_validation.py::test_the_flux_at_the_deposit_is_the_solution_of_the_two_cell_problem`
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_separation_flux_validation.py --validation-plots`

## The clear magma of a coupled run

**Why this check exists.** The melt above the crystals of a magma ocean is clear for most of its life. If the mush below could take crystals out of this melt, the latent heat would warm it from below. The surface would then stay hot while the planet loses heat, and the atmosphere would keep the wrong temperature and mass.

**What it tests.** The test reads 4 stored PROTEUS runs of 2 planets of 1 Earth mass. Each planet runs once with the flux of the 2 cells and once with the flux at the melt fraction of the face. In all 4 runs the chemical mixing flux is off.

- The oxidised planet has 10 oceans of hydrogen, lies at 0.737 au and has an oxygen fugacity 5 log units above the iron-wüstite buffer. Both runs continue the same stored state at 84.5 kyr and end at 165 kyr.
- The cold planet has 1 ocean, lies at 3.16 au and is at the buffer. Both runs start from a melted planet and end at 46 kyr.

The test checks the separation flux at every face after each step. It checks the entropy of the top cell after each step that ends with clear melt over a mush.

**How we know the right answer.** Separation gives nothing to a clear cell from below, because no crystals can leave it. Convection carries heat only out of a cell with a higher entropy. So the entropy of a clear top cell has an upper bound at the end of each step. It is the larger of 2 values: the liquidus entropy of the highest mush cell at the end of the step, and the largest entropy at the start of the step in the cells above that mush cell. Internal heating and conduction also warm the magma, by less than 0.003 J kg$^{-1}$ K$^{-1}$ in a step of these runs, which the tolerance covers. And a flux that takes crystals out of a clear cell, or melt out of a solid cell, must be exactly 0.

**Why it matters.** The surface temperature of a magma ocean sets the outgassing and the climate of the young planet. On the oxidised planet the 2 fluxes give temperatures of the top cell that differ by up to 246 K at the same time (linear interpolation between the outputs). With the flux at the face state its magma warms in 10 of the 39 steps after the first, by up to 49 K in 1 step; with the flux of the 2 cells it cools in each of its 49 steps after the first. In the first step both runs warm by about 51 K; the stored state comes from a run with the mixing flux, which these 2 runs switch off. On the cold planet they agree within 0.13 K, although the flux at the face state takes a missing phase there too.

![Temperature of the magma and distance of its entropy to the bound against time, for the oxidised planet with both fluxes](../../assets/validation/interior_energetics_separation_flux_oxidised.svg#only-light){ width="80%" }
![Temperature of the magma and distance of its entropy to the bound against time, for the oxidised planet with both fluxes](../../assets/validation/interior_energetics_separation_flux_oxidised_dark.svg#only-dark){ width="80%" }

![Temperature of the magma and distance of its entropy to the bound against time, for the cold planet with both fluxes](../../assets/validation/interior_energetics_separation_flux_cold.svg#only-light){ width="80%" }
![Temperature of the magma and distance of its entropy to the bound against time, for the cold planet with both fluxes](../../assets/validation/interior_energetics_separation_flux_cold_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x axis is the time in kyr. The upper panel shows the temperature of the top cell in K. The middle panel shows the excess: the entropy of this cell minus its bound, in J kg$^{-1}$ K$^{-1}$. The lower panel shows the largest separation flux that takes a phase out of a cell that does not hold it, in kW m$^{-2}$. The solid line is the run with the flux of the 2 cells, and the dashed line the run with the flux at the face state. A pass is a solid line that stays at most 0.1 J kg$^{-1}$ K$^{-1}$ above 0 in the middle panel and at exactly 0 in the lower panel. The dashed line also stays below 0 in the middle panel. The lower panel tells the 2 fluxes apart: the dashed line reaches 3.5 kW m$^{-2}$ (oxidised) and 2.5 kW m$^{-2}$ (cold).

**Known limits.** The 2 planets have 1 Earth mass, crystals of 1 mm and no mixing flux. The test measures the stored runs and does not run PROTEUS. A clear layer that grows downward can warm without an error, so the test of the physics is the bound, and not that the magma cools in each step.

??? info "Test details"
    - Reference: the upper bound on the entropy of the clear magma, and the exact identity $j(0) = j(1) = 0$.
    - Tolerance: 0.1 J kg$^{-1}$ K$^{-1}$ above the bound (measured: the largest excess is −3.4 and −13.4 J kg$^{-1}$ K$^{-1}$ over 50 and 92 steps); exactly 0 for the flux of a missing phase. The number of steps, the number of steps with a flux, the end, the largest separation flux and the last temperature of each run are pinned, with the largest temperature difference between the 2 runs of a planet, so that a stored run without a separation flux fails.
    - Discrimination: the runs with the flux at the face state take more than 1,000 W m$^{-2}$ out of cells that lack the phase. After the first step the oxidised magma then gains more than 20 J kg$^{-1}$ K$^{-1}$ in 1 step (measured 44), and with the flux of the 2 cells the entropy falls in each step, which is a result of these runs and not a law.
    - Data: `tests/data/separation_flux/clear_magma.npz`, written by `tools/verification/separation_flux/clear_magma.py` from the runs of `oxidised.toml` and `cold.toml` in the same folder.
    - Test id: `tests/interior_energetics/test_separation_flux_runs.py::test_separation_never_heats_the_clear_magma_of_a_coupled_run`
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_separation_flux_runs.py --validation-plots`

[^cite-buerger2012]: R. Bürger, S. Diehl, S. Farås, I. Nopens, *[On reliable and unreliable numerical methods for the simulation of secondary settling tanks in wastewater treatment](https://doi.org/10.1016/j.compchemeng.2012.02.016)*, Computers & Chemical Engineering, 41, 93-105, 2012.
