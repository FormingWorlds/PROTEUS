# Validation: long steps with a heat loss that follows the surface

## What this page checks

PROTEUS solves the atmosphere once per time step. With `interior_energetics.surface_flux_law = "follow"` (`follow` below) the heat loss of the mantle falls as the magma cools inside the step. With the default, `held`, it keeps one value over the whole step. Validation means comparing the code with an answer that we know in another way. Here a planet with long steps and `follow` must cool like the same planet with short steps. If it fails, the length of the time steps decides how fast a magma ocean freezes.

[Heat loss of the mantle during a step](../../Explanations/surface_heat_loss.md) explains the law. The slope that it uses has [its own page](../atmos_clim/flux_slope.md), and Aragog checks the law alone against exact solutions.

## Source under test

`src/proteus/interior_energetics/surface_flux_law.py` gives the law to Aragog in `src/proteus/interior_energetics/aragog.py`, with the slope from `src/proteus/atmos_clim/flux_slope.py`.

## Tests

| Test | Reference | What it checks |
|---|---|---|
| `test_slow_surface_flux_law::test_long_steps_with_the_law_follow_the_planet_with_short_steps` | The same planet with steps of at most 25 yr | Magma temperature within 5 K after 10 kyr, heat lost within 1 %, no warming |
| `test_surface_flux_law_smoke::test_a_real_step_books_the_mean_of_its_law` | The law at the start and at the end of 1 Aragog step | The booked mean flux lies between them, and a mean that is 0.01 % off stops the run |

## A coupled planet with long steps

**Why this check exists.** The tests of Aragog use simple atmospheres and 1 layer or 1 column. A real run also has a surface layer that freezes, a melt fraction that falls, a gas that changes, and a time step that PROTEUS chooses. Only a coupled run shows if the law still holds then.

**What it tests.** The planet of the [tutorial](../../Tutorials/surface_heat_loss_steps.md) has 1 Earth mass and a grey AGNI atmosphere. It starts partly molten and cools for 20 kyr. The heat loss falls from 49 000 to about 3500 W m$^{-2}$, and the surface freezes after about 6 kyr. The run takes 50 rows with steps of up to 1800 yr.

**How we know the right answer.** When a step is short, the flux hardly changes inside it, and it does not matter how it changes. We therefore run the planet with the held heat loss and steps of at most 25 yr. This run does not use the law or its slope, so it is an independent reference. With steps of 100 yr its magma temperature differs by less than 2 K after 10 kyr, so the reference has converged there. Step 8 of the [tutorial](../../Tutorials/surface_heat_loss_steps.md) shows how to make this run.

Each cell of the table gives the magma temperature and the heat lost since the start in 10$^{15}$ J m$^{-2}$, linear in time between the rows.

| Time | 25 yr steps | `follow`, long steps | `held`, long steps |
|---|---|---|---|
| 1 kyr | 1802 K, 0.95 | 1803 K, 0.94 | 1801 K, 0.97 |
| 5 kyr | 1695 K, 3.86 | 1693 K, 3.85 | 1684 K, 3.93 |
| 10 kyr | 1249 K, 5.44 | 1250 K, 5.43 | 1231 K, 5.45 |
| 15 kyr | 1202 K, 6.20 | 1202 K, 6.20 | 1174 K, 6.21 |
| 20 kyr | 1163 K, 6.81 | 1163 K, 6.81 | 1157 K, 6.81 |

With long steps and the same rule for the step length, the `held` run is up to 73 K off after 10 kyr. Its magma temperature also turns back between rows.

**Why it matters.** The gas that leaves the melt, and the moment at which the surface freezes, depend on the magma temperature.

![Magma temperature with long and short steps](../../assets/validation/interior_energetics_surface_flux_law.svg#only-light){ width="80%" }
![Magma temperature with long and short steps](../../assets/validation/interior_energetics_surface_flux_law_dark.svg#only-dark){ width="80%" }

**How to read the plot.** Panel (a) shows the magma temperature $T_\mathrm{magma}$ in K against time in kyr. The thick line is the run with 25 yr steps. The dots are the rows of the 2 runs with long steps, `follow` and `held`. Panel (b) shows their difference in magma temperature from the thick line after 10 kyr. The band is the limit of 5 K. All dots of `follow` must lie inside it, and `held` must leave it.

**Known limit.** While the surface freezes, between 5 and 7 kyr, the heat loss falls by a factor of 2.5. A line through 1 value is then less exact. For a short time `follow` is up to 13 K off, and held steps of 100 yr are up to 41 K off.

The first 200 yr are also outside this check. The magma then cools by about 1 K per year. The reference holds its heat loss over 25 yr, so it loses up to 3 % too much heat there.

??? info "Test details"
    - Reference: the rows in `tests/validation/data/surface_flux_law/grey_planet_20kyr.csv`, from `input/tutorials/tutorial_heat_loss.toml` with `surface_flux_law = "held"`, `params.dt.initial`, `minimum` and `maximum` = 25 and `params.dt.maximum_rel = 0`. The file also holds the `held` run with long steps. The test makes the `follow` run and draws it.
    - Tolerance: 5 K in the magma temperature of each row after 10 kyr (measured 0.4 K) and 1 % in the heat lost at 10, 15 and 20 kyr (measured 0.04 %). The magma temperature must not rise by more than 1 K in any step. The stored `held` run must be off by more than 45 K, so the limit tells the 2 laws apart.
    - Test id: `tests/interior_energetics/test_slow_surface_flux_law.py::test_long_steps_with_the_law_follow_the_planet_with_short_steps`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest -m reference_pinned tests/interior_energetics/test_slow_surface_flux_law.py --validation-plots`
    - Last compared: 27 December 2026.
