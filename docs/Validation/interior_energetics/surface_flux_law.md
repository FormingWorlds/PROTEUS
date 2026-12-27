# Validation: long steps with a heat loss that follows the surface

## What this page checks

PROTEUS solves the atmosphere once per time step. With `interior_energetics.surface_flux_law = "follow"` the mantle does not lose heat at this one value over the whole step: the heat loss falls while the magma cools. This page checks that a planet with long steps then cools like the same planet with short steps. If this fails, the length of the time steps decides how fast a magma ocean freezes.

[Heat loss of the mantle during a step](../../Explanations/surface_heat_loss.md) explains the law. The slope that it uses has [its own page](../atmos_clim/flux_slope.md), and Aragog checks the law alone against exact solutions.

## Source under test

`src/proteus/interior_energetics/surface_flux_law.py` gives the law to Aragog in `src/proteus/interior_energetics/aragog.py`, with the slope from `src/proteus/atmos_clim/flux_slope.py`.

## Tests

| Test | Reference | What it checks |
|---|---|---|
| `test_slow_surface_flux_law::test_long_steps_with_the_law_follow_the_planet_with_short_steps` | The same planet with steps of at most 25 yr | Magma temperature within 5 K after 10 kyr, heat lost within 1 %, no warming |

## A coupled planet with long steps

**Why this check exists.** The tests of Aragog use simple atmospheres and 1 layer or 1 column. A real run also has a surface layer that freezes, a melt fraction that falls, a gas that changes, and a time step that PROTEUS chooses. Only a coupled run shows if the law still holds then.

**What it tests.** The planet of the [tutorial](../../Tutorials/surface_heat_loss_steps.md) has 1 Earth mass and a grey AGNI atmosphere. It starts partly molten and cools for 20 kyr. The heat loss falls from 49 000 to about 3500 W m$^{-2}$, and the surface freezes after about 6 kyr. The run takes 49 rows with steps of up to 1810 yr.

**How we know the right answer.** When a step is short, the flux hardly changes inside it, and it does not matter how it changes. We therefore run the planet with the held heat loss and steps of at most 25 yr. This run does not use the law or its slope, so it is an independent reference. With steps of 100 yr its magma temperature differs by less than 2 K after 10 kyr, so the reference has converged there.

| Time | 25 yr steps | `follow`, long steps | `held`, long steps |
|---|---|---|---|
| 1 kyr | 1802 K, 0.95 | 1803 K, 0.94 | 1801 K, 0.97 |
| 5 kyr | 1695 K, 3.86 | 1693 K, 3.85 | 1684 K, 3.93 |
| 10 kyr | 1249 K, 5.44 | 1250 K, 5.43 | 1231 K, 5.45 |
| 15 kyr | 1202 K, 6.20 | 1202 K, 6.20 | 1174 K, 6.21 |
| 20 kyr | 1163 K, 6.81 | 1163 K, 6.81 | 1157 K, 6.81 |

Each cell gives the magma temperature and the heat lost since the start in 10$^{15}$ J m$^{-2}$, linear in time between the rows.

**Why it matters.** With the held heat loss and the same rule for the step length, the magma temperature is up to 73 K off after 10 kyr and turns back in 1 of 3 rows. The gas that leaves the melt and the moment at which the surface freezes depend on this temperature.

![Magma temperature with long and short steps](../../assets/validation/interior_energetics_surface_flux_law.svg#only-light){ width="80%" }
![Magma temperature with long and short steps](../../assets/validation/interior_energetics_surface_flux_law_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The horizontal axis is the time in kyr. Panel (a) shows the magma temperature $T_\mathrm{magma}$ in K. The thick line is the run with 25 yr steps. The dots are the rows of the 2 runs with long steps, with the heat loss that follows the surface (`follow`) and the one that PROTEUS holds over each step (`held`). Panel (b) shows the difference of their magma temperature from the thick line after 10 kyr. The band is the limit of 5 K. All dots of `follow` must lie inside it, and `held` must leave it.

**Known limit.** While the surface freezes, between 5 and 7 kyr, the heat loss falls by a factor of 2.5. A line through 1 value is then less exact, and the law is up to 13 K off for a short time. Held steps of 100 yr are up to 41 K off there. The first 200 yr do not count either: the magma then cools by about 1 K per year, and the reference, which holds its heat loss over 25 yr, itself loses up to 3 % too much heat.

??? info "Test details"
    - Reference: the rows in `tests/validation/data/surface_flux_law/grey_planet_20kyr.csv`, from `input/tutorials/tutorial_heat_loss.toml` with `surface_flux_law = "held"`, `params.dt.initial`, `minimum` and `maximum` = 25 and `params.dt.maximum_rel = 0`. The file also holds the 2 runs with long steps, from which the plot is drawn.
    - Tolerance: 5 K in the magma temperature of each row after 10 kyr (measured 0.4 K) and 1 % in the heat lost at 10, 15 and 20 kyr (measured 0.04 %). The magma temperature must not rise by more than 1 K in any step. The held run must be off by more than 45 K.
    - Test id: `tests/interior_energetics/test_slow_surface_flux_law.py::test_long_steps_with_the_law_follow_the_planet_with_short_steps`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest -m reference_pinned tests/interior_energetics/test_slow_surface_flux_law.py --validation-plots`
