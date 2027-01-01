# Validation: long steps with a heat loss that follows the magma temperature

## What this page checks

PROTEUS takes the heat loss of a time step from one solution of the atmosphere. With `interior_energetics.surface_flux_law = "follow"` (`follow` below) the heat loss of the mantle falls as the magma cools inside the step. The default, `held`, keeps one value over the whole step. We check that a planet with long steps and `follow` cools like a reference run with short steps that does not use the law. If this fails, the length of the time steps decides how fast a magma ocean freezes. The case below gives the reason, the setup, the reference and a plot.

[Heat loss of the mantle during a step](../../Explanations/surface_heat_loss.md) explains the law. The slope that it uses has [its own page](../atmos_clim/flux_slope.md), and Aragog checks the law alone against exact solutions.

## Source under test

`src/proteus/interior_energetics/surface_flux_law.py` gives the law to Aragog in `src/proteus/interior_energetics/aragog.py`, with the slope from `src/proteus/atmos_clim/flux_slope.py`.

## Tests

| Test | Reference | What it checks |
|---|---|---|
| `test_slow_surface_flux_law::test_long_steps_with_the_law_follow_the_planet_with_short_steps` | The same planet with steps of at most 25 yr | Magma temperature within 5 K after 10 kyr, heat lost within 1 %, no warming |

## A coupled planet with long steps

**Why this check exists.** The tests of Aragog use simple atmospheres and 1 layer or 1 column. A real run also has a surface layer that freezes, a melt fraction that falls, a gas that changes, and a time step that PROTEUS chooses. Only a coupled run shows if the law still holds then.

**What it tests.** The planet of the [tutorial](../../Tutorials/surface_heat_loss_steps.md) has 1 Earth mass and a grey AGNI atmosphere. It starts partly molten and cools for 20 kyr. The heat loss falls from 49 000 to about 3500 W m$^{-2}$, and the surface freezes after about 6 kyr. With `follow` the run takes 51 rows with steps of up to 1800 yr. The step to the row at 10.8 kyr is short, because it ends where the lowest mantle cell reaches a [melt level](../../Explanations/coupling_loop.md#rows-while-the-base-of-the-mantle-freezes). Its magma temperature and heat loss must agree with those of the same planet with short steps.

**How we know the right answer.** When a step is short, the flux hardly changes inside it, and it does not matter how it changes. We therefore run the planet with the held heat loss and steps of at most 25 yr. This run does not use the law or its slope, so it is an independent reference. With steps of 100 yr its magma temperature differs by less than 2 K after 10 kyr, so the reference has converged there.

Each cell of the table gives the magma temperature and the heat lost since the start in 10$^{15}$ J m$^{-2}$. Between 2 rows of a run both are interpolated linearly in time.

| Time | 25 yr steps | `follow`, long steps | `held`, long steps |
|---|---|---|---|
| 1 kyr | 1802 K, 0.95 | 1803 K, 0.94 | 1801 K, 0.97 |
| 5 kyr | 1694 K, 3.86 | 1693 K, 3.85 | 1684 K, 3.93 |
| 10 kyr | 1249 K, 5.44 | 1250 K, 5.43 | 1231 K, 5.45 |
| 15 kyr | 1202 K, 6.20 | 1202 K, 6.20 | 1143 K, 6.21 |
| 20 kyr | 1163 K, 6.81 | 1163 K, 6.81 | 1179 K, 6.81 |

With long steps and the same rule for the step length, the `held` run is up to 75 K off after 10 kyr. Its magma temperature also turns back between rows.

**Why it matters.** The gas that leaves the melt, and the moment at which the surface freezes, depend on the magma temperature.

![Magma temperature with long and short steps](../../assets/validation/interior_energetics_surface_flux_law.svg#only-light){ width="80%" }
![Magma temperature with long and short steps](../../assets/validation/interior_energetics_surface_flux_law_dark.svg#only-dark){ width="80%" }

**How to read the plot.** Panel (a) shows the magma temperature $T_\mathrm{magma}$ in K against time in kyr. The thick line is the run with 25 yr steps. The dots are the rows of the 2 runs with long steps, `follow` and `held`. Panel (b) shows their difference in magma temperature from the thick line after 10 kyr. The band is the limit of 5 K. All dots of `follow` must lie inside it, and `held` must leave it.

**Known limit.** The limit of 5 K applies only after 10 kyr. Before that, between 5 and 7 kyr, the surface freezes and the heat loss falls by a factor of 2.5. The law is a straight line through the flux of 1 atmosphere solve, so it is less exact there. For a short time `follow` is up to 12 K off, and held steps of 100 yr are up to 41 K off.

In the first 200 yr the magma cools by 1.3 K per year on average, and by 2 K per year at the start. The reference holds its heat loss over 25 yr, so it loses 2.6 % too much heat in this time. The heat lost at later times includes this error; at 20 kyr it is 0.1 % of the heat lost.

??? info "Test details"
    - Reference: the rows in `tests/validation/data/surface_flux_law/grey_planet_20kyr.csv`, from `input/tutorials/tutorial_heat_loss.toml` with `surface_flux_law = "held"`, `params.dt.initial`, `minimum` and `maximum` = 25, `params.dt.maximum_rel = 0` and `params.stop.iters.maximum = 810`, up to 20 kyr. The file also holds the `held` run with long steps. The test makes the `follow` run. The plot is drawn from the rows of this run in the file, because the last digits of a run differ between Linux and macOS.
    - Tolerance: 5 K in the magma temperature of each row after 10 kyr (measured 0.4 K) and 1 % in the heat lost at 10, 15 and 20 kyr (measured 0.04 %). The magma temperature must not rise by more than 1 K in any step. The run must have the same rows as the stored `follow`: the magma temperature within 0.05 K, the time, the heat loss of the step and the heat lost so far within 0.1 %. The stored rows come from Linux. Between Linux and macOS a run differs by at most 0.03 K, and by at most 0.01 % in the heat loss of each step (measured with Aragog 287093da, which has no rows at melt levels, and CALLIOPE 26.12.23). The differences for held steps of 100 yr are also from CALLIOPE 26.12.23. After a change of the model that moves the run by more, write the new rows into the file and make the plot again. The stored `held` run must be off by more than 45 K, so the limit tells the 2 laws apart.
    - Test id: `tests/interior_energetics/test_slow_surface_flux_law.py::test_long_steps_with_the_law_follow_the_planet_with_short_steps`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest -m reference_pinned tests/interior_energetics/test_slow_surface_flux_law.py --validation-plots`
    - Last compared: 28 December 2026. The table and the plot are from this comparison.
