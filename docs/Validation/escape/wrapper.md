# escape/wrapper.py Validation

## What this page checks

This page checks how a planet loses its atmosphere in a PROTEUS run. The escape step (`src/proteus/escape/wrapper.py`) takes mass from the volatile elements, and the outgassing module then gives the new surface pressure. Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. If this part is wrong, a planet keeps an atmosphere that escape has already taken, or loses it at the wrong time. The [energy-limited rate](dispatcher.md) has its own page.

## The surface pressure of a planet that loses its atmosphere

**Why this check exists.** A run ends when the surface pressure falls to the stop pressure, `params.stop.escape.p_stop`. The code treats an element below the [mass threshold](../../Explanations/outgas.md#the-mass-threshold-of-a-thin-atmosphere) as absent. If this threshold is too high for a thin atmosphere, escape halts above the stop pressure and the run never ends there. It can also delete a visible part of the atmosphere, and the run then ends too early.

**What it tests.** The planet has 1 Earth mass, a frozen mantle and trace amounts of H, C, N and S. All its volatiles are in the atmosphere, which starts at 0.18 bar. Escape asks for a constant rate $F$ = 3 $\times$ 10$^7$ kg s$^{-1}$, and the run stops at 0.001 bar. The test compares the fall of the pressure $P$ in each step with

$$\frac{\mathrm{d}P}{\mathrm{d}t} = -\frac{F\,g}{4\pi R^2},$$

with the surface gravity $g$ and the interior radius $R$.

**How we know the right answer.** The surface pressure of a thin atmosphere is its weight divided by the surface area. The law follows from this alone, so it needs no other code. The step cap must not change the answer. Escape removes at most 25 % of the reservoir in 1 step, so once $F$ asks for more than this, the code makes each step only as long as $F$ needs to remove 25 % of the mass that is left. The law holds on these steps too, and the pressure then gives the time of each row.

**Why it matters.** The time at which a rocky planet loses its atmosphere is a result of a run, and it sets when the surface can cool to its bare-rock temperature.

![Surface pressure of a planet that loses its atmosphere against time, with the loss law](../../assets/validation/escape_wrapper_loss_law.svg#only-light){ width="80%" }
![Surface pressure of a planet that loses its atmosphere against time, with the loss law](../../assets/validation/escape_wrapper_loss_law_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the time in years, and the y-axis is the surface pressure in bar on a logarithmic scale. The circles are the rows of the PROTEUS run, from the last one before escape starts. The solid line is the law. The dotted line is the stop pressure. A pass means that all circles lie on the solid line, and that only the last circle is below the dotted line. Near the end the circles come closer together in time, where each step removes 25 % of the atmosphere.

**Known limit.** The case has no melt. Over a molten mantle, dissolved gas replaces part of the lost gas, and the pressure falls more slowly than the law.

??? info "Test details"
    - Reference: hydrostatic weight of a thin atmosphere (analytical).
    - Tolerance: relative 1e-10 on the slope of each step, on the time of each row, and on the 75 % of the pressure that a step at the limit leaves. Relative 1e-9 on each step limit against 25 % of the pressure over the law. The weight over the disc $\pi R^2$, 4 times the slope, must miss by more than 70 %.
    - Test id: `tests/integration/test_integration_thin_atmosphere.py::test_the_pressure_of_a_frozen_planet_follows_the_loss_law`
    - Command: `pytest -m reference_pinned tests/integration/test_integration_thin_atmosphere.py --validation-plots`
    - Last compared: 23 December 2026.
