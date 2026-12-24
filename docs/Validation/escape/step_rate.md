# escape/step_rate.py Validation

## What this page checks

This page checks the mass that escape takes in one step of a PROTEUS run (`src/proteus/escape/step_rate.py`). The escape rate changes while a step runs, for example because the star fades. Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. If this part is wrong, the mass of the atmosphere depends on the length of the steps. The rule itself is in [The escape rate over a step](../../Explanations/outgas.md#the-escape-rate-over-a-step).

## The error of the escaped mass falls with the square of the step

**Why this check exists.** A step can take its loss from the rate at its end (`escape.step_rate = "end"`) or from the mean of its 2 rates (`"mean"`). If the code took the wrong row as the start of the step, the mean would be no better than the end rate.

**What it tests.** The planet loses mass at a rate $r_0\,e^{-t/\tau}$, with $r_0$ = 10$^6$ kg s$^{-1}$ and $\tau$ = 1 Myr. The test runs the escape step once over a length $\Delta t$ from 0.01 to 1 $\tau$ and reads the escaped mass. It repeats this for 1 step of 5 $\tau$, which does not resolve the rate. A second test uses a rate that falls on a straight line to 0 over 5 steps of different lengths. Both tests prescribe the bulk rate and check the total mass. The share of each element has its own unit tests.

**How we know the right answer.** Both rates have an exact integral over time. The mean of 2 rates is the trapezoid rule. Its relative error for the exponential rate is $\Delta t^2/(12\tau^2)$ for a short step, and that of the end rate is $\Delta t/(2\tau)$. The trapezoid rule has no error for a straight line. For the step of 5 $\tau$, the exact integral gives an error of +153.4 % for the mean and -96.6 % for the end rate, so neither setting replaces a short step.

**Why it matters.** Old planets evolve slowly, so a run takes steps of 0.1 to 1 Myr. An error in the loss of each step adds up over the run and changes when the planet loses its atmosphere.

![Relative error of the escaped mass against the length of the step, for the end rate and the mean rate](../../assets/validation/escape_step_rate_order.svg#only-light){ width="80%" }
![Relative error of the escaped mass against the length of the step, for the end rate and the mean rate](../../assets/validation/escape_step_rate_order_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the length of the step divided by $\tau$. The y-axis is the relative error of the escaped mass, without its sign. Both axes are logarithmic. The circles are the code with the end rate, which loses too little mass. The squares are the code with the mean rate, which loses too much. The lines are the 2 laws for a short step. A pass means that the squares lie on the dashed line and the circles follow the solid line. At $\Delta t = \tau$ the circle lies below the solid line, because the law holds for short steps only.

??? info "Test details"
    - Reference: integrals of an exponential and of a straight line (analytical), and the error of the trapezoid rule.
    - Tolerance: slopes 2 and 1 within 0.05; error of the mean within 1 % of $\Delta t^2/(12\tau^2)$ up to 0.3 $\tau$; relative 1e-12 for the straight line, which the end rate must miss by more than 10 %; 1e-4 on both errors for the step of 5 $\tau$.
    - Test ids: `tests/escape/test_step_rate.py::test_the_error_of_the_escaped_mass_has_order_two_in_the_step`, `tests/escape/test_step_rate.py::test_a_rate_that_falls_linearly_to_zero_is_booked_exactly`
    - Command: `pytest -m reference_pinned tests/escape/test_step_rate.py --validation-plots`
    - Last compared: 24 December 2026.

## What this page does not check yet

The law with the square holds when the star alone changes the rate. In a coupled run the atmosphere changes too, and its [delay of 1 row](../../Explanations/outgas.md#the-escape-rate-over-a-step) adds an error in proportion to the step; the comparison of such a run with one of short steps is still open.
