# escape/step_rate.py Validation

## What this page checks

This page checks the mass that escape takes in one step of a PROTEUS run (`src/proteus/escape/step_rate.py`). The escape rate changes while a step runs, for example because the star fades. Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. If this part is wrong, the mass of the atmosphere depends on the length of the steps. The rule itself is in [The escape rate over a step](../../Explanations/outgas.md#the-escape-rate-over-a-step).

## The error of the escaped mass falls with the square of the step

**Why this check exists.** A step can take its loss from the rate at its end (`escape.step_rate = "end"`) or from the mean of its 2 rates (`"mean"`). If the code took the wrong row as the start of the step, the mean would be no better than the end rate.

**What it tests.** The planet loses mass at a rate $r_0\,e^{-t/\tau}$, with $r_0$ = 10$^6$ kg s$^{-1}$ and $\tau$ = 1 Myr. The test runs the escape step once over a length $\Delta t$ from 0.01 to 1 $\tau$ and reads the escaped mass. It repeats this for 1 step of 5 $\tau$, which does not resolve the rate. The test prescribes the bulk rate and checks the total mass. The share of each element has its own unit tests.

**How we know the right answer.** Both rates have an exact integral over time. The mean of 2 rates is the trapezoid rule. Its relative error for the exponential rate is $\Delta t^2/(12\tau^2)$ for a short step, and that of the end rate is $\Delta t/(2\tau)$. For the step of 5 $\tau$, the exact integral gives an error of +153.4 % for the mean and -96.6 % for the end rate, so neither setting replaces a short step.

**Why it matters.** Old planets evolve slowly, so a run takes steps of 0.1 to 1 Myr. An error in the loss of each step adds up over the run and changes when the planet loses its atmosphere.

![Relative error of the escaped mass against the length of the step, for the end rate and the mean rate](../../assets/validation/escape_step_rate_order.svg#only-light){ width="80%" }
![Relative error of the escaped mass against the length of the step, for the end rate and the mean rate](../../assets/validation/escape_step_rate_order_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the length of the step divided by $\tau$. The y-axis is the relative error of the escaped mass, without its sign. Both axes are logarithmic. The circles are the code with the end rate, which loses too little mass. The squares are the code with the mean rate, which loses too much. The lines are the 2 laws for a short step. The test passes when both slopes are right and the squares lie on the dashed line up to 0.3 $\tau$. At $\Delta t = \tau$ the circle lies below the solid line, because the law holds for short steps only.

??? info "Test details"
    - Reference: integral of an exponential (analytical), and the error of the trapezoid rule.
    - Tolerance: slopes 2 and 1 within 0.05; error of the mean within 1 % of $\Delta t^2/(12\tau^2)$ up to 0.3 $\tau$; 1e-4 on both errors for the step of 5 $\tau$, which the plot does not show.
    - Test id: `tests/escape/test_step_rate.py::test_the_error_of_the_escaped_mass_has_order_two_in_the_step`
    - Command: `pytest -m reference_pinned tests/escape/test_step_rate.py --validation-plots`
    - Last compared: 24 December 2026.

## A rate that falls to 0 on a straight line gives the exact mass

**Why this check exists.** Escape can stop during a step. The end rate is then 0, but the planet lost gas before escape stopped. A code that takes no loss from a step with an end rate of 0 misses this gas.

**What it tests.** The rate falls on a straight line from $r_0$ = 10$^6$ kg s$^{-1}$ to 0 over $T$ = 0.1 Myr. The test runs 5 steps of different lengths and reads the escaped mass.

**How we know the right answer.** The area under the line is $r_0\,T/2$. The mean of 2 rates gives this area exactly, whatever the lengths of the steps are.

**Why it matters.** The last step before escape stops can be long, because the rate is small. This case has no plot, because the result is 1 number.

??? info "Test details"
    - Reference: integral of a straight line (analytical).
    - Tolerance: relative 1e-12 for the mean; the end rate must miss the mass by more than 10 %.
    - Test id: `tests/escape/test_step_rate.py::test_a_rate_that_falls_linearly_to_zero_is_booked_exactly`
    - Command: `pytest -m reference_pinned tests/escape/test_step_rate.py`
    - Last compared: 24 December 2026.

## What this page does not check yet

The law with the square holds when the star alone changes the rate. In a coupled run the atmosphere changes too, and its [delay of 1 row](../../Explanations/outgas.md#the-delay-of-the-atmosphere) adds an error in proportion to the step; the comparison of such a run with one of short steps is still open.
