# column_pressure.py Validation

## What this page checks

This page checks `src/proteus/outgas/column_pressure.py`, which finds the surface pressure at which the atmosphere column holds the mass of the atmosphere. Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. If this part of the code is wrong, an extended envelope holds more or less gas than the mass budget says, and the planet has a wrong radius.

## Source under test
`src/proteus/outgas/column_pressure.py` (the search for the ratio between the mass of the column and the mass of a thin shell).

## Reference-pinned tests

| Test ID | Reference | What is pinned |
|---|---|---|
| `test_column_pressure::test_the_pressure_solves_the_closed_form_column` | Root of a quadratic equation | The surface pressure of 8 atmospheres from 10²¹ to 3 × 10²⁴ kg, to `rel=2e-4`, with a check that the thin-shell pressure is more than twice too high for the heaviest and within 2 % for the lightest. |

## The pressure of a column with a known mass

**Why this check exists.** The mass of an extended column rises faster than its surface pressure. A search that reuses the ratio of the last pressure can move away from the solution.

**What it tests.** The chemistry and the column are replaced by formulas. At the surface pressure $P$ the column holds $1 + P / p_0$ times the mass of a thin shell, with $p_0 = 2 \times 10^4$ bar. The test solves for the pressure of 8 atmospheres.

**How we know the right answer.** With $P_\mathrm{thin}$ the pressure of a thin shell of the same mass, the solution obeys $P (1 + P / p_0) = P_\mathrm{thin}$. This quadratic equation has one positive root.

**Why it matters.** The surface pressure sets the depth of the envelope, its radius, and through the radius the rate of escape.

![Surface pressure against the mass of the atmosphere](../../assets/validation/outgas_column_pressure_closed_form.svg#only-light){ width="80%" }
![Surface pressure against the mass of the atmosphere](../../assets/validation/outgas_column_pressure_closed_form_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the mass of the atmosphere, the y-axis the surface pressure. The solid line is the analytic root, the dotted line the pressure of a thin shell. The circles are the results of the code. A pass means that the circles lie on the solid line.

??? info "Test details"
    - Reference: positive root of the quadratic equation above.
    - Tolerance: relative 2e-4, twice the tolerance of the search on the mass.
    - Test id: `tests/outgas/test_column_pressure.py::test_the_pressure_solves_the_closed_form_column`
    - Command: `pytest -m reference_pinned tests/outgas/test_column_pressure.py --validation-plots`
    - Last compared: 30 December 2026.
