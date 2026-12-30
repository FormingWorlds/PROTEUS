# column_mass.py Validation

## What this page checks

This page checks `src/proteus/atmos_clim/column_mass.py`, which adds up the mass of the gas in the AGNI column. Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. If this sum is wrong, `outgas.surface_pressure = "column"` gives a wrong surface pressure.

## Source under test
`src/proteus/atmos_clim/column_mass.py` (the mass of the layers up to the top of the column or the Hill radius).

## Reference-pinned tests

| Test ID | Reference | What is pinned |
|---|---|---|
| `test_slow_column_pressure::test_the_trial_column_has_the_mass_of_the_isothermal_law` | The same density law | The mass of an AGNI column of 100 bar of H2 and He at 2000 K, to `rel=1e-2`, with a check that a thin shell is outside the tolerance. |
| `test_column_mass::test_an_isothermal_column_matches_the_analytic_density_law` | Hydrostatic density law of an isothermal ideal gas around a point mass | The mass between 1 and 2 surface radii for 5 scale heights, to `rel=1e-3`, with a check that a thin shell is outside the tolerance. |

## Mass of an isothermal column

**Why this check exists.** In an extended atmosphere the gravity falls and the area of a layer grows with height. A sum that uses the area or the gravity of the surface misses part of the gas.

**What it tests.** The test fills the layers of a column with the density of an isothermal gas and compares the sum over the layers with an integral.

**How we know the right answer.** An isothermal ideal gas around a point mass has the density $\rho = \rho_0 \exp[-\lambda (1 - R / r)]$, with $\lambda$ the ratio of the surface radius $R$ to the scale height at the surface. The mass is the integral of $4 \pi r^2 \rho$. For a large $\lambda$ it is $1 + 4 / \lambda$ times the mass of a thin shell.

**Why it matters.** The sum decides how much gas a surface pressure stands for.

**Known limit.** This test does not run AGNI. The slow test in the table does: it takes 100 layers, on which the sum is good to 1 %. The density law leaves out the gravity of the gas, which AGNI includes.

![Mass of an isothermal column relative to a thin shell](../../assets/validation/atmos_clim_column_mass_isothermal.svg#only-light){ width="80%" }
![Mass of an isothermal column relative to a thin shell](../../assets/validation/atmos_clim_column_mass_isothermal_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the surface radius divided by the scale height. The y-axis is the mass of the column divided by the mass of a thin shell. The solid line is the integral, the dotted line a thin shell, and the circles are the sum over the layers. A pass means that the circles lie on the solid line.

??? info "Test details"
    - Reference: hydrostatic density law of an isothermal ideal gas around a point mass.
    - Tolerance: relative 1e-3. The largest error of the sum over 4000 layers of constant density is 1e-4.
    - Test id: `tests/atmos_clim/test_column_mass.py::test_an_isothermal_column_matches_the_analytic_density_law`
    - Command: `pytest -m reference_pinned tests/atmos_clim/test_column_mass.py --validation-plots`
    - Last compared: 30 December 2026.
