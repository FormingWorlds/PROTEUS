# Validation: `src/proteus/orbit/hansen.py`

## What this page checks

The distance and direction of a satellite change along its orbit. Each harmonic describes a part of the tide that repeats an integer number of times per orbit. A Hansen coefficient gives its amplitude. This test checks the coefficients in the [tidal response](../../Explanations/orbit.md#hansen-coefficients) against an independent integral.

## Hansen coefficients at high eccentricity

**Why this check exists.** The tide varies rapidly near the closest approach of an eccentric satellite. More harmonics then contribute to the tidal response.

**What it tests.** The test compares the coefficients of all five orders from $m=-2$ to $2$ at eccentricities 0.05, 0.74, 0.88 and 0.9. It samples both signs of the harmonic index $k$ out to $|k|=460$.

**How we know the right answer.** Equation 49 of Correia & Valente (2022)[^cite-correia2022] gives the integral over mean anomaly $M$. The test integrates directly over eccentric anomaly $E$, with $M=E-e\sin E$ for eccentricity $e$. The change of variable gives a weight of $(1-e\cos E)^{-2}$ for degree $-3$. This calculation uses neither the Kepler solver nor the Fourier transform that builds the table.

**Why it matters.** A reversed sign of $k$ changes the tide of order 2 and hence the torque on the planet.

![Hansen coefficients and quadrature values at eccentricity 0.88](../../assets/validation/orbit_hansen_integral.svg#only-light){ width="80%" }
![Hansen coefficients and quadrature values at eccentricity 0.88](../../assets/validation/orbit_hansen_integral_dark.svg#only-dark){ width="80%" }

**How to read the plot.** At eccentricity 0.88 the circles from direct quadrature must lie on the curves from the table. The order-zero curve is symmetric about $k=0$. The plot shows the central harmonics where the coefficients are largest.

**Known limit.** The comparison checks grid points. It does not bound the interpolation error between them.

??? info "Test details"
    - Reference: Correia & Valente (2022), p. 9, Eq. 49.
    - Tolerance: $10^{-12}$ absolute for the dimensionless coefficients and for the change from 2048 to 4096 quadrature points.
    - Test id: `tests/orbit/test_hansen.py::test_hansen_table_matches_eccentric_anomaly_integral`
    - Command: `pytest tests/orbit/test_hansen.py -m reference_pinned -k test_hansen_table_matches_eccentric_anomaly_integral --validation-plots`

[^cite-correia2022]: A. C. M. Correia, E. F. S. Valente, *[Tidal evolution for any rheological model using a vectorial approach expressed in Hansen coefficients](https://doi.org/10.1007/s10569-022-10079-3)*, Celestial Mechanics and Dynamical Astronomy, 134, 24, 2022. [SciX](https://scixplorer.org/abs/2022CeMDA.134...24C/abstract).
