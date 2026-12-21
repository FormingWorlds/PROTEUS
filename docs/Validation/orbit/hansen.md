# Validation: `src/proteus/orbit/hansen.py`

## What this page checks

The distance and direction of a satellite change along its orbit. Each harmonic describes a part of the tide that repeats an integer number of times per orbit. A Hansen coefficient gives its amplitude. This test checks the coefficients in the [tidal response](../../Explanations/orbit.md#hansen-coefficients) against an independent integral.

## Hansen coefficients at high eccentricity

**Why this check exists.** The tide varies rapidly near the closest approach of an eccentric satellite. More harmonics then contribute to the tidal response.

**What it tests.** The test compares the coefficients of all five orders from $m=-2$ to $2$ at eccentricities 0.05, 0.74, 0.88, 0.9, 0.92 and 0.95. It samples both signs of the harmonic index $k$ out to $|k|=460$ through 0.9 and $|k|=1432$ at 0.92 and 0.95.

**How we know the right answer.** Equation 49 of Correia & Valente (2022)[^cite-correia2022] gives the integral over mean anomaly $M$. The test integrates directly over eccentric anomaly $E$, with $M=E-e\sin E$ for eccentricity $e$. The change of variable gives a weight of $(1-e\cos E)^{-2}$ for tidal degree 2 (Hansen superscript $n=-(2+1)=-3$). This calculation uses neither the Kepler solver nor the Fourier transform that builds the table.

**Why it matters.** A reversed sign of $k$ changes the tide of order 2 and hence the torque on the planet.

![Hansen coefficients and quadrature values at eccentricity 0.88](../../assets/validation/orbit_hansen_integral.svg#only-light){ width="80%" }
![Hansen coefficients and quadrature values at eccentricity 0.88](../../assets/validation/orbit_hansen_integral_dark.svg#only-dark){ width="80%" }

**How to read the plot.** At eccentricity 0.88 the circles from direct quadrature must lie on the curves from the table. The order-zero curve is symmetric about $k=0$. The plot shows the central harmonics where the coefficients are largest.

![Errors at high eccentricity](../../assets/validation/orbit_hansen_errors.svg#only-light){ width="95%" }
![Errors at high eccentricity](../../assets/validation/orbit_hansen_errors_dark.svg#only-dark){ width="95%" }

**How to read the plot.** The left panel shows the largest absolute difference from direct quadrature across all orders at 0.92 and 0.95. The right panel compares interpolation with a direct Fourier transform at each interval midpoint above 0.9. It divides the largest difference by the largest coefficient magnitude at that eccentricity. The limit is 40 parts per million.

**Known limit.** The midpoint test measures errors in the coefficients. The error in tidal power also depends on the response at each frequency.

??? info "Test details"
    - Reference: Correia & Valente (2022), p. 9, Eq. 49.
    - Tolerance: $10^{-12}$ absolute for the dimensionless coefficients and for the change from 2048 to 4096 quadrature points through 0.9 and from 16384 to 32768 points above 0.9.
    - Test id: `tests/orbit/test_hansen.py::test_hansen_table_matches_eccentric_anomaly_integral`
    - Test id: `tests/orbit/test_hansen.py::test_hansen_extension_matches_eccentric_anomaly_integral`
    - Command: `pytest tests/orbit/test_hansen.py -m reference_pinned -k eccentric_anomaly_integral --validation-plots`

[^cite-correia2022]: A. C. M. Correia, E. F. S. Valente, *[Tidal evolution for any rheological model using a vectorial approach expressed in Hansen coefficients](https://doi.org/10.1007/s10569-022-10079-3)*, Celestial Mechanics and Dynamical Astronomy, 134, 24, 2022. [SciX](https://scixplorer.org/abs/2022CeMDA.134...24C/abstract).
