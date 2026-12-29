# Validation: `src/proteus/orbit/hansen.py`

## What this page checks

A harmonic describes a part of the tide that repeats an integer number of times per orbit. A [Hansen coefficient](../../Explanations/orbit.md#hansen-coefficients) gives its amplitude. At selected grid points through eccentricity 0.95, we compare the coefficients with an independent integral. Above 0.9 we also test the interpolated values: at each interval midpoint we compute the coefficients directly with a Fourier transform. Below the first grid point after a circular orbit, a unit test compares the scaled coefficients with the same integral. The [tidal precession of a nearly circular orbit](satellite.md#tidal-precession-of-a-nearly-circular-orbit) depends on them.

## Hansen coefficients at high eccentricity

**Why this check exists.** The tide varies rapidly near the closest approach of an eccentric satellite. Too few samples can miss this peak and give the wrong tidal torque.

**What it tests.** The order $m$ gives the number of cycles in longitude, with the sign giving the direction. The test compares the coefficients of all five orders from $m=-2$ to $2$ at eccentricities 0.05, 0.74, 0.88 and 0.9. The integral check samples both signs of the harmonic index $k$ out to $|k|=460$.

**How we know the right answer.** Equation 49 of Correia & Valente (2022)[^cite-correia2022] gives the integral over mean anomaly $M$. The test integrates directly over eccentric anomaly $E$, with $M=E-e\sin E$ for eccentricity $e$. The change of variable gives a weight of $(1-e\cos E)^{-2}$ for tidal degree 2 (Hansen superscript $n=-(2+1)=-3$). This calculation uses neither the Kepler solver nor the Fourier transform that builds the table.

**Why it matters.** The torque on the planet depends on the sign of $k$ for order 2. An error in the torque changes the spin rate.

![Hansen coefficients and quadrature values at eccentricity 0.88](../../assets/validation/orbit_hansen_integral.svg#only-light){ width="80%" }
![Hansen coefficients and quadrature values at eccentricity 0.88](../../assets/validation/orbit_hansen_integral_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The horizontal axis gives harmonic index $k$ and the vertical axis gives the dimensionless coefficient. At eccentricity 0.88 the circles from direct quadrature must lie on the curves from the table. The order-zero curve is symmetric about $k=0$. The plot shows the central harmonics where the coefficients are largest.

**Known limit.** In a separate calculation with Obliqua, we held the tidal response of a uniform sphere with 3 solid layers fixed at each frequency. At eccentricity 0.8785, halfway between 0.877 and 0.880, interpolation gave 0.1356% more tidal power than a direct Fourier calculation. The relative difference stayed below $10^{-4}$ at the 141 midpoints above 0.9. The power error depends on the response of the body.

??? info "Test details"
    - Reference: Correia & Valente (2022), p. 9, Eq. 49.
    - Tolerance: $10^{-12}$ absolute for the coefficients and for the change from 2048 to 4096 quadrature points.
    - Test id: `tests/orbit/test_hansen.py::test_hansen_table_matches_eccentric_anomaly_integral`
    - Command: `pytest tests/orbit/test_hansen.py -m reference_pinned -k table_matches_eccentric_anomaly_integral --validation-plots`

## Coefficients above eccentricity 0.9

**Why this check exists.** Above eccentricity 0.9, a coarse grid can miss changes in the strongest harmonics even if the coefficients at the grid points are accurate.

**What it tests.** We compare all five orders with quadrature at eccentricities 0.92 and 0.95 for selected harmonics out to $|k|=1432$. We also test linear interpolation at every interval midpoint above 0.9.

**How we know the right answer.** At the grid points we use the same independent integral as above. At each midpoint we compute the coefficients directly with the Fourier transform that builds the table. This second check isolates the error from interpolation.

**Why it matters.** The coefficients enter the tidal power. Errors in the largest coefficients can change the heat input even when the small harmonics agree.

![Order 2 coefficients and interpolation errors](../../assets/validation/orbit_hansen_errors.svg#only-light){ width="95%" }
![Order 2 coefficients and interpolation errors](../../assets/validation/orbit_hansen_errors_dark.svg#only-dark){ width="95%" }

**How to read the plot.** On the left, the circles from quadrature must lie on the curve for order 2 at eccentricity 0.95. The axes give harmonic index $k$ and the dimensionless Hansen coefficient. On the right, the horizontal axis gives eccentricity. The vertical axis gives the largest absolute error across all orders and harmonics in parts per million of the largest absolute reference coefficient at that eccentricity. It must stay below 40.

??? info "Test details"
    - Reference: Correia & Valente (2022), p. 9, Eq. 49.
    - Tolerance: $10^{-12}$ absolute for the dimensionless coefficients and for the change from 16384 to 32768 quadrature points.
    - Midpoint tolerance: maximum absolute coefficient difference divided by peak absolute coefficient below $4 \times 10^{-5}$ for $0.9 < e < 0.95$.
    - Test id: `tests/orbit/test_hansen.py::test_hansen_extension_matches_eccentric_anomaly_integral`
    - Command: `pytest tests/orbit/test_hansen.py -m reference_pinned -k extension_matches_eccentric_anomaly_integral --validation-plots`

[^cite-correia2022]: A. C. M. Correia, E. F. S. Valente, *[Tidal evolution for any rheological model using a vectorial approach expressed in Hansen coefficients](https://doi.org/10.1007/s10569-022-10079-3)*, Celestial Mechanics and Dynamical Astronomy, 134, 24, 2022. [SciX](https://scixplorer.org/abs/2022CeMDA.134...24C/abstract).
