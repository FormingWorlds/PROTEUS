# Validation: `src/proteus/orbit/hansen.py`

## What this page checks

An error in a tidal amplitude can change the heat that the planet receives and the rate at which it spins. A harmonic describes a part of the tide that repeats an integer number of times per orbit. A Hansen coefficient gives its amplitude.

We compare the [Hansen coefficients](../../Explanations/orbit.md#hansen-coefficients) with an independent integral at grid points. Between points we compare interpolation with a direct calculation. The plots show both checks. The test details give the tolerances and the command to reproduce them.

## Hansen coefficients at high eccentricity

**Why this check exists.** The tide varies rapidly near the closest approach of an eccentric satellite. Too few samples can miss this peak and give the wrong tidal torque.

**What it tests.** The order $m$ gives the number of cycles in longitude, with the sign giving the direction. The test compares the coefficients of all five orders from $m=-2$ to $2$ at eccentricities 0.05, 0.74, 0.88, 0.9, 0.92 and 0.95. It also checks interpolation at each interval midpoint above 0.9. The integral check samples both signs of the harmonic index $k$ out to $|k|=460$ through 0.9 and $|k|=1432$ at 0.92 and 0.95.

**How we know the right answer.** Equation 49 of Correia & Valente (2022)[^cite-correia2022] gives the integral over mean anomaly $M$. The test integrates directly over eccentric anomaly $E$, with $M=E-e\sin E$ for eccentricity $e$. The change of variable gives a weight of $(1-e\cos E)^{-2}$ for tidal degree 2 (Hansen superscript $n=-(2+1)=-3$). This calculation uses neither the Kepler solver nor the Fourier transform that builds the table.

**Why it matters.** The torque on the planet depends on the sign of $k$ for order 2. An error in the torque changes the spin rate.

![Hansen coefficients and quadrature values at eccentricity 0.88](../../assets/validation/orbit_hansen_integral.svg#only-light){ width="80%" }
![Hansen coefficients and quadrature values at eccentricity 0.88](../../assets/validation/orbit_hansen_integral_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The horizontal axis gives harmonic index $k$ and the vertical axis gives the dimensionless coefficient. At eccentricity 0.88 the circles from direct quadrature must lie on the curves from the table. The order-zero curve is symmetric about $k=0$. The plot shows the central harmonics where the coefficients are largest.

![Errors at high eccentricity](../../assets/validation/orbit_hansen_errors.svg#only-light){ width="95%" }
![Errors at high eccentricity](../../assets/validation/orbit_hansen_errors_dark.svg#only-dark){ width="95%" }

**How to read the plot.** The left panel shows the largest absolute coefficient error across orders at 0.92 and 0.95, in units of $10^{-15}$, against $k$. The tolerance is 1000 in these units. The right panel shows midpoint error against eccentricity in parts per million of the largest coefficient magnitude. It must stay below 40. This check uses the same Fourier transform at each midpoint, so it isolates the interpolation error.

**Known limit.** In a separate calculation with Obliqua, we held the tidal response of a uniform sphere with 3 solid layers fixed at each frequency. At eccentricity 0.8785, halfway between 0.877 and 0.880, interpolation gave 0.14% more tidal power than a direct Fourier calculation. The relative difference stayed below $10^{-4}$ at the 141 midpoints above 0.9. The power error depends on the response of the body. The tests below check the coefficients.

??? info "Test details"
    - Reference: Correia & Valente (2022), p. 9, Eq. 49.
    - Tolerance: $10^{-12}$ absolute for the dimensionless coefficients and for the change from 2048 to 4096 quadrature points through 0.9 and from 16384 to 32768 points above 0.9.
    - Midpoint tolerance: maximum absolute coefficient difference divided by peak absolute coefficient below $4 \times 10^{-5}$ for $0.9 < e < 0.95$.
    - Test id: `tests/orbit/test_hansen.py::test_hansen_table_matches_eccentric_anomaly_integral`
    - Test id: `tests/orbit/test_hansen.py::test_hansen_extension_matches_eccentric_anomaly_integral`
    - Command: `pytest tests/orbit/test_hansen.py -m reference_pinned -k eccentric_anomaly_integral --validation-plots`

[^cite-correia2022]: A. C. M. Correia, E. F. S. Valente, *[Tidal evolution for any rheological model using a vectorial approach expressed in Hansen coefficients](https://doi.org/10.1007/s10569-022-10079-3)*, Celestial Mechanics and Dynamical Astronomy, 134, 24, 2022. [SciX](https://scixplorer.org/abs/2022CeMDA.134...24C/abstract).
