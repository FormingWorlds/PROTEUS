# Validation: `src/proteus/orbit/obliqua.py`

## What this page checks

This page checks two parts of `proteus.orbit.obliqua`: how it looks up the tidal Love number of a body, and which tidal harmonics it requests for a very eccentric star orbit. The Love number $k(\sigma)$ measures how much a body deforms under a tide of forcing frequency $\sigma$ (in rad s$^{-1}$), and its imaginary part sets the tidal dissipation. Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. If this part of the code is wrong, the tidal response at negative forcing frequencies has the wrong sign of dissipation, or the response leaves out harmonics that the orbit step needs. Each case below says why the check exists, what it tests, how we know the right answer and why it matters. A box "Test details" ends each case. The `reference_pinned` marker is registered in `pyproject.toml`.

| Test id | Reference | Scope |
|---|---|---|
| `tests/orbit/test_obliqua.py::test_ln_from_lookup_enforces_love_number_reality_symmetry` | Reality condition for the frequency response of a real-valued (causal) linear physical system: $k(-\sigma) = k^*(\sigma)$ | Pins that `LN_from_lookup` returns the complex conjugate of a lookup-table node's Love number when queried at the negative of that node's forcing frequency, rather than the same value or its negation. |
| `tests/orbit/test_obliqua.py::test_star_range_holds_the_power_of_a_constant_time_lag` | Closed form of the tidal power for a constant time lag, Correia & Laskar (2010)[^cite-correia2010], Eqs. 39, 41, 42, 46 and 48 | Pins that the harmonics that PROTEUS requests for an `sp1d` star orbit above eccentricity 0.9 leave out less than a millionth of the power. |

## Love number at a negative forcing frequency

**Why this check exists.** The lookup table holds Love numbers for $\sigma \geq 0$ only, so `LN_from_lookup` must apply a symmetry itself for a negative frequency. Returning the table value unchanged, or its negative, flips the sign of the imaginary part or of the whole response without an error message.

**What it tests.** The test seeds a table node at $\sigma = 2\times 10^{-6}$ with $k = 0.02 - 0.03i$ and queries the mode at $\sigma = -2\times 10^{-6}$ (`m=-2, k=0`). The result must be $\mathrm{conj}(0.02 - 0.03i) = 0.02 + 0.03i$, with a positive imaginary part.

**How we know the right answer.** For any causal, real-valued linear system the transfer function obeys $k(-\sigma) = k^*(\sigma)$, the condition that also underlies the Kramers-Kronig relations (see the derivation below).

**Known limit.** The test queries the mirror of 1 table node, so it does not check the interpolation between nodes at negative frequencies.

**Why it matters.** With `orbit.planet_satellite_model` set to `ps1d` or `ps1d_evec`, the orbit wrapper calls `LN_from_lookup` to get the Love numbers of the satellite from its lookup table. In these models, their imaginary part sets the tidal dissipation.

![Love number of the table node and of the query at the negative frequency in the complex plane](../../assets/validation/orbit_obliqua_love_number_symmetry.svg#only-light){ width="80%" }
![Love number of the table node and of the query at the negative frequency in the complex plane](../../assets/validation/orbit_obliqua_love_number_symmetry_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the real part and the y-axis the imaginary part of the Love number $k$, which describes the tidal response. The cross is the table node $0.02 - 0.03i$ at the tidal forcing frequency $\sigma = +2\times10^{-6}$ rad s$^{-1}$ (context). The hollow square is its complex conjugate, the asserted expected value. The filled circle is the asserted code value at $\sigma = -2\times10^{-6}$, and the dashed line is the real axis. A pass means that the circle sits in the square, above the axis.

??? info "Test details"
    - Reference: reality condition of a causal linear system, $k(-\sigma) = k^*(\sigma)$ (analytical limit).
    - Tolerance: relative 1e-9 on the complex value; imaginary part above 0.
    - Test id: `tests/orbit/test_obliqua.py::test_ln_from_lookup_enforces_love_number_reality_symmetry`
    - Command: `pytest -m reference_pinned tests/orbit/test_obliqua.py --validation-plots`

## Re-derivation note

A tidal Love number $k(\sigma)$ is the transfer function from a real-valued input (the tide-raising potential) to a real-valued output (the deformation of the body). This is why the symmetry $k(-\sigma) = k^*(\sigma)$ holds. A lookup that returned the node value unchanged, or flipped only its real part, gives an imaginary part of $-0.03$ and fails both the value pin and the guard `imag > 0`.

## Harmonics of a star orbit above eccentricity 0.9

**Why this check exists.** On a very eccentric orbit the tide is a short pulse at each closest approach, so its power is spread over hundreds of harmonics. A range that is too narrow leaves out heat, and the orbit step cannot use the response.

**What it tests.** The harmonic index $k$ counts the cycles of a tidal component per orbit. The test takes 51 eccentricities from just above 0.9 to 0.95 and reads the range of $k$ that PROTEUS requests from Obliqua for an `sp1d` orbit. The range must hold every harmonic of the orbit step. The test then adds up the power of all harmonics outside the range, for the orders $m=0$ and $m=2$. This share must stay below one millionth of the total power. The range that Obliqua selects without a request must fail both conditions.

**How we know the right answer.** If the tide lags by a constant time, the power has a closed form in the eccentricity $e$. Correia & Laskar (2010)[^cite-correia2010] give the rates of change of the spin and the orbit (Eqs. 39 and 46). With their energy balance (Section 3.2.3), a planet without axial tilt releases a power proportional to $f_3 - 2 f_2 w + f_1 w^2$. Here $w$ is the spin rate divided by the mean orbital rate, and $f_1$, $f_2$ and $f_3$ are functions of $e$ (Eqs. 41, 42 and 48). The sum over all harmonics must first equal this closed form. Only then is the share outside a range meaningful.

**Why it matters.** The orbit step accepts a response only if it holds every harmonic that the step needs. The same check decides whether a restarted run can use its saved response.

![Share of the tidal power outside the requested range and outside the range that Obliqua selects, for eccentricities from 0.9 to 0.95](../../assets/validation/orbit_obliqua_star_harmonics.svg#only-light){ width="80%" }
![Share of the tidal power outside the requested range and outside the range that Obliqua selects, for eccentricities from 0.9 to 0.95](../../assets/validation/orbit_obliqua_star_harmonics_dark.svg#only-dark){ width="80%" }

![Lowest and highest harmonic index that PROTEUS requests and that Obliqua selects, for eccentricities from 0.9 to 0.95](../../assets/validation/orbit_obliqua_star_limits.svg#only-light){ width="80%" }
![Lowest and highest harmonic index that PROTEUS requests and that Obliqua selects, for eccentricities from 0.9 to 0.95](../../assets/validation/orbit_obliqua_star_limits_dark.svg#only-dark){ width="80%" }

**How to read the plots.** The x-axis of both plots is the eccentricity, and the lines join every fifth of the 51 eccentricities. In the first plot, the y-axis is the share of the tidal power outside a range, on a logarithmic scale. Solid lines are for a planet that turns once per orbit (synchronous). Dotted lines are for the equilibrium spin $w = f_2/f_1$, at which the tide no longer changes the spin. A pass means that both lines for the PROTEUS request lie below the dashed line at $10^{-6}$. The lines for Obliqua's own range must lie between $10^{-6}$ and $10^{-4}$. The second plot shows the limits of the ranges, with a lower and an upper line for each. For Obliqua's own range, solid lines show order 2 and dotted lines show order 0, whose lowest index is zero. The black or white lines of the PROTEUS request must enclose all lines of Obliqua.

**Known limit.** The test does not run Obliqua. The limits of its own range are stored values from the pinned version. The share differs for a real interior. If a harmonic meets a free oscillation of a solid planet, its Love number can be several orders of magnitude larger, and so can the share outside either range. We estimated this effect with Love numbers from Obliqua 1cdf0d0 for a solid planet with a radius of 7670 km, at eccentricities of 0.905, 0.92 and 0.95. At the orbital period with the largest effect, 0.25% of the power lies outside the requested range and 15% outside the range of Obliqua.

??? info "Test details"
    - Reference: Correia & Laskar (2010), Eqs. 39, 41, 42, 46 and 48, and Section 3.2.3.
    - Tolerance: relative $10^{-13}$ between the sum over all harmonics and the closed form; share below $10^{-6}$ for the requested range, and between $10^{-6}$ and $10^{-4}$ for Obliqua's own range.
    - Data: `tests/validation/data/obliqua_harmonics/limits.csv`, with the Obliqua version and function in its header.
    - Test id: `tests/orbit/test_obliqua.py::test_star_range_holds_the_power_of_a_constant_time_lag`
    - Command: `pytest -m reference_pinned tests/orbit/test_obliqua.py --validation-plots`

[^cite-correia2010]: A. C. M. Correia, J. Laskar, *[Tidal Evolution of Exoplanets](https://doi.org/10.48550/arXiv.1009.1352)*, in Exoplanets, ed. S. Seager, University of Arizona Press, 2010. [arXiv:1009.1352](https://arxiv.org/abs/1009.1352).
