# Validation: `src/proteus/orbit/obliqua.py`

## What this page checks

How much heat do tides release in a planet, and where does it go? A tidal Love number $k(\sigma)$ describes how a body deforms under a tide of angular frequency $\sigma$ in rad/s, and its imaginary part sets the dissipation. We compare 4 results with a physical reference: the sign at negative frequency, the heat that the mantle receives, the total power of 2 heating profiles, and the power outside the harmonics that PROTEUS requests for a very eccentric star orbit. An error can change the cooling rate of a planet or leave out harmonics that the orbit step needs. Each case explains the comparison and gives the tolerance in the test details. The heat tests integrate saved model outputs, so they do not notice a change of the wrapper, which the unit tests in `tests/orbit/test_obliqua.py` cover with a stand-in for Obliqua.

| Test id | Reference | Scope |
|---|---|---|
| `tests/orbit/test_obliqua.py::test_ln_from_lookup_enforces_love_number_reality_symmetry` | Reality condition for the frequency response of a real-valued (causal) linear physical system: $k(-\sigma) = k^*(\sigma)$ | Pins that `LN_from_lookup` returns the complex conjugate of a lookup-table node's Love number when queried at the negative of that node's forcing frequency, rather than the same value or its negation. |
| `tests/orbit/test_obliqua.py::test_obliqua_coupled_energy` | Orbital and spin work | Heat delivered to SPIDER and Aragog |
| `tests/orbit/test_obliqua.py::test_obliqua_heat_with_depth` | Volume integral of the heat source | Radial distribution and total power |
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

## Energy lost to tides in the planet

**Why this check exists.** The orbit solver calculates how much mechanical energy the planet loses. The interior solver reads a heating rate for each shell of the mantle. If a step loses heat between the two, their energy budgets disagree.

**What it tests.** We compare saved outputs for 2 tides:

- a star raises the tide in a planet with a semimajor axis of 0.05 au (`sp1d`);
- a satellite with a semimajor axis of 10 Earth radii raises the tide (`ps1d`).

These are the initial values. Each orbit starts at eccentricity 0.05, and the planet starts with a rotation period of 4 hours. Only the solid layer dissipates energy. Its model (`solid0d`) spreads the power uniformly over the layer volume. We repeat each case with SPIDER and Aragog and halve the time step from 4 yr to 2 yr.

**How we know the right answer.** The reference is the loss of orbital and spin energy due to tides in the planet. Let $G$ denote the gravitational constant, $M_p$ and $M_c$ the masses of the planet and its companion, and $a$ their semimajor axis. With moment of inertia $C_p$ and spin frequency $\Omega_p$ for the planet, the loss in joules is

$$
E_{\rm loss}=-\int\left[\frac{G M_p M_c}{2a^2}\dot a_p + C_p\Omega_p\dot\Omega_p\right]dt .
$$

The calculation uses only the contribution $\dot a_p$ from the tide in the planet. Masses and inertia stay constant within each accepted orbit substep. We compare the loss with the time integral of `F_tidal` times the area at the top of the mantle, and with the heat that reaches the mantle. For `sp1d` this heat is the energy lost in a [trial of the orbit step](../../Explanations/orbit.md#heat-of-a-step-of-the-star-orbit), corrected for heat that earlier steps gave too much or too little. For `ps1d` the heating rate is that of the last Obliqua call.

**Why it matters.** A heat deficit can make the mantle cool too fast even if the orbit evolves as expected.

**Known limit.** Zalmoxis rejected the core pressure range on steps 1 to 7 of each Aragog run, so Aragog kept the last accepted structure. Its radius and shell masses enter the heat budget and its inertia enters the spin work. This comparison cannot measure the error from holding that structure constant. No interior step was skipped here. `sp1d` keeps the heat of a skipped step and gives it to later steps. The [energy balance of a despinning planet](response.md#energy-balance-of-a-despinning-planet) tests this for an interior that takes it all in the next step, and the unit tests in `tests/orbit/test_heat.py` for a SPIDER that needs more steps. `ps1d` has no such account.

![Heat errors at two time steps and differences in integrated energies](../../assets/validation/orbit_tidal_energy.svg#only-light){ width="100%" }
![Heat errors at two time steps and differences in integrated energies](../../assets/validation/orbit_tidal_energy_dark.svg#only-dark){ width="100%" }

**How to read the plot.** Each row is one interior with one tide, and zero means agreement. Panel (a) shows the excess heat as a percentage of the mechanical loss, both summed over the common time span, for steps of 4 yr (circles) and 2 yr (squares). Panel (b) shows the difference between the 4 yr and 2 yr integrals as a percentage of the 2 yr integral, for the loss (circles) and the heat (squares). The limits lie outside the plot: 1% at 4 yr and 0.5% at 2 yr in (a), and 0.5% in (b). The test applies the limits of (a) also to each single step, and all limits also to the flux integral, which the plot does not show.

??? info "Test details"

    - Reference: integrate the planetary contribution to orbital and spin work by the trapezoidal rule over accepted orbit substeps. The two interiors have different structures. Compare each with its own orbital solution.
    - Data: `tests/validation/data/tidal_energy.csv` gives the work, flux, area and heat for each step on the common time span. The runs with longer time coverage extend beyond the comparison.
    - SPIDER intervals: 4 or 8 from about 4 to 20 yr. SPIDER starts at age 0 while the orbit starts at 1 yr. In the first interval the interior advances by less than a millionth of a year and the orbit by 1 yr. The second interval ends at a common age but starts at different ages. For `sp1d` SPIDER then also receives the heat of the first interval. We exclude these 2 intervals because the integration times differ. The 2 yr runs also have an interval from about 2 to 4 yr, which lies before the common time span.
    - Aragog intervals: 3 or 6 from 2 to 14 yr. Each run has 7 steps. The first takes 1 yr. We compare the next 3 steps of 4 yr with the next 6 steps of 2 yr.
    - Heat and flux: SPIDER derives the flux from the same shell power. Aragog uses the table density for the flux and the phase density for the entropy equation. These give the same power to round-off here. The flux integral uses the final power of each step. For Aragog the heat integral also uses the power within the step.
    - Heat profiles: `tidal_profiles.npz` uses keys of the form `spi_sp_4_0` for the interior, tide, step in years and interval index from 0. For SPIDER the two rows contain `Htidal_s` in W/kg and `rho_s` times `volume_s` in kg from each terminal snapshot. For Aragog they contain quadrature times in years and the phase power in W from the entropy solver. No lid is active. The test integrates these data without a new coupled run.
    - Tolerance: less than 1% at 4 yr and 0.5% at 2 yr, both per step and over the common span. Each integral must change by less than 0.5% when the step is halved. The heat integral must match the saved value to a relative tolerance of 1e-12.
    - Runs: Obliqua 7cc73b28, Aragog 26.12.22, SPIDER c9a3fd43 and Zalmoxis 26.12.10, with a planet of 1 Earth mass around a star of 1 solar mass. The satellite has 1.2% of the mass of the planet. The atmosphere is a fixed flux of 100 W/m². With `solid0d` Obliqua gives NaN for the static tide. PROTEUS then sets the imaginary part to 0, because a static tide does no work, and the real part to the fluid limit 1.5 for degree 2.
    - Last compared: 2026-12-26.
    - Test id: `tests/orbit/test_obliqua.py::test_obliqua_coupled_energy`
    - Command: `pytest tests/orbit/test_obliqua.py::test_obliqua_coupled_energy --validation-plots`

## Heat as a function of depth

**Why this check exists.** A bulk model supplies the total power of a layer. The wrong shell mass can give the wrong total power even if the specific rates are right.

**What it tests.** We integrate the saved Obliqua profiles for `solid0d` and `solid1d-relax` in 12 shells of equal thickness at eccentricity 0.05. The solid mantle has a density of 4500 kg/m³. The two models can give different total powers because they calculate different tidal responses.

**How we know the right answer.** For a layer of volume $V$ and power $P$, uniform heat per volume gives specific power $P/(V\rho_i)$ in a shell of density $\rho_i$. With equal densities all shells receive the same power per kilogram. Multiply each specific power by the shell mass and sum over the mantle. Each integral must agree with the power from that model's Love numbers.

**Known limit.** At constant density this case cannot distinguish uniform power per mass from uniform power per volume.

**Why it matters.** The radial distribution determines where heat can delay solidification. Reversing the radial profile puts the largest rates in the wrong shells.

![Specific tidal power against depth in a solid mantle](../../assets/validation/orbit_tidal_depth.svg#only-light){ width="80%" }
![Specific tidal power against depth in a solid mantle](../../assets/validation/orbit_tidal_depth_dark.svg#only-dark){ width="80%" }

**How to read the plot.** Depth in kilometres increases towards the core. The circles give the uniform profile and the squares give `solid1d-relax` in units of $10^{-6}$ W/kg. The circles must lie on a horizontal line. The total powers are $2.081\times 10^{20}$ W and $1.393\times 10^{20}$ W, respectively.

??? info "Test details"

    - Reference: the Obliqua output field `P_T_blk` gives the bulk power in W for each model. The shell boundaries in `tests/validation/data/tidal_depth.csv` come from `radius` in m. The two rates in W/kg follow the radial order from core to surface and match the sum of `P_T_s_prf` over modes divided by density. The test uses `tidal_power` to integrate them.
    - Tolerance: relative 1e-10 for each integral and for the uniform specific power. There is no limit on the difference between models.
    - Input: Obliqua 7cc73b28 for a core with a density of 12000 kg/m³ and a mantle between 3480 and 6371 km with a density of 4500 kg/m³, a viscosity of 1e17 Pa s, a shear modulus of 6.5e10 Pa and a bulk modulus of 1.8e11 Pa. Both moduli follow the Andrade rheology with an exponent of 0.3. The planet rotates in 4 hours. A satellite of 7.166e22 kg orbits at 22174 km with an eccentricity of 0.05. Its period of 9.07 hours is an input too and belongs to a planet of 1 Earth mass, while the layers above add up to 1.04 Earth masses. The tide has degree 2 and orders 0 and 2.
    - Last compared: 2026-12-23.
    - Test id: `tests/orbit/test_obliqua.py::test_obliqua_heat_with_depth`
    - Command: `pytest tests/orbit/test_obliqua.py::test_obliqua_heat_with_depth --validation-plots`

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
