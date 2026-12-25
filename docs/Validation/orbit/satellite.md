# Validation: `src/proteus/orbit/satellite.py`

## What this page checks

This page checks the planet-satellite tides of `proteus.orbit.satellite`: the angular momentum of the planet and its satellite, the tidal precession of a nearly circular orbit, and the capture of the satellite into the evection resonance. Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. If this part of the code is wrong, the spin of the planet and the orbit of the satellite evolve wrongly. Each case below says why the check exists, what it tests, how we know the right answer and why it matters. A box "Test details" ends each case.

| Test id | Reference | Scope |
|---|---|---|
| `tests/orbit/test_satellite.py::test_ps0d_bootstrap_am_uses_satellite_mass_not_planet_mass` | Korenaga (2023)[^cite-korenaga2023] Icarus 400, 115564, Eq. 60 (orbital component cross-checked against Touma & Wisdom (1994)[^cite-touma1994]) | Pins the spin-plus-orbital decomposition on the present-day Earth-Moon configuration. Asserts sign and the 1e34-1e35 kg m^2 / s order of magnitude expected from Korenaga's Eq. 60. |
| `tests/orbit/test_satellite.py::test_elastic_tide_precession_follows_the_closed_form` | Ragozzine & Wolf (2009)[^cite-ragozzine2009] Eqs. 6 and 7 | Compares the tidal precession that `ps1d_evec` integrates with the closed form for a Love number that does not depend on frequency, for eccentricities from 1e-6 to 0.3. |
| `tests/integration/test_slow_orbit_evection_ctl.py::test_resonance_capture_occurs_within_expected_time_window` | Rufu & Canup (2020)[^cite-rufu2020] Section 3.1 and Figure 3, evection-resonance capture case (capture at a'=7.77 R_earth, t~2.4e4 yr read from the figure) | Drives the real `evolve_orbit_satellite(model='ps1d_evec')` under a Mignard constant-time-lag tidal spectrum from the paper's Figure-3-calibrated initial conditions; asserts eccentricity crosses 0.1 within t between `2e4` and `4e4` yr. The recorded run crosses 0.1 at t=2.58e4 yr, a'=7.90 R_earth. |
| `tests/integration/test_slow_orbit_evection_ctl.py::test_peak_eccentricity_matches_reference_location` | Same source as above, p. 8 (orbit stops growing at a'~11.4 R_earth, e~0.7) | Same driver; asserts the eccentricity peak reaches >= 0.6 at a' between `10` and `13` R_earth. The recorded run has its highest e=0.746 at a'=12.14 R_earth, t=5.20e4 yr, about 6 % farther out than the paper. The contraction of the orbit after the peak is not asserted. |

## Angular momentum of the Earth-Moon system

**Why this check exists.** The total angular momentum is the spin of the planet plus the orbit of the satellite, and the orbital term must use the satellite mass. The planet mass in its place makes the orbital term about 81 times, and the total about 66 times, too large for the Earth-Moon system, without an error message.

**What it tests.** `ps0d` is the satellite model that evolves the orbit of the satellite and the spin of the planet from angular-momentum conservation, Korenaga (2023). On its first step, `ps0d` computes the total angular momentum `plan_sat_am` with Eq. 60 of Korenaga (2023): $L = I \Omega + M_\mathrm{sat} \sqrt{G (M_p + M_\mathrm{sat})\, a}$, with $I$ the moment of inertia and $\Omega$ the spin rate of the planet, $M_p$ and $M_\mathrm{sat}$ the masses and $a$ the semi-major axis of the satellite. The test uses the present Earth-Moon system and compares the result with Eq. 60 evaluated in the test, without a call into the source. It also checks that the planet-mass version differs by more than 50 times, and that $L$ lies between 1e34 and 1e35 kg m$^2$/s.

**How we know the right answer.** Eq. 60 of Korenaga (2023); its orbital term agrees with the present Earth-Moon value of Touma & Wisdom (1994), about 2.85e34 kg m$^2$/s (see the derivation below).

**Why it matters.** `plan_sat_am` is the total angular momentum from which the satellite model starts.

![Angular momentum of the Earth-Moon system from the ps0d bootstrap and from Eq. 60](../../assets/validation/orbit_satellite_earth_moon_am.svg#only-light){ width="80%" }
![Angular momentum of the Earth-Moon system from the ps0d bootstrap and from Eq. 60](../../assets/validation/orbit_satellite_earth_moon_am_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The y-axis is the total angular momentum of the present Earth-Moon system, on a log scale. The filled circle is the asserted `ps0d` bootstrap value, and the hollow square Eq. 60 of Korenaga (2023), with the satellite mass in the orbital term. The cross is the same sum with the planet mass in the orbital term, which the test rejects. The dashed line is the spin term $I\Omega$ alone (context). The grey band is the asserted range $10^{34}$ to $10^{35}$ kg m$^2$/s. A pass means that the circle sits in the square inside the band, and the cross far above it.

??? info "Test details"
    - Reference: Korenaga (2023) Icarus 400, 115564, Eq. 60 (orbital component cross-checked against Touma & Wisdom (1994)).
    - Tolerance: relative 1e-6 against Eq. 60; more than 50 times from the planet-mass version; range 1e34 to 1e35 kg m^2/s.
    - Test id: `tests/orbit/test_satellite.py::test_ps0d_bootstrap_am_uses_satellite_mass_not_planet_mass`
    - Command: `pytest -m reference_pinned tests/orbit/test_satellite.py --validation-plots`

## Tidal precession of a nearly circular orbit

**Why this check exists.** The tidal bulge turns the ellipse of the orbit slowly in its plane. This precession has a finite rate even when the orbit is almost a circle. The code gets the rate from a sum of small terms divided by $e^2$, with $e$ the eccentricity, so a small error in one term can give a very large rate with the wrong sign.

**What it tests.** We give both bodies the same real Love number at every frequency: the tide follows the other body without delay. The value is 1.5, the Love number of a uniform fluid body, because `ps1d_evec` always uses 1.5 close to zero frequency. A distant star and a planet without rotation leave only the tidal part of the precession. We take the rate that `ps1d_evec` passes to its solver and compare it with the closed form at 12 eccentricities below 0.002, at every grid point of the [Hansen table](../../Explanations/orbit.md#hansen-coefficients) up to 0.3, and midway between them.

**How we know the right answer.** Without delay, the bulge always points at the other body and its force depends only on the distance. Eqs. 6 and 7 of Ragozzine & Wolf (2009) then give the rate for a planet of mass $M_p$ and radius $R$ and a satellite of mass $M_s$:

$$\dot\varpi = \frac{15}{2}\, n\, k_2\, \frac{M_s}{M_p} \left(\frac{R}{a}\right)^5 \frac{1 + \frac{3}{2}e^2 + \frac{1}{8}e^4}{(1-e^2)^5},$$

with $n$ the mean motion, $k_2$ the Love number and $a$ the semi-major axis. The tide on the satellite adds the same term with the two bodies exchanged. The code uses a different route, the sum over harmonics in Eq. 130 of Correia & Valente (2022). For a circular orbit the factor is 15/2.

**Why it matters.** The satellite enters the evection resonance when its orbit turns once per year. The tidal part of the precession shifts the distance at which this happens.

**Known limit.** Between the grid points above $e=0.002$ the code interpolates linearly. With the constant Love number of this test, the error of the tidal precession there is largest near 0.0027, where it reaches 1.9%, and falls below 0.2% above 0.01. It can be larger for a Love number that changes with frequency: the [Hansen section](../../Explanations/orbit.md#hansen-coefficients) gives an example with 20.8%.

![Relative error of the tidal precession against eccentricity](../../assets/validation/orbit_satellite_elastic_precession.svg#only-light){ width="80%" }
![Relative error of the tidal precession against eccentricity](../../assets/validation/orbit_satellite_elastic_precession_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the eccentricity and the y-axis the relative difference between the rate in the code and the closed form. The circles are eccentricities below the first grid point, and the squares a selection of midpoints between grid points. A pass means that every marker lies below the dashed line over it. The dotted line shows the error that a straight line between a circular orbit and the first grid point would give, which the test rejects.

??? info "Test details"
    - Reference: Ragozzine & Wolf (2009), Eqs. 6 and 7.
    - Tolerance: relative $10^{-4}$ for $e < 0.002$ and at the grid points, 0.02 between the grid points, and $2 \times 10^{-3}$ between the grid points above $e = 0.01$.
    - Test id: `tests/orbit/test_satellite.py::test_elastic_tide_precession_follows_the_closed_form`
    - Command: `pytest tests/orbit/test_satellite.py -m reference_pinned -k follows_the_closed_form --validation-plots`

## Capture into the evection resonance

**Why this check exists.** In the evection resonance the precession of the lunar orbit matches the orbital period of the Earth around the Sun, and the eccentricity of the satellite orbit grows. A wrong tidal rate or a wrong resonance term changes when the capture happens, or stops it, without an error message.

**What it tests.** The test runs `evolve_orbit_satellite` with `model='ps1d_evec'`, the model of Correia & Valente (2022)[^cite-correia2022] with the evection terms of Rufu & Canup (2020), and a constant-time-lag tidal response, from the initial conditions of the Figure 3 case of Rufu & Canup (2020). The eccentricity must cross 0.1 between 2e4 and 4e4 yr.

**How we know the right answer.** Rufu & Canup (2020) give the capture at $a'$ = 7.77 Earth radii (Section 3.1), at about 2.4e4 yr as read from their Figure 3. The run recorded in the test file crossed 0.1 at 2.58e4 yr and $a'$ = 7.90 Earth radii. The window from 2e4 to 4e4 yr is a regression envelope around that run, not a tolerance from the paper.

**Why it matters.** The capture time sets when the eccentricity of the satellite orbit starts to grow in a run with `ps1d_evec`.

**Known limit.** The test checks a time window, not the full eccentricity history.

![First step with eccentricity above 0.1 against the asserted time window](../../assets/validation/orbit_evection_capture_time.svg#only-light){ width="80%" }
![First step with eccentricity above 0.1 against the asserted time window](../../assets/validation/orbit_evection_capture_time_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the time and the y-axis the eccentricity $e$. The circle is the first step of the run with $e > 0.1$, the asserted capture into the resonance. The dashed line is $e$ = 0.1, and the grey band the asserted window from 2e4 to 4e4 yr. The plot shows only this step, because the trajectory of the Radau solver (an implicit Runge-Kutta method of `scipy.integrate.solve_ivp`) changes between machines. A pass means that the circle lies in the band.

??? info "Test details"
    - Reference: Rufu & Canup (2020), Section 3.1 (p. 7) and Figure 3, evection-resonance capture case.
    - Tolerance: the crossing of e = 0.1 between 2e4 and 4e4 yr.
    - Test id: `tests/integration/test_slow_orbit_evection_ctl.py::test_resonance_capture_occurs_within_expected_time_window`
    - Command: `pytest -m reference_pinned tests/integration/test_slow_orbit_evection_ctl.py --validation-plots` (slow tier)

## Peak eccentricity in the evection resonance

**Why this check exists.** The resonance drives the eccentricity to a peak at a given distance of the satellite. A wrong resonance term moves the peak or lowers it without an error message.

**What it tests.** With the same run as above, which stops at 5.2e4 yr, the highest eccentricity up to that time must reach at least 0.6, at a satellite distance $a'$ between 10 and 13 Earth radii.

**How we know the right answer.** Rufu & Canup (2020), Section 3.1 (p. 8), state that the orbit stops growing at $a' \approx 11.4$ Earth radii with $e \approx 0.7$. Their Figure 3 shows this at about 4.6e4 yr. The run recorded in the test file has its highest eccentricity, e = 0.746, at $a'$ = 12.14 Earth radii and 5.20e4 yr, its last step. This is about 6 % farther out than in the paper. The bounds $e \ge 0.6$ and $a'$ from 10 to 13 Earth radii are a regression envelope around that run, wide enough for the run-to-run changes of the Radau solver, not a tolerance from the paper.

**Why it matters.** The peak eccentricity and its distance set how far the resonance moves the satellite orbit in a run with `ps1d_evec`.

**Known limit.** The test keeps the tidal response fixed for 200 yr at a time. Near the peak this makes $a'$ go up and down between about 12.1 and 12.3 Earth radii from one step to the next. With steps of 50 yr or 25 yr from 4e4 yr on, these jumps are absent: the orbit stops growing at $a'$ = 12.04 Earth radii and 5.12e4 yr with e of about 0.73, about 6 % farther out than in the paper. This difference has no explanation yet. The run of the test ends before the orbit contracts, so the contraction in Figure 3 of the paper is not asserted.

![Peak eccentricity and its satellite distance against the asserted region](../../assets/validation/orbit_evection_peak_eccentricity.svg#only-light){ width="80%" }
![Peak eccentricity and its satellite distance against the asserted region](../../assets/validation/orbit_evection_peak_eccentricity_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the satellite distance $a'$ in Earth radii $R_\oplus$, and the y-axis the eccentricity $e$. The circle is the asserted peak of the run, shown to 3 significant digits in $a'$ and 2 in $e$ against round-off between platforms. The grey region is the asserted condition: $e \ge 0.6$ at $a'$ between 10 and 13 $R_\oplus$. The hollow square is the point where the orbit stops growing in Rufu & Canup (2020), Section 3.1: $e \approx 0.7$ at $a' \approx 11.4\,R_\oplus$ (context). As in the case above, only the asserted peak is drawn. A pass means that the circle lies in the grey region.

??? info "Test details"
    - Reference: Rufu & Canup (2020), Section 3.1 (p. 8) and Figure 3 (a' about 11.4 R_earth and e about 0.7 when the orbit stops growing).
    - Tolerance: peak e of at least 0.6 at a' between 10 and 13 R_earth.
    - Test id: `tests/integration/test_slow_orbit_evection_ctl.py::test_peak_eccentricity_matches_reference_location`
    - Command: `pytest -m reference_pinned tests/integration/test_slow_orbit_evection_ctl.py --validation-plots` (slow tier)

## Re-derivation note

The orchestrator populates `plan_sat_am` from

```
L_total = I_planet * omega_planet + M_satellite * sqrt(G (M_planet + M_sat) a_sat)
```

with `I_planet = (2/5) M_planet R_planet^2` for a solid sphere. This is the
Korenaga (2023) Eq. 60 form, equivalent to the textbook reduced-mass
orbital angular momentum `L_orb = mu * sqrt(G (M_pl + M_sat) a)` in the
`M_sat << M_planet` limit (where `mu = M_pl M_sat / (M_pl + M_sat) -> M_sat`).
For the Earth-Moon system the substitution has a 1.2% relative error.

For Earth parameters, the two components evaluate to

| Component | Value (kg m^2 / s) |
|---|---|
| Spin term `I_planet * omega_planet` (24-hr rotation, 1 M_earth, R_earth) | ~7.05e33 |
| Orbital term `M_sat * sqrt(G (M_pl + M_sat) a)` (Earth-Moon distance, lunar mass) | ~2.89e34 |
| **Total `L_planet+sat`** | **~3.60e34** |

The orbital component agrees with Touma & Wisdom (1994), who report the
present-day Earth-Moon orbital angular momentum as ~2.85e34 kg m^2 / s.
The total system angular momentum (spin + orbital) is ~3.6e34 kg m^2 / s,
which is what `plan_sat_am` starts from; `ps1d` and `ps1d_evec` update it during the run. The
reference-pinned test brackets the total in `[1e34, 1e35]` kg m^2 / s; a
regression that swaps `M_sat` for `M_planet` in the orbital prefactor
would land at ~2.4e36 kg m^2 / s, well outside the bracket.

## Eq. 58-59: rotation and semi-major-axis rate equations

No test on this page checks Eq. 58-59; this section is background for the cases above.

Korenaga (2023) Eq. 58 gives the planet's spin-down rate,

```
dOmega/dt = -E_tide_dot / (I*Omega + G*M_pl*M_sat*I / (a*(L - I*Omega)))
```

where `E_tide_dot` is the tidal power dissipated in the planet (positive,
W) and `L` is the conserved total angular momentum from Eq. 60. The minus
sign makes the spin slow whenever tidal energy is dissipated, matching
the expectation that dissipation transfers angular momentum from the
planet's spin to the satellite's orbit. Eq. 59 for the semi-major axis,

```
da/dt = -2*I*a / (L - I*Omega) * dOmega/dt
```

follows directly from differentiating the Eq. 60 closure at constant `L`
and solving for `da/dt`: whenever the planet's spin slows, the orbit
expands, provided `L > I*Omega` (the prograde-satellite regime PROTEUS
targets).

[^cite-korenaga2023]: J. Korenaga, *[Rapid solidification of Earth’s magma ocean limits early lunar recession](https://doi.org/10.1016/j.icarus.2023.115564)*, Icarus, 400, 115564, 2023. [SciX](https://scixplorer.org/abs/2023Icar..40015564K/abstract).

[^cite-ragozzine2009]: D. Ragozzine, A. S. Wolf, *[Probing the interiors of very hot Jupiters using transit light curves](https://doi.org/10.1088/0004-637X/698/2/1778)*, The Astrophysical Journal, 698, 1778-1794, 2009. [SciX](https://scixplorer.org/abs/2009ApJ...698.1778R/abstract).

[^cite-touma1994]: J. Touma, J. Wisdom, *[Evolution of the Earth-Moon system](https://doi.org/10.1086/117209)*, The Astronomical Journal, 108, 1943-1961, 1994. [SciX](https://scixplorer.org/abs/1994AJ....108.1943T/abstract).

[^cite-rufu2020]: R. Rufu, R. M. Canup, *[Tidal Evolution of the Evection Resonance/Quasi-Resonance and the Angular Momentum of the Earth-Moon System](https://doi.org/10.1029/2019je006312)*, Journal of Geophysical Research: Planets, 125, e2019JE006312, 2020. [SciX](https://scixplorer.org/abs/2020JGRE..12506312R/abstract).

[^cite-correia2022]: A. C. M. Correia, E. F. S. Valente, *[Tidal evolution for any rheological model using a vectorial approach expressed in Hansen coefficients](https://doi.org/10.1007/s10569-022-10079-3)*, Celestial Mechanics and Dynamical Astronomy, 134, 24, 2022. [SciX](https://scixplorer.org/abs/2022CeMDA.134...24C/abstract).
