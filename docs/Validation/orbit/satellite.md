# Validation: `src/proteus/orbit/satellite.py`

## What this page checks

How far does the moon move as tides heat the planet or gas escapes?
A wrong sign in the tidal torque would send the moon in the wrong direction.
The first test checks the initial angular momentum of a circular orbit. The second uses this momentum and the heat loss to predict the day length and the lunar distance at fixed masses and moment of inertia.
A third test checks the expansion of a circular orbit as gas escapes.
The other 2 tests measure when the Moon enters the evection resonance and how high its orbital eccentricity rises.

## Angular momentum of the Earth-Moon system

**Why this check exists.** Both bodies orbit their common centre of mass. Assigning the whole separation to the Moon overestimates the orbital momentum.

**What it tests.** At a separation of 384,400 km and a 24 h day, `ps0d` sets `plan_sat_am` to the spin of Earth plus the angular momentum of the orbit.

**How we know the right answer.** For each body multiply its mass by the square of its distance from the centre of mass and by the orbital frequency. Add both terms and Earth's spin. This is equivalent to using the reduced mass in place of the lunar mass in Korenaga (2023)[^cite-korenaga2023], Eq. 60.

**Why it matters.** The angular momentum fixes the day length at each lunar distance.

![Initial angular momentum](../../assets/validation/orbit_satellite_earth_moon_am.svg#only-light)
![Initial angular momentum](../../assets/validation/orbit_satellite_earth_moon_am_dark.svg#only-dark)

**How to read the plot.** The vertical axis gives total angular momentum in units of $10^{34}$ kg m²/s. The first bar includes the motion of both bodies about their common centre of mass. The second bar, from `ps0d`, must match it. The third bar shows the excess if the Moon alone orbits at the full separation.

??? info "Test details"
    - Reference model from Korenaga (2023), Eq. 60, with both bodies about the centre of mass.
    - Relative tolerance of 1e-13 on total angular momentum.
    - `tests/orbit/test_satellite.py::test_ps0d_initial_momentum`
    - `pytest tests/orbit/test_satellite.py -m reference_pinned --validation-plots`

## Where the spin energy goes

**Why this check exists.** Earth spins down as the Moon recedes. A sign error can give both trends and still leave too little energy for heat.

**What it tests.** Start with a 4 h day and a circular orbit at 3.5 or 5 Earth radii. Prescribe a constant tidal power of $3\times10^{15}$ W for 2 Myr. This is a test of the [orbital equations](../../Explanations/orbit.md#how-heat-changes-a-circular-orbit), not a reconstruction of lunar history.

**How we know the right answer.** The mechanical energy is the sum of spin energy and orbital energy. Subtract the heat released since the start. At fixed angular momentum the resulting energy gives the new separation and day length independently of the torque solver. The sign follows Zahnle et al. (2015)[^cite-zahnle2015], [Eq. 27 of the manuscript](https://arxiv.org/pdf/1508.01467#page=17).

**Why it matters.** The energy that moves the Moon outwards cannot also heat the mantle.

![Distance and day at constant power](../../assets/validation/orbit_satellite_power.svg#only-light)
![Distance and day at constant power](../../assets/validation/orbit_satellite_power_dark.svg#only-dark)

**How to read the plot.** Both panels show time in Myr on the horizontal axis. Panel (a) gives the distance in Earth radii (6,335,439 m here). The lower curve starts at 3.5 radii and the upper one at 5. Panel (b) uses the same colours for the day length in hours. The circles from `ps0d` must lie on the curves from energy conservation.

A separate check starts with a 24 h day and a separation of 384,400 km.
A flux of 1 W/m² for 1 Myr supplies the same heat as 10 W/m² for 0.1 Myr.
Both prescribed intervals exceed the spin limit. Each must produce one warning and account for all the heat.
With the [interior step limit](../../Explanations/orbit.md#how-tidal-heat-limits-the-interior-step) active, the test checks that the orbit stays within both limits for inward and outward motion.

**Can the tutorial reach the limit?** A copy of `tutorial_earth_moon.toml` with `ps0d`, Obliqua, Aragog and Zalmoxis reaches it in the first orbital advance.
At year 1 the tidal power is $7.39619\times10^{20}$ W and the moment of inertia is $8.087\times10^{37}$ kg m².
The predicted step is 0.315826 yr.
To locate the first excess, this diagnostic bypasses the predicted limit and requests a full year.
The interior recalculates the power and moment of inertia for the trial.
PROTEUS uses the preceding structure because some core pressures lie outside the pressure range of the Zalmoxis core temperature table.
At a tidal power of $7.38822\times10^{20}$ W, the first excess occurs on substep 45, after 0.358513 yr.
The distance increases by 1.02049% and the spin rate falls by 0.09663%.
These values describe the trial for data row 5. The last saved row is row 4 at year 1.

A separate orbit calculation holds the power and moment of inertia ($8.08451\times10^{37}$ kg m²) from the trial fixed.
With these inputs the predicted step is 0.316167 yr and the distance increases by 0.90022%, below the 1% limit.

??? info "Test details"
    - At fixed total momentum $L$, solve $(L-h)^2/(2I)-GMm/(2a)=E_0-Pt$ for the outward orbit. Here $h$ is orbital momentum and $I=0.33MR^2$.
    - The final distances are 4.26475 and 5.72235 Earth radii, rounded for display.
    - Relative tolerances are 1e-8 for distance and day, 1e-10 for momentum, and 1e-4 for the heat over 1 yr at 3.5 radii.
    - `tests/orbit/test_satellite.py::test_ps0d_constant_power` and `test_ps0d_mechanical_loss_equals_heat`
    - `test_ps0d_completes_excess_drift` checks the heat over the whole step to a relative tolerance of 1e-4. The last substep can be the first to exceed a limit.
    - `pytest tests/interior_energetics/test_timestep.py -k ps0d_limits_the_heat_interval` checks that the larger of the two changes relative to its limit lies between 0.89 and 0.91.
    - `pytest tests/orbit/test_satellite.py -k ps0d --validation-plots`

## Slow loss of planet mass

**Why this check exists.** Gas that escapes from the planet takes some of the angular momentum of the pair. Keeping all of it in the orbit makes the moon recede too far.

**What it tests.** The test reduces the planet mass supplied to `ps0d` by 5.2077% in 20 equal steps. The moon has 0.0123 times the initial planet mass. The orbit starts circular and there is no tidal heating.

**How we know the right answer.** With slow isotropic loss, the [specific orbital angular momentum](../../Explanations/orbit.md#how-a-change-in-planet-mass-affects-the-moon) stays constant. The orbit expands by a factor of 1.05423428. A separate calculation integrates the relative acceleration of the two bodies. The planet loses the same mass at a constant rate over 200 initial orbital periods in one run and 800 in the other.

**Why it matters.** The orbit can expand even when the planet supplies no tidal heat. The change in distance affects the orbital period and the next tidal torque.

![Distance during mass loss and excess at fixed orbital momentum](../../assets/validation/orbit_satellite_mass_loss.svg#only-light)
![Distance during mass loss and excess at fixed orbital momentum](../../assets/validation/orbit_satellite_mass_loss_dark.svg#only-dark)

**How to read the plot.** The horizontal axis gives the fraction of the initial planet mass lost in percent. In (a), the circles give the `ps0d` distance relative to its initial value. The line shows the solution for 200 periods. The test compares the circles with both runs. In (b), the curve shows the percentage by which conservation of the full orbital angular momentum would overestimate the distance.

??? info "Test details"
    - **Comparison date.** 21 December 2026.
    - **Reference.** Veras et al. (2011)[^cite-veras2011], Eq. 18, p. 2107.
    - **Tolerance.** Compare $a/a_0=(M_0+m)/(M+m)$ with `ps0d` to a relative tolerance of $10^{-12}$.
    - **Two-body calculation.** Integrate $\ddot{\mathbf r}=-G(M+m)\mathbf r/r^3$ and infer the instantaneous semimajor axis from the orbital energy. The relative tolerance of $10^{-8}$ allows for small variations within an orbit. At fixed orbital momentum the final ratio would be 1.05564221.
    - **Test id.** `tests/orbit/test_satellite.py::test_ps0d_mass_loss`
    - **Command.** `pytest tests/orbit/test_satellite.py::test_ps0d_mass_loss -m reference_pinned --validation-plots`

## Capture into the evection resonance

**Why this check exists.** In the evection resonance the precession of the lunar orbit matches the orbital period of the Earth around the Sun, and the eccentricity of the satellite orbit grows. A wrong tidal rate or a wrong resonance term changes when the capture happens, or stops it, without an error message.

**What it tests.** The test runs `evolve_orbit_satellite` with `model='ps1d_evec'`, the model of Correia & Valente (2022)[^cite-correia2022] with the evection terms of Rufu & Canup (2020)[^cite-rufu2020], and a constant-time-lag tidal response, from the initial conditions of the Figure 3 case of Rufu & Canup (2020). The eccentricity must cross 0.1 between 2e4 and 4e4 yr.

**How we know the right answer.** Rufu & Canup (2020), Figure 3, captures at about 2.4e4 yr. The run recorded in the test file crossed 0.1 at 2.58e4 yr. The window from 2e4 to 4e4 yr is a regression envelope around that run, not a tolerance from the paper.

**Why it matters.** The capture time sets when the eccentricity of the satellite orbit starts to grow in a run with `ps1d_evec`.

**Known limit.** The test checks a time window, not the full eccentricity history.

![First step with eccentricity above 0.1 against the asserted time window](../../assets/validation/orbit_evection_capture_time.svg#only-light){ width="80%" }
![First step with eccentricity above 0.1 against the asserted time window](../../assets/validation/orbit_evection_capture_time_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the time and the y-axis the eccentricity $e$. The circle is the first step of the run with $e > 0.1$, the asserted capture into the resonance. The dashed line is $e$ = 0.1, and the grey band the asserted window from 2e4 to 4e4 yr. The plot shows only this step, because the trajectory of the Radau solver (an implicit Runge-Kutta method of `scipy.integrate.solve_ivp`) changes between machines. A pass means that the circle lies in the band.

??? info "Test details"
    - Reference: Rufu & Canup (2020), Figure 3 evection-resonance capture case.
    - Tolerance: the crossing of e = 0.1 between 2e4 and 4e4 yr.
    - Test id: `tests/integration/test_slow_orbit_evection_ctl.py::test_resonance_capture_occurs_within_expected_time_window`
    - Command: `pytest -m reference_pinned tests/integration/test_slow_orbit_evection_ctl.py --validation-plots` (slow tier)

## Peak eccentricity in the evection resonance

**Why this check exists.** The resonance drives the eccentricity to a peak at a given distance of the satellite. A wrong resonance term moves the peak or lowers it without an error message.

**What it tests.** With the same run as above, which stops at 5.2e4 yr, the highest eccentricity up to that time must reach at least 0.6, at a satellite distance $a'$ between 10 and 13 Earth radii.

**How we know the right answer.** The test file gives the values of Rufu & Canup (2020), Figure 3: a peak at e of about 0.72 to 0.724 at $a'$ of about 11.89 Earth radii, at about 5.2e4 yr. The run recorded in the test file peaked at e = 0.744 at $a'$ = 12.33 Earth radii and 5.18e4 yr, about 4 % above the reference in $a'$. The bounds $e \ge 0.6$ and $a'$ from 10 to 13 Earth radii are a regression envelope around that run, wide enough for the run-to-run changes of the Radau solver, not a tolerance from the paper.

**Why it matters.** The peak eccentricity and its distance set how far the resonance moves the satellite orbit in a run with `ps1d_evec`.

**Known limit.** The contraction after the peak ($a'$ falling to about 10.2 Earth radii by 1e5 yr in the reference) is not asserted.

![Peak eccentricity and its satellite distance against the asserted region](../../assets/validation/orbit_evection_peak_eccentricity.svg#only-light){ width="80%" }
![Peak eccentricity and its satellite distance against the asserted region](../../assets/validation/orbit_evection_peak_eccentricity_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the satellite distance $a'$ in Earth radii $R_\oplus$, and the y-axis the eccentricity $e$. The circle is the asserted peak of the run, shown to 3 significant digits in $a'$ and 2 in $e$ against round-off between platforms. The grey region is the asserted condition: $e \ge 0.6$ at $a'$ between 10 and 13 $R_\oplus$. The hollow square is the peak of Rufu & Canup (2020), Figure 3, as the test file gives it: $e \approx 0.72$ at $a' \approx 11.89\,R_\oplus$ (context). As in the case above, only the asserted peak is drawn. A pass means that the circle lies in the grey region.

??? info "Test details"
    - Reference: Rufu & Canup (2020), Figure 3 (peak e about 0.72 to 0.724 at a' about 11.89 R_earth, t about 5.2e4 yr).
    - Tolerance: peak e of at least 0.6 at a' between 10 and 13 R_earth.
    - Test id: `tests/integration/test_slow_orbit_evection_ctl.py::test_peak_eccentricity_matches_reference_location`
    - Command: `pytest -m reference_pinned tests/integration/test_slow_orbit_evection_ctl.py --validation-plots` (slow tier)

[^cite-korenaga2023]: J. Korenaga, *[Rapid solidification of Earth’s magma ocean limits early lunar recession](https://doi.org/10.1016/j.icarus.2023.115564)*, Icarus, 400, 115564, 2023. [SciX](https://scixplorer.org/abs/2023Icar..40015564K/abstract).

[^cite-rufu2020]: R. Rufu, R. M. Canup, *[Tidal Evolution of the Evection Resonance/Quasi-Resonance and the Angular Momentum of the Earth-Moon System](https://doi.org/10.1029/2019je006312)*, Journal of Geophysical Research: Planets, 125, e2019JE006312, 2020. [SciX](https://scixplorer.org/abs/2020JGRE..12506312R/abstract).

[^cite-correia2022]: A. C. M. Correia, E. F. S. Valente, *[Tidal evolution for any rheological model using a vectorial approach expressed in Hansen coefficients](https://doi.org/10.1007/s10569-022-10079-3)*, Celestial Mechanics and Dynamical Astronomy, 134, 24, 2022. [SciX](https://scixplorer.org/abs/2022CeMDA.134...24C/abstract).

[^cite-zahnle2015]: K. J. Zahnle, R. Lupu, A. Dobrovolskis, N. H. Sleep, *[The tethered Moon](https://doi.org/10.1016/j.epsl.2015.06.058)*, Earth and Planetary Science Letters, 427, 74-82, 2015.

[^cite-veras2011]: D. Veras, M. C. Wyatt, A. J. Mustill, A. Bonsor, J. J. Eldridge, *[The great escape: how exoplanets and smaller bodies desert dying stars](https://doi.org/10.1111/j.1365-2966.2011.19393.x)*, Monthly Notices of the Royal Astronomical Society, 417, 2104-2123, 2011. [SciX](https://scixplorer.org/abs/2011MNRAS.417.2104V/abstract).
