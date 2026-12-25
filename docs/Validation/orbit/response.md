# Validation: `src/proteus/orbit/response.py` and `src/proteus/orbit/heat.py`

## What this page checks

The tide of a star changes the spin of a planet and heats its interior. If this part is wrong, a planet has the wrong day length and the wrong tidal heat. This page compares the final spin, the tidal torque and the tidal heat of `proteus.orbit.response` with published results. The last case uses the conservation of energy: it checks that `proteus.orbit.heat` gives the interior the energy that spin and orbit lose.

The Love number $k_2$ measures how much a planet deforms. Each test takes the tidal loss, $-\mathrm{Im}(k_2)$, from a formula and samples it as PROTEUS samples Obliqua, so it needs no Obliqua. The section [Response at the present rotation](../../Explanations/orbit.md#response-at-the-present-rotation) explains how `sp1d` uses the loss.

Each case says what can go wrong, how we know the right answer and how to read its plot. The box "Test details" gives the reference, the tolerance and the command.

## Spin of Titan against its Maxwell time

**Why this check exists.** A sampled loss can have a wrong slope or a wrong value near zero frequency. The spin at which the torque is zero then moves.

**What it tests.** A Maxwell body acts as a solid for fast loads and flows for slow loads. The Maxwell time $\tau_\mathrm{M}$, viscosity over rigidity, separates the 2 ranges. The test takes the mass, radius and orbit of Titan and finds the spin without a torque for 61 values of $\tau_\mathrm{M}\,n$, where $n$ is the orbital frequency. The code must agree with the published curve.

**How we know the right answer.** Makarov (2015)[^cite-makarov2015], Fig. 2, shows this spin for the same body. We read the figure twice: once from the pixels (54 points) and once from its vector paths (61 points).

**Why it matters.** The curve shows that a warm, soft body rotates slightly faster than its orbit, while a cold, stiff body does not.

**Known limit.** For a loss proportional to frequency and a small eccentricity $e$, the spin is larger than the orbital frequency by the fraction $6e^2$. At the left end of the published curve, this fraction is 0.8 % larger. The paper does not explain this difference, and the tolerance includes it.

![Spin of Titan without a torque against its Maxwell time](../../assets/validation/orbit_response_titan_spin.svg#only-light){ width="80%" }
![Spin of Titan without a torque against its Maxwell time](../../assets/validation/orbit_response_titan_spin_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The horizontal axis is the base-10 logarithm of the Maxwell time in units of $1/n$. The vertical axis is $\omega/n - 1$ in parts per thousand, the fraction by which the spin $\omega$ is larger than $n$. The line is PROTEUS and the band is the tolerance. The circles are every third point of the second read of the published curve. The dashed line is the spin for a loss proportional to frequency. A pass means that all points of both reads lie in the band and agree with each other within its half width, also the points that the plot does not show.

??? info "Test details"
    - Reference: Makarov (2015), Fig. 2, Table 1 and Eq. 11; data in `tests/validation/data/orbit_response/makarov2015_fig2.csv`.
    - Tolerance: 2 % of $6e^2$ for both reads of the figure.
    - Test id: `tests/orbit/test_response.py::test_spin_of_titan_matches_makarov_2015`
    - Command: `pytest -m reference_pinned tests/orbit/test_response.py --validation-plots`
    - Last compared: 2026-12-22.

## Spin of a planet with a constant time lag

**Why this check exists.** At exact resonance the tidal call finds no loss in the main mode. A step that keeps this zero lets the planet drift away from its true equilibrium.

**What it tests.** With a constant time lag, the loss is proportional to the forcing frequency. A liquid planet responds in almost this way. The test uses eccentricities $e$ of 0.01, 0.1 and 0.2 and 2 starts:

- From 1.3 orbital frequencies, `sp1d` follows the loss until the spin no longer changes.
- From 1.0 orbital frequencies, the planet keeps the Love numbers of the tidal call. This run must miss the answer by more than 0.05 orbital frequencies.

**How we know the right answer.** Hut (1981)[^cite-hut1981], Eq. 42, gives the spin without a torque in closed form:

| Eccentricity | Spin \[orbital frequencies\] |
|---|---|
| 0.01 | 1.0006000 |
| 0.1 | 1.0600588 |
| 0.2 | 1.2419063 |

**Why it matters.** A magma ocean planet on an eccentric orbit reaches this state, and its tidal heat depends on it.

![Final spin against eccentricity for a constant time lag](../../assets/validation/orbit_response_time_lag_spin.svg#only-light){ width="80%" }
![Final spin against eccentricity for a constant time lag](../../assets/validation/orbit_response_time_lag_spin_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The horizontal axis is the eccentricity and the vertical axis is the final spin in orbital frequencies. The line is the closed form, and the dotted line is its limit $1 + 6e^2$ at small eccentricity. The filled circles are the runs from 1.3. They must lie on the line; the tolerance is too small to see. The open squares are the runs from 1.0 with the kept Love numbers. They must miss the line by more than 0.05.

??? info "Test details"
    - Reference: Hut (1981), Eqs. 11 and 42 (closed form).
    - Tolerance: 1e-4 orbital frequencies.
    - Test id: `tests/orbit/test_response.py::test_spin_settles_at_the_constant_time_lag_equilibrium`
    - Command: `pytest -m reference_pinned tests/orbit/test_response.py --validation-plots`
    - Last compared: 2026-12-22.

## Resonance that stops a planet that spins down

**Why this check exists.** A narrow torque peak surrounds each resonance. A solver that steps over the peak, or a loss with the wrong width, lets the planet pass a resonance that must hold it.

**What it tests.** An Andrade body follows the Maxwell law with extra loss at high frequency, as rock does. The planet starts at 5.6 orbital frequencies with $e$ = 0.2. For rigidities of $10^9$, $10^{11}$ and $10^{13}$ Pa, the test takes a viscosity 0.3 dex (a factor 2) on each side of each published boundary:

- Above the boundary, the planet must stop at this resonance.
- Below it, the planet must pass. It must stop at the next resonance that the figure gives for its viscosity, or at 1:1.

**How we know the right answer.** Walterová & Běhounková (2020)[^cite-walterova2020], Fig. 3, left panel, gives the final resonance for each viscosity and rigidity. Two independent reads of the boundaries agree within 0.19 dex.

**Why it matters.** The resonance sets the length of the solar day of a planet close to its star.

**Known limit.** The planet of the paper has an elastic lid of 50 km, and the planet of the test has none. The test does not show an error in a boundary that is smaller than 0.3 dex.

![Final resonance for each viscosity and rigidity](../../assets/validation/orbit_response_resonance_map.svg#only-light){ width="80%" }
![Final resonance for each viscosity and rigidity](../../assets/validation/orbit_response_resonance_map_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The horizontal axis is the base-10 logarithm of the mantle viscosity in Pa s, and the vertical axis is that of the rigidity in Pa. Each grey line is a published boundary: to its right, the planet stops at the named resonance or at a higher one. Each mark is one run of PROTEUS, and its shape gives the final state. A pair of marks belongs to each boundary at each rigidity; in the top row, 2 squares lie on each other. A pass means that the right mark of the pair has the named resonance, and the left mark has the state of the region in which it lies.

??? info "Test details"
    - Reference: Walterová & Běhounková (2020), Fig. 3, left panel; data in `tests/validation/data/orbit_response/walterova2020_fig3.csv`.
    - Tolerance: 0.3 dex in viscosity; the final spin is within 0.02 of the expected resonance, or within 0.05 of 1:1.
    - Test id: `tests/orbit/test_response.py::test_despinning_planet_stops_at_the_resonance_of_walterova_2020`
    - Command: `pytest -m reference_pinned tests/orbit/test_response.py --validation-plots`
    - Last compared: 2026-12-22.

## Capture of a cold planet at 3:2

**Why this check exists.** The planet needs many orbit steps to spin down. The code must find each step in which the kept Love numbers fail.

**What it tests.** A cold Andrade planet starts at 1.7 orbital frequencies and spins down in 8 steps of 700 yr. At $e$ = 0.1 it must stop at 1.5, and at $e$ = 0.01 it must reach 1.0. With the Love numbers of each call kept for the whole step, the planet runs through 1.5 at both eccentricities.

**How we know the right answer.** Makarov et al. (2018)[^cite-makarov2018], Sect. 8, give the rule for a planet without a permanent bulge. The combined torque of the other modes pulls the spin through the resonance. The planet stops when the torque peak of the resonance is larger than this combined torque. The test compares the 2 torques. The peak is larger at $e$ = 0.1 and smaller at $e$ = 0.01.

**Why it matters.** A planet at 3:2 has a day side that moves. A planet at 1:1 has a permanent day side.

![Spin of a cold planet that spins down](../../assets/validation/orbit_response_capture.svg#only-light){ width="80%" }
![Spin of a cold planet that spins down](../../assets/validation/orbit_response_capture_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The horizontal axis is time in kyr and the vertical axis is the spin in orbital frequencies. The filled marks are PROTEUS after each step. The open marks with dotted lines show the planet with the kept Love numbers. A pass means that the last filled marks lie at 1.5 for $e$ = 0.1 and at 1.0 for $e$ = 0.01, and that both last open marks lie near 1.0.

??? info "Test details"
    - Reference: Makarov et al. (2018), Sect. 8, capture rule for a planet without a permanent bulge.
    - Tolerance: 1e-4 orbital frequencies on the final spin, and 0.02 with the kept Love numbers.
    - Test id: `tests/orbit/test_response.py::test_cold_planet_stops_in_the_3_2_resonance_only_when_its_peak_wins`
    - Command: `pytest -m reference_pinned tests/orbit/test_response.py --validation-plots`
    - Last compared: 2026-12-22.

## Torque and heat for a constant time lag

**Why this check exists.** The final spin depends only on the ratio of the torques. A common factor on all rates leaves it unchanged, but gives the wrong time scale and the wrong heat.

**What it tests.** The test compares the rates of spin, semi-major axis and eccentricity, and the tidal power, with closed forms. It uses spins of 1.0 and 1.5 orbital frequencies and 5 eccentricities from 0.01 to 0.4. It also checks the power of the modes of order 0, which do not depend on the spin.

**How we know the right answer.** Hut (1981), Eqs. 9 to 11, gives the 3 rates for a constant time lag. The power is the energy that the spin and the orbit lose. The power of order 0 follows from the change of the distance to the star along the orbit.

**Why it matters.** The rates set how fast the planet spins down and how much heat its interior receives.

![Tidal torque and power against eccentricity](../../assets/validation/orbit_response_torque_power.svg#only-light){ width="95%" }
![Tidal torque and power against eccentricity](../../assets/validation/orbit_response_torque_power_dark.svg#only-dark){ width="95%" }

**How to read the plot.** The horizontal axis is the eccentricity. The left panel shows the size of the torque on the spin in N m, and the right panel shows the tidal power in W. The lines are the closed forms, and the marks are the asserted values of PROTEUS at the 2 spins. The dip in the left panel is the eccentricity at which the torque at 1.5 orbital frequencies changes sign. The plot does not show the part of order 0, which the test also asserts. A pass means that all marks lie on their lines; the tolerance is too small to see.

??? info "Test details"
    - Reference: Hut (1981), Eqs. 9 to 11 (closed form).
    - Tolerance: relative 2e-4.
    - Test id: `tests/orbit/test_response.py::test_torque_and_power_match_hut_1981`
    - Command: `pytest -m reference_pinned tests/orbit/test_response.py --validation-plots`
    - Last compared: 2026-12-22.

## Energy balance of a despinning planet

**Why this check exists.** The mantle takes its tidal heat before the orbit advances. If the code uses the heating rate of the last tidal call, or forgets a step that the interior did not finish, the mantle gets more or less heat than the tide releases.

**What it tests.** A liquid planet starts at 1.5 orbital frequencies and plans 8 steps of 300 yr. A cold planet starts at 1.7 orbital frequencies and plans 8 steps of 700 yr. The eccentricity is 0.1. The interior stops after 30 % of step 2 and 60 % of step 6, which shortens these steps, and it fails in step 4. The sum of the heat taken and the heat still owed must equal the energy lost after every step. At the end, the heat alone must equal it too.

**How we know the right answer.** Energy is conserved. The energy of the spin is $C\omega^2/2$, and the energy of the orbit is $-G M_\star M / (2a)$. Here, $C$ is the moment of inertia (kg m$^2$), $\omega$ the spin (rad/s), $G$ the gravitational constant, $M_\star$ and $M$ the masses of the star and the planet (kg), and $a$ the semi-major axis (m). The test takes the energy lost from these 2 terms, so it does not use the tidal power of the code.

**Why it matters.** The tidal heat sets how long a magma ocean stays liquid. A planet that spins down fast releases much of this heat within a few steps.

**Known limit.** The interior of this test only records its heat. It has no temperature, and its moment of inertia is constant. The plot does not show the heat still owed, which the test adds after every step.

![Heat taken by the interior and energy lost by spin and orbit](../../assets/validation/orbit_response_heat_balance.svg#only-light){ width="95%" }
![Heat taken by the interior and energy lost by spin and orbit](../../assets/validation/orbit_response_heat_balance_dark.svg#only-dark){ width="95%" }

**How to read the plot.** The horizontal axis is time in kyr, and the vertical axis is energy in $10^{26}$ J since the start. The line is the energy that spin and orbit lost. The filled circles are the heat that the interior took. The open squares show the heat if each step used the heating rate of the last tidal call. The step that fails adds no heat, so its circle lies below the line, and the next circle must be on the line again. The early stops give smaller gaps, some too small to see. A pass means that the last circle lies on the line. The squares must miss the circles by more than 10 % somewhere.

??? info "Test details"
    - Reference: conservation of energy (closed form).
    - Tolerance: relative 1e-6 for the heat taken plus the heat owed after each step, and for the heat taken after step 5; 1 % for the heat taken at the end.
    - The test must also see the errors: all sums run from the start. After the failed step 4, the heat taken is below 95 % of the energy lost. After at least 1 step, the heat of the last tidal calls misses the heat taken by more than 10 %.
    - Test id: `tests/orbit/test_heat.py::test_interior_of_a_despinning_planet_takes_the_energy_lost`
    - Command: `pytest -m reference_pinned tests/orbit/test_heat.py --validation-plots`
    - Last compared: 2026-12-22.

[^cite-makarov2015]: V. V. Makarov, *[Equilibrium rotation of semiliquid exoplanets and satellites](https://doi.org/10.1088/0004-637X/810/1/12)*, The Astrophysical Journal, 810, 12, 2015. [SciX](https://scixplorer.org/abs/2015ApJ...810...12M/abstract).

[^cite-hut1981]: P. Hut, *Tidal evolution in close binary systems*, Astronomy and Astrophysics, 99, 126-140, 1981. [SciX](https://scixplorer.org/abs/1981A&A....99..126H/abstract).

[^cite-walterova2020]: M. Walterová, M. Běhounková, *[Thermal and Orbital Evolution of Low-mass Exoplanets](https://doi.org/10.3847/1538-4357/aba8a5)*, The Astrophysical Journal, 900, 24, 2020. [SciX](https://scixplorer.org/abs/2020ApJ...900...24W/abstract).

[^cite-makarov2018]: V. V. Makarov, C. T. Berghea, M. Efroimsky, *[Spin-orbital Tidal Dynamics and Tidal Heating in the TRAPPIST-1 Multiplanet System](https://doi.org/10.3847/1538-4357/aab845)*, The Astrophysical Journal, 857, 142, 2018. [SciX](https://scixplorer.org/abs/2018ApJ...857..142M/abstract).
