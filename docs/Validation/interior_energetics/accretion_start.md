# Validation: the start at the temperature after accretion

## What this page checks

This page checks how hot a planet starts with `planet.temperature_mode = "accretion"`. The heat of growth warms and melts the planet from the temperature of star light, and the mantle then lies on one isentrope, the temperature profile at constant entropy ([Start at the temperature after accretion](../../Explanations/accretion_start.md)). The page has 3 cases:

- The first case checks the temperature that star light alone gives the planet.
- The second case checks the temperature at depth of 2 solved planets, of 1 and 5 Earth masses.
- The third case compares the temperature at the core-mantle boundary (CMB) with the values of White & Li (2025)[^cite-white2025].

Validation means here that a test runs the code on a case whose answer is known from another source, and checks the result within a stated tolerance. Each case says why the check exists, what it tests, how we know the right answer and why it matters. If the start were wrong, every planet of this mode would begin with the wrong heat, and its magma ocean would live too long or too short.

## Source under test

`Proteus.start` in `src/proteus/proteus.py`, `set_initial_orbit` in `src/proteus/orbit/wrapper.py` and `update_stellar_quantities` in `src/proteus/star/wrapper.py` for the first case. `src/proteus/interior_energetics/accretion_start.py`, with `zalmoxis_solver` in `src/proteus/interior_struct/zalmoxis.py`, for the other 2.

## The structure solve starts from the temperature of star light

**Why this check exists.** The structure solve comes early in the start of a run. If the star, the orbit or the albedo is not set by then, the solve gets a temperature that does not belong to the planet, and the run goes on without an error message.

**What it tests.** The test starts 4 runs with a black body star of 5772 K and 0.9 solar radii, and stops each one after the first structure solve. The orbits are at 0.05 au, at 0.5 au with an eccentricity of 0.8, at 1 au, and at 1 au with an albedo of 0.7. The test reads the temperature from star light (`T_eqm`) that the structure solve receives. A stand-in replaces the structure solve, because the case checks its input and not its result.

**How we know the right answer.** The absorbed and the emitted light of the planet are equal. For a star of radius $R$ and temperature $T_\star$ and an orbit with semi-major axis $a$ and eccentricity $e$, this gives

$$T_\mathrm{eqm} = T_\star \sqrt{\frac{R}{a}} \left(\frac{f_0\, (1 - A)}{\sqrt{1 - e^2}}\right)^{1/4}$$

with the redistribution factor $f_0$ = 0.25 of the test and the albedo $A$. Over an eccentric orbit, the mean light is the light at the distance $a$ divided by $\sqrt{1 - e^2}$.

**Why it matters.** The temperature from star light is the base of the start temperature. A solve that took a fixed 2000 K instead would start a planet at the orbit of the Earth about 1700 K too hot. That error is larger than the 1619 K by which the heat of growth warms a planet of 1 Earth mass with the default shares.

![Temperature from star light against semi-major axis for 3 pairs of eccentricity and albedo, with the 4 runs](../../assets/validation/star_light_start_temperature.svg#only-light){ width="80%" }
![Temperature from star light against semi-major axis for 3 pairs of eccentricity and albedo, with the 4 runs](../../assets/validation/star_light_start_temperature_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the semi-major axis in au and the y-axis the temperature in K, both on log scales. The 3 lines are the exact law for an eccentricity e and an albedo A. The circles are the 4 runs. The dotted line is a fixed 2000 K, a wrong value that the test rejects. A pass means that each circle lies on the line of its e and A.

??? info "Test details"
    - Reference: energy balance of a planet and a black body star (analytical), with the mean of the light over an eccentric orbit.
    - Tolerance: relative $10^{-6}$. Each exact value differs from 2000 K by a factor above 1.5.
    - Test id: `tests/test_proteus.py::test_the_structure_solve_starts_from_the_temperature_of_star_light`
    - Command: `pytest -m reference_pinned tests/test_proteus.py -k star_light --validation-plots`

## The mantle of a solved start lies on one isentrope

**Why this check exists.** The mantle melts over a range of pressures. A profile that crosses the melting curve without the heat of melting jumps in entropy there, and the deep mantle starts more than 1000 K too cold. Such a start can run without an error message, and the energetics module then starts from another profile than the structure.

**What it tests.** The test solves the start of a dry planet of 1 and of 5 Earth masses, with a core of 32 % by mass and 278.3 K from star light. It then takes the temperature of every mantle node and compares it with the isentrope through the surface temperature. The heat between star light and the surface must also equal the heat that the planet keeps, to a relative $10^{-4}$. The solves of this case and of the next one use the core law `power_law` (`interior_energetics.aragog.core_module.adiabat_mode`), not the default `exact`.

**How we know the right answer.** The code reads the isentrope from tables of pressure and entropy, which PROTEUS makes for the energetics module. The test reads the original PALEOS tables of pressure and temperature of Attia et al. (2026)[^cite-attia2026] instead. It searches the temperature at which the entropy of solid and liquid rock, weighted by the melt fraction, equals the entropy of the surface. A fault in the pressure-entropy tables, in the melt fraction or in the structure solve moves the 2 apart.

**Why it matters.** The temperature at depth sets the melt fraction of the mantle and the start temperature of the core.

![Temperature against pressure in the mantle of 1 Earth mass: the nodes of the start on the isentrope, between the solidus and the liquidus](../../assets/validation/accretion_start_isentrope_1.svg#only-light){ width="80%" }
![Temperature against pressure in the mantle of 1 Earth mass: the nodes of the start on the isentrope, between the solidus and the liquidus](../../assets/validation/accretion_start_isentrope_1_dark.svg#only-dark){ width="80%" }
![Temperature against pressure in the mantle of 5 Earth masses: the nodes of the start on the isentrope, above the liquidus](../../assets/validation/accretion_start_isentrope_5.svg#only-light){ width="80%" }
![Temperature against pressure in the mantle of 5 Earth masses: the nodes of the start on the isentrope, above the liquidus](../../assets/validation/accretion_start_isentrope_5_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The first plot is the planet of 1 Earth mass, the second that of 5 Earth masses. Both show the temperature in K against the pressure in GPa, from the surface (left) to the CMB (right). The circles are every eighth node of the start, and the solid line is the isentrope of the pressure-temperature tables. The dashed liquidus, above which all rock is molten, and the dotted solidus, below which all rock is solid, are context. A pass means that the circles lie on the solid line. At 1 Earth mass most of the mantle lies just above the solidus, with 9 % melt at the CMB. At 5 Earth masses it is fully molten.

**Known limit.** At 1 Earth mass the largest difference is 3.5 %, near 11 GPa. There one solid mineral changes to another, and the tables of pressure and entropy smooth the step. At the CMB the difference is 0.8 %, 38 K. In the molten mantle of 5 Earth masses the difference stays below 0.04 %.

??? info "Test details"
    - Reference: the isentrope of the PALEOS tables of solid and liquid MgSiO$_3$ in pressure and temperature, a second table format for the same rock.
    - Tolerance: relative 0.04 at each node and 0.015 at the CMB for 1 Earth mass, and 0.002 for 5 Earth masses. A start without the heat of melting is outside: its surface is 268 K hotter at 1 Earth mass and 280 K hotter at 5. The heat of the start equals the heat that the planet keeps to a relative $10^{-4}$.
    - Values of the code, kept to 0.2 %: 1897.2 K at the surface and 4835 K at the CMB for 1 Earth mass, 4506.6 K and 12210.5 K for 5 Earth masses. The mean melt fractions (0.187 and 1) are kept to 0.01.
    - Test id: `tests/interior_energetics/test_slow_accretion_start.py::test_the_solved_start_lies_on_one_isentrope`
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_slow_accretion_start.py --validation-plots` (about 20 min)

## The core-mantle boundary against White & Li (2025)

**Why this check exists.** A change of the code can move the start temperatures without an error message. The start takes its heat sources from White & Li (2025), so the distance to their temperatures shows such a change. It also shows what counting the heat of melting changes.

**What it tests.** For planets of 1.04, 2.23 and 4.30 Earth masses the test computes the surface temperature and follows the isentrope down to the CMB. The CMB pressures come from solved starts, stored with their masses and temperatures.

**How we know the right answer.** White & Li (2025) published the CMB temperatures of their Fig. 2 as numbers in a [data record](https://doi.org/10.5281/zenodo.13899084) (licence CC-BY 4.0). We take the planets that keep 4 % of the heat of accretion and 50 % of the heat of core formation, as in PROTEUS. The masses of these planets are not in the published numbers. They come from an integration of the structure model of the same data record.

**Why it matters.** The CMB temperature decides if the core can cool and drive a magnetic field early.

![Temperature at the core-mantle boundary against planet mass for the starts of PROTEUS and the 3 planets of White and Li](../../assets/validation/accretion_start_white2025.svg#only-light){ width="80%" }
![Temperature at the core-mantle boundary against planet mass for the starts of PROTEUS and the 3 planets of White and Li](../../assets/validation/accretion_start_white2025_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the planet mass in Earth masses and the y-axis the CMB temperature in units of 1000 K. The squares are White & Li (2025). The circles are PROTEUS at the same masses, and the line shows all solved starts. PROTEUS is 4, 16 and 17 % colder. The 2 models differ on purpose: PROTEUS counts the heat of melting, and the paper uses constant heat capacities. A pass means that each difference stays at most 2 percentage points from these 3 values.

**Known limit.** The 3 differences and the solved starts are results of PROTEUS. The case shows how far PROTEUS is from the paper and detects a change of that distance. It does not show which of the 2 models is right. The CMB pressures come from stored starts, and the case before solves 2 of them again.

??? info "Test details"
    - Reference: White & Li (2025), Fig. 2, with the numbers of its data record. The files are `white2025_fig2_temperatures.csv` and `solved_starts.csv` in `tests/validation/data/accretion_start/`.
    - Tolerance: 2 percentage points for each of the differences -4, -16 and -17 %, and 0.2 % for the CMB temperatures of the solved starts.
    - Test id: `tests/interior_energetics/test_slow_accretion_start.py::test_the_core_mantle_boundary_against_white_and_li_2025`
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_slow_accretion_start.py --validation-plots` (about 20 min)

## Other checks of the accretion start

These tests have no plot, because they check an identity over random settings, a value of the configuration, or a run that stops.

| What it checks | Test id | Reference | Scope |
|---|---|---|---|
| The temperature of star light over many orbits | `tests/orbit/test_wrapper.py::test_the_start_temperature_follows_star_light_over_all_orbits` | The same energy balance | Hypothesis (a property-based test library), 200 random settings of the orbit, the albedo and the redistribution factor; relative $10^{-9}$ |
| The start orbit | `tests/orbit/test_wrapper.py::test_set_initial_orbit_gives_the_orbit_of_the_config` | The orbit of the configuration, or the semi-major axis that gives `orbit.instellationflux` | 1 orbit for each choice of `orbit.instellation_method`; relative $10^{-12}$ |
| A setup that the heat balance does not describe stops the run | `tests/test_proteus.py::test_accretion_mode_refuses_a_planet_that_its_heat_balance_does_not_describe` | The heat balance knows iron and MgSiO$_3$ on the PALEOS tables; any other setup stops before the run clears its output folder | 19 settings, 14 of them refused |
| A planet that is too large for the tables stops the run | `tests/interior_energetics/test_slow_accretion_start.py::test_a_planet_past_the_end_of_the_tables_stops_the_run` | The last temperature of the tables, about 4870 K at 1 bar | 5.70 Earth masses start; 5.74 stop with an error message that gives the mass, the temperature and the end of the tables |
| The logic of the start | `tests/interior_energetics/test_accretion_start.py` | Exact answers of small tables made for the test | The heat balance, the repeated solve, each limit of the start and a second melting curve |

**Command.** `pytest tests/orbit/test_wrapper.py tests/test_proteus.py tests/interior_energetics/test_accretion_start.py tests/interior_energetics/test_slow_accretion_start.py -k "follows_star_light or set_initial_orbit_gives or refuses_a_planet or past_the_end or test_accretion_start.py"`

## Last verified
2026-12-26


[^cite-white2025]: N. I. White, J. Li, *[Initial thermal states of super-Earth exoplanets and implications for early dynamos](https://doi.org/10.1029/2024JE008550)*, Journal of Geophysical Research: Planets, 130, e2024JE008550, 2025. [SciX](https://scixplorer.org/abs/2025JGRE..13008550W/abstract).
[^cite-attia2026]: M. Attia, T. Lichtenberg, E. Jungová, M. Sastre, *[PALEOS: Multiphase equations of state and mass-radius relations for exoplanet interiors](https://doi.org/10.1051/0004-6361/202660790)*, Astronomy & Astrophysics, 713, A225, 2026. [SciX](https://scixplorer.org/abs/2026A%26A...713A.225A/abstract).
