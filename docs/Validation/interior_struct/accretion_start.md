# Validation: the start at the temperature after accretion

## What this page checks

This page checks how hot a planet starts with `planet.temperature_mode = "accretion"`. The heat of growth warms and melts the planet from the temperature of star light, and the mantle then lies on one isentrope, the temperature profile at constant entropy ([Start at the temperature after accretion](../../Explanations/accretion_start.md)). The page has 3 cases:

- The first case checks the temperature that star light alone gives the planet.
- The second case checks the temperature at depth of a solved planet of 1 Earth mass.
- The third case compares the temperature at the core-mantle boundary (CMB) with the values of White & Li (2025)[^cite-white2025].

If the start were wrong, every planet of this mode would begin with the wrong heat, and its magma ocean would live too long or too short.

## Source under test

`Proteus.start` in `src/proteus/proteus.py`, `set_initial_orbit` in `src/proteus/orbit/wrapper.py` and `update_stellar_quantities` in `src/proteus/star/wrapper.py` for the first case. `src/proteus/interior_energetics/accretion_start.py`, with `zalmoxis_solver` in `src/proteus/interior_struct/zalmoxis.py`, for the other 2.

## The structure solve starts from the temperature of star light

**Why this check exists.** The structure solve comes early in the start of a run. If the star, the orbit or the albedo is not set by then, the solve gets a temperature that does not belong to the planet, and the run goes on without an error message.

**What it tests.** 4 runs start with a black body star of 5772 K and 0.9 solar radii: at 0.05 au, at 0.5 au with an eccentricity of 0.8, at 1 au, and at 1 au with an albedo of 0.7. For each run the test reads `T_eqm` of the row that the first structure solve receives.

**How we know the right answer.** The absorbed and the emitted light of the planet are equal. For a star of radius $R$ and temperature $T_\star$ and an orbit with semi-major axis $a$ and eccentricity $e$, this gives

$$T_\mathrm{eqm} = T_\star \sqrt{\frac{R}{a}} \left(\frac{f_0\, (1 - A)}{\sqrt{1 - e^2}}\right)^{1/4}$$

with the redistribution factor $f_0$ = 0.25 of the test and the albedo $A$. The root of $1 - e^2$ is the mean of the light over the orbit.

**Why it matters.** The temperature is the base of the start temperature. A fixed 2000 K at the orbit of the Earth is about 1700 K too hot. That is more than the 1619 K by which the heat of growth warms a planet of 1 Earth mass with the default shares.

![Temperature from star light against semi-major axis for 3 pairs of eccentricity and albedo, with the 4 runs](../../assets/validation/star_light_start_temperature.svg#only-light){ width="80%" }
![Temperature from star light against semi-major axis for 3 pairs of eccentricity and albedo, with the 4 runs](../../assets/validation/star_light_start_temperature_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the semi-major axis in au and the y-axis the temperature in K, both on log scales. The 3 lines are the exact law for an eccentricity e and an albedo A. The circles are the 4 runs. The dotted line is a fixed 2000 K, a wrong value that the test rejects. A pass means that each circle lies on the line of its e and A.

??? info "Test details"
    - Reference: energy balance of a planet and a black body star (analytical), with the mean of the light over an eccentric orbit.
    - Tolerance: relative $10^{-6}$. Each exact value differs from 2000 K by a factor above 1.5.
    - Test id: `tests/test_proteus.py::test_the_structure_solve_starts_from_the_temperature_of_star_light`
    - Command: `pytest -m reference_pinned tests/test_proteus.py -k star_light --validation-plots`

## A planet of 1 Earth mass lies on one isentrope

**Why this check exists.** The mantle melts over a range of pressures. A profile that crosses the melting curve without the heat of melting jumps in entropy there, and the deep mantle starts more than 1000 K too cold. The run gives no error message, because the energetics module then starts from another profile than the structure.

**What it tests.** The test solves the start of a dry planet of 1 Earth mass with a core of 32 % by mass and 278.3 K from star light. It then takes the temperature of every mantle node and compares it with the isentrope through the surface temperature. The heat between star light and the surface must also equal the heat that the planet keeps, to a relative $10^{-4}$.

**How we know the right answer.** The code reads the isentrope from tables of pressure and entropy, which PROTEUS makes for the energetics module. The test reads the original PALEOS tables of pressure and temperature instead. It searches the temperature at which the entropy of solid and liquid rock, weighted by the melt fraction, equals the entropy of the surface. A fault in the new tables, in the melt fraction or in the structure solve moves the 2 apart.

**Why it matters.** The temperature at depth sets the melt fraction of the mantle and the start temperature of the core. The largest difference is 3.5 %, near 11 GPa, where one solid mineral changes to another and the tables of pressure and entropy smooth the step. At the CMB the difference is 0.8 %, 38 K.

![Temperature against pressure in the mantle: the nodes of the start on the isentrope, between the solidus and the liquidus](../../assets/validation/accretion_start_isentrope.svg#only-light){ width="80%" }
![Temperature against pressure in the mantle: the nodes of the start on the isentrope, between the solidus and the liquidus](../../assets/validation/accretion_start_isentrope_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the pressure in GPa: the surface is at the left and the CMB at the right. The y-axis is the temperature in K. The circles are every eighth node of the start and the solid line is the isentrope of the original tables. The dashed line is the liquidus, above which all rock is molten, and the dotted line the solidus, below which all rock is solid. A pass means that the circles lie on the solid line. The surface is above the liquidus, and most of the mantle lies just above the solidus, with 9 % melt at the CMB.

??? info "Test details"
    - Reference: the isentrope of the PALEOS tables of solid and liquid MgSiO$_3$ in pressure and temperature, a second table format for the same rock.
    - Tolerance: relative 0.04 at each node and 0.015 at the CMB. The start temperature without the heat of melting, 2762 K, is outside. The surface temperature (1897.2 K) and the CMB temperature (4835 K) are pinned to 0.5 %, and the mean melt fraction (0.187) to 0.01.
    - Test id: `tests/interior_energetics/test_slow_accretion_start.py::test_the_start_of_one_earth_mass_lies_on_one_isentrope`
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_slow_accretion_start.py --validation-plots` (about 10 min)

## The core-mantle boundary against White & Li (2025)

**Why this check exists.** The heat of the start follows White & Li (2025). A comparison with their temperatures shows what our choice to count the heat of melting changes.

**What it tests.** For planets of 1.04, 2.23 and 4.30 Earth masses the test computes the surface temperature and follows the isentrope down to the CMB. The CMB pressures come from solved starts, stored with their masses and temperatures.

**How we know the right answer.** White & Li (2025) published the CMB temperatures of their Fig. 2 as numbers[^cite-white2025data]. We take the planets that keep 4 % of the heat of accretion and 50 % of the heat of core formation, as in PROTEUS. The masses of these planets are not in the published numbers. They come from an integration of the structure model of the same data record.

**Why it matters.** The CMB temperature decides if the core can cool and drive a magnetic field early.

![Temperature at the core-mantle boundary against planet mass for the starts of PROTEUS and the 3 planets of White and Li](../../assets/validation/accretion_start_white2025.svg#only-light){ width="80%" }
![Temperature at the core-mantle boundary against planet mass for the starts of PROTEUS and the 3 planets of White and Li](../../assets/validation/accretion_start_white2025_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the planet mass in Earth masses and the y-axis the CMB temperature in units of 1000 K. The squares are White & Li (2025). The circles are PROTEUS at the same masses, and the line shows all solved starts. PROTEUS is 4, 16 and 17 % colder. The 2 models differ on purpose: PROTEUS counts the heat of melting, and the paper uses constant heat capacities. A pass means that each difference stays at most 2 points from these 3 values.

??? info "Test details"
    - Reference: White & Li (2025), Fig. 2, with the numbers of its data record. The files are `white2025_fig2_temperatures.csv` and `solved_starts.csv` in `tests/validation/data/accretion_start/`.
    - Tolerance: 2 points for each of the differences -4, -16 and -17 %, and 0.2 % for the CMB temperatures of the solved starts.
    - Test id: `tests/interior_energetics/test_slow_accretion_start.py::test_the_core_mantle_boundary_against_white_and_li_2025`
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_slow_accretion_start.py --validation-plots` (about 10 min)

## Other checks of the accretion start

These tests have no plot.

| Test id | Reference | Scope |
|---|---|---|
| `tests/orbit/test_wrapper.py::test_the_start_temperature_follows_star_light_over_all_orbits` | The same energy balance | Hypothesis (a property-based test library), 200 random settings of the orbit, the albedo and the redistribution factor; relative $10^{-9}$ |
| `tests/orbit/test_wrapper.py::test_set_initial_orbit_gives_the_orbit_of_the_config` | The orbit of the configuration, or the semi-major axis that gives `orbit.instellationflux` | 1 orbit for each choice of `orbit.instellation_method`; relative $10^{-12}$ |
| `tests/test_proteus.py::test_accretion_mode_needs_zalmoxis_and_a_paleos_mantle` | Without the Zalmoxis structure or a PALEOS mantle, the run stops before the structure solve | 8 settings, 4 of them refused |
| `tests/interior_energetics/test_slow_accretion_start.py::test_a_planet_past_the_end_of_the_tables_stops_the_run` | The last temperature of the tables, about 4870 K at 1 bar | 5.70 Earth masses start; 5.74 stop with an error message that gives the mass, the temperature and the end of the tables |
| `tests/interior_energetics/test_accretion_start.py` | Exact answers of small tables made for the test | The heat balance, the repeated solve, each limit of the start and a second melting curve |

## Last verified
2026-12-26


[^cite-white2025]: N. I. White, J. Li, *[Initial thermal states of super-Earth exoplanets and implications for early dynamos](https://doi.org/10.1029/2024JE008550)*, Journal of Geophysical Research: Planets, 130, e2024JE008550, 2025. [SciX](https://scixplorer.org/abs/2025JGRE..13008550W/abstract).
[^cite-white2025data]: N. I. White, J. Li, *[Data and code for "Initial thermal states of super-Earth exoplanets and implications for early dynamos"](https://doi.org/10.5281/zenodo.13899084)*, Zenodo, 2024. Licence CC-BY 4.0.
