# Validation: the start temperature from star light

## What this page checks

This page checks the temperature that star light alone gives a planet, at the moment when PROTEUS solves the interior structure for the first time. The accretion start mode (`planet.temperature_mode = "accretion"`) adds the heat of growth to this temperature ([Start at the temperature after accretion](../../Explanations/accretion_start.md)). The test starts PROTEUS, stops it at the first structure solve, and compares the temperature with a law that has an exact solution.

If this part were wrong, every planet of the accretion mode would start too hot or too cold, by the same amount as the error.

## Source under test

`Proteus.start` in `src/proteus/proteus.py`, `set_initial_orbit` in `src/proteus/orbit/wrapper.py` and `update_stellar_quantities` in `src/proteus/star/wrapper.py`.

## The structure solve starts from the temperature of star light

**Why this check exists.** The structure solve comes early in the start of a run. If the star, the orbit or the albedo is not set by then, the solve gets a temperature that does not belong to the planet, and the run goes on without an error message.

**What it tests.** 4 runs start with a black body star of 5772 K and 0.9 solar radii: at 0.05 au, at 0.5 au with an eccentricity of 0.8, at 1 au, and at 1 au with an albedo of 0.7. For each run the test reads `T_eqm` of the row that the first structure solve receives.

**How we know the right answer.** The absorbed and the emitted light of the planet are equal. For a star of radius $R$ and temperature $T_\star$ and an orbit with semi-major axis $a$ and eccentricity $e$, this gives

$$T_\mathrm{eqm} = T_\star \sqrt{\frac{R}{a}} \left(\frac{f_0\, (1 - A)}{\sqrt{1 - e^2}}\right)^{1/4}$$

with the redistribution factor $f_0$ = 0.25 of the test and the albedo $A$. The root of $1 - e^2$ is the mean of the light over the orbit.

**Why it matters.** The temperature is the base of the start temperature. A fixed 2000 K at the orbit of the Earth is about 1700 K too hot. That is more than the 1450 K by which the heat of accretion warms a planet of 1 Earth mass with the default shares and constant heat capacities.

![Temperature from star light against semi-major axis for 3 pairs of eccentricity and albedo, with the 4 runs](../../assets/validation/star_light_start_temperature.svg#only-light){ width="80%" }
![Temperature from star light against semi-major axis for 3 pairs of eccentricity and albedo, with the 4 runs](../../assets/validation/star_light_start_temperature_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the semi-major axis in au and the y-axis the temperature in K, both on log scales. The 3 lines are the exact law for an eccentricity e and an albedo A. The circles are the 4 runs. The dotted line is a fixed 2000 K, a wrong value that the test rejects. A pass means that each circle lies on the line of its e and A.

??? info "Test details"
    - Reference: energy balance of a planet and a black body star (analytical), with the mean of the light over an eccentric orbit.
    - Tolerance: relative $10^{-6}$. Each exact value differs from 2000 K by a factor above 1.5.
    - Test id: `tests/test_proteus.py::test_the_structure_solve_starts_from_the_temperature_of_star_light`
    - Command: `pytest -m reference_pinned tests/test_proteus.py -k star_light --validation-plots`

## Other checks of the accretion start

These tests have no plot.

| Test id | Reference | Scope |
|---|---|---|
| `tests/orbit/test_wrapper.py::test_the_start_temperature_follows_star_light_over_all_orbits` | The same energy balance | Hypothesis (a property-based test library), 200 random settings of the orbit, the albedo and the redistribution factor; relative $10^{-9}$ |
| `tests/orbit/test_wrapper.py::test_set_initial_orbit_gives_the_orbit_of_the_config` | The orbit of the configuration, or the semi-major axis that gives `orbit.instellationflux` | 1 orbit for each choice of `orbit.instellation_method`; relative $10^{-12}$ |
| `tests/test_proteus.py::test_accretion_mode_needs_one_table_for_the_mantle` | A mantle without one table for solid and melt stops the run before the structure solve | 7 pairs of mantle and temperature mode, 3 of them refused |
| `tests/test_proteus.py::test_accretion_mode_on_the_spider_structure_stops_before_the_solve` | The accretion mode needs the Zalmoxis structure | 3 pairs of temperature mode and structure module, 1 of them refused |

## Last verified
2026-12-26
