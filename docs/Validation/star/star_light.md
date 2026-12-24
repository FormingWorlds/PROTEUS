# Light of a star in a run

## What this page checks

This page checks the light that a planet of a PROTEUS run gets from a star with an evolution track. MORS makes the spectrum of the star at 1 au for each age. PROTEUS brings it to the distance of the planet, writes it to a file, and decides when the run needs a new one. Validation means that a test runs the code on real PHOENIX spectra and real evolution tracks, and compares the result with a known right answer. If this part is wrong, a planet of a young star gets light of the wrong colour or the wrong amount, and its atmosphere absorbs a wrong share of it. Each case below says why the check exists, what it tests, how we know the right answer and why it matters. A box "Test details" ends each case.

The spectrum itself has its own checks in MORS, against observed young stars, the Pleiades and published spectra of the young Sun: [Light of a star at any age](https://proteus-framework.org/MORS/Validation/photosphere.html). [The light of the star](../../Explanations/star_light.md) explains how a run uses it.

## Source under test

`src/proteus/star/wrapper.py`, called as in a run: `init_star`, then the stellar step of the main loop, which writes the file `data/<time>.sflux` from the spectra of `mors.StarLight`

## Tests

| Test | Reference | What it checks |
|---|---|---|
| `test_the_light_in_the_file_is_the_luminosity_of_the_track` | luminosity of the track, $L / (4 \pi a^2)$ | total light in the file of 2 stars at 3 ages, at an orbit of 0.3 au (rel=1e-6) |
| `test_the_light_above_2500_nm_is_that_of_the_star_at_every_orbit` | energy balance of the PHOENIX spectrum; black body; observed solar spectrum | share of the light above 2.5 μm (0.005 of all light) |
| `test_the_light_above_2500_nm_barely_depends_on_the_age_of_the_known_spectrum` | the same star with a known spectrum of 10 Myr | share of the light above 2.5 μm (0.001 of all light) |
| `test_the_update_rule_keeps_the_absorbed_light` | a new spectrum at each step | error of the light that 24 atmospheres absorb (0.015 of the incoming light) |
| `test_a_resumed_run_writes_the_same_spectra` | the same run in one go | light at each row, and the bytes of each file |

## Light above 2.5 μm

**Why this check exists.** The PHOENIX files end at 2.5 μm. MORS continues them to 1 mm. Without that part, the spectral file of the atmosphere module has to add its own light there, and it does not know the temperature of the star.

**What it tests.** The test measures the share of the light above 2.5 μm, in % of all light:

- for 1 solar mass it must be 7.6 % at 10 Myr and 3.6 % today, each within 0.5 percentage points;
- at each age it must agree within 1 percentage point with a black body of the temperature of the track;
- at 3.16 au it must be the same as at 1 au, with 1/10 of the total light;
- for 0.1 and 0.8 solar masses at 10 Myr it must agree within 0.5 percentage points with the energy balance of the PHOENIX spectrum, 14.8 % and 9.9 %.

**How we know the right answer.** The observed solar spectrum has 3.2 % of its light above 2.5 μm. For a cool star the energy balance gives the answer: a surface of the temperature $T$ emits $\sigma T^4$ in total, and the PHOENIX file has the part from 300 nm to 2.5 μm. The rest is the light outside that range. Nearly all of it is above 2.5 μm: a black body has at most 0.2 % of its light below 300 nm for these 2 stars. This check does not use the continuation of MORS.

**Why it matters.** H$_2$O and CO$_2$ absorb nearly all light above 2.5 μm, high in the atmosphere.

![Share of the light above 2.5 micrometres against age](../../assets/validation/star_light_above_2500_nm.svg#only-light){ width="80%" }
![Share of the light above 2.5 micrometres against age](../../assets/validation/star_light_above_2500_nm_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the age of the star in Myr and the y-axis the share of its light above 2.5 μm in %, for 1 solar mass. The line is a black body of the temperature of the track. The open circles are the spectrum files at 1 au and the crosses those at 3.16 au. A pass means that each cross lies in its circle and that no circle is more than 1 percentage point from the line. The plot does not show the stars of 0.1 and 0.8 solar masses.

??? info "Test details"
    - Reference: $1 - \int S\,d\lambda / (\sigma T^4)$ of the PHOENIX spectrum below 2.5 μm; black body at the temperature of the track; 3.2 % in the observed solar spectrum `sun`.
    - Tolerance: absolute 0.005 of all light on 0.076, 0.036 and the energy balance; absolute 0.0005 on the 2 stored values of the energy balance; absolute 0.01 against the black body; relative 1e-6 between the orbits.
    - Test id: `tests/star/test_slow_star_light.py::test_the_light_above_2500_nm_is_that_of_the_star_at_every_orbit`
    - Command: `pytest -m reference_pinned tests/star/test_slow_star_light.py --validation-plots`

## The update rule keeps the absorbed light

**Why this check exists.** A run does not make a new spectrum at each step. If it waits too long while the star changes, the atmosphere absorbs light of an old colour.

**What it tests.** Stars of 0.1, 0.4, 0.8 and 1.2 solar masses evolve from 3 and from 10 Myr to 1 Gyr. At each of about 100 ages the test takes the spectrum of the last update and a new one. It computes the light that 24 planets absorb with each. The planets are clear atmospheres of 4 gas mixtures at 10, 100 and 1,000 bar with surfaces at 300 and 1,700 K. The largest difference can be 1.5 % of the incoming light, and each star must get 10 to 60 updates (the plot does not show their number). An update each 0.1 Gyr alone must exceed this limit for each star.

**How we know the right answer.** The new spectrum at each age is the reference. The reflected share of each planet in each spectral band comes from AGNI with Rayleigh scattering, stored in `reflected_share.npz`.

**Why it matters.** The rule decides how many spectra a run makes, so it sets the balance between run time and accuracy.

![Largest error of the absorbed light against stellar mass](../../assets/validation/star_light_update_rule.svg#only-light){ width="80%" }
![Largest error of the absorbed light against stellar mass](../../assets/validation/star_light_update_rule_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the mass of the star in solar masses and the y-axis the largest error over all planets and ages, in % of the incoming light, on a log scale. The circles are the rule of the code: a new spectrum after a change of more than 50 K in effective temperature or of more than 0.1 in $\log_{10} g$, or after 0.1 Gyr. The crosses are an update each 0.1 Gyr alone. The dotted line is the limit of the test. A pass means that no circle lies above it and all crosses do. The circles lie at 0.6 to 1.0 % and the crosses at 1.9 to 24 %.

??? info "Test details"
    - Reference: the same calculation with a new spectrum at each age; reflected shares in `tests/validation/data/star_light/reflected_share.npz`.
    - Tolerance: 0.015 of the light at the top of the atmosphere; 10 to 60 updates per star.
    - Test id: `tests/star/test_slow_star_light.py::test_the_update_rule_keeps_the_absorbed_light`
    - Command: `pytest -m reference_pinned tests/star/test_slow_star_light.py --validation-plots`

## Last verified
2026-12-24
