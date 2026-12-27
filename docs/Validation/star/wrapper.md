# wrapper.py Validation

## What this page checks

This page checks 2 steps of the star wrapper, `src/proteus/star/wrapper.py`: the equilibrium temperature of the planet and the orbital distance that sets the stellar flux at the planet. Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. If this part of the code is wrong, every run gets the wrong stellar flux at the planet or the wrong equilibrium temperature. Each case below says why the check exists, what it tests, how we know the right answer and why it matters. A box "Test details" ends each case.

## Reference-pinned tests

| Test ID | Reference | What is pinned |
|---|---|---|
| `test_wrapper::test_equilibrium_temperature_of_the_rocky_planets` | NASA planetary fact sheets; law T_eqm = (S (1 - A) / (4 sigma))^0.25 | Black-body temperature of Mercury, Venus, Earth and Mars within 0.1 K at the default geometry, s0_factor = 0.375 and zenith_angle = 48.19 degrees |
| `test_wrapper::test_flux_weighted_distance_pins_the_orbit_averaged_inverse_square_law` | Analytical limit: the orbital average of the inverse-square law, `<1/r^2> = 1 / (a^2 sqrt(1 - e^2))` | The distance carrying that flux, `a (1 - e^2)^(1/4)`, equal to `0.774597 a` at `e = 0.8` |

## Equilibrium temperature of 4 planets

**Why this check exists.** The equilibrium temperature follows from the share of the starlight that the planet absorbs. Without the cosine of the zenith angle the default geometry gives 0.375 of the stellar flux in place of 0.25, and each planet comes out 10.7 % too hot. A wrong root also gives a wrong temperature without an error message.

**What it tests.** `update_equilibrium_temperature` computes $T_\mathrm{eqm} = (S\,(1 - A)\,f \cos\theta / \sigma)^{1/4}$, with $S$ the stellar flux at the planet, $A$ the Bond albedo, $f$ the option `s0_factor`, $\theta$ the option `zenith_angle` and $\sigma$ the Stefan-Boltzmann constant. The test runs it for Mercury, Venus, Earth and Mars with the default geometry, $f$ = 0.375 and $\theta$ = 48.19°. [How much starlight the planet absorbs](../../Explanations/model.md#how-much-starlight-the-planet-absorbs) explains the 2 options.

**How we know the right answer.** The NASA planetary fact sheets list the stellar flux, the Bond albedo and the black-body temperature of each planet. That temperature holds for a sphere that absorbs $S (1 - A) \pi R^2$ and emits from $4 \pi R^2$, with $R$ the radius of the planet.

| Planet | Stellar flux in W m$^{-2}$ | Bond albedo | Black-body temperature in K | Fact sheet |
|---|---|---|---|---|
| Mercury | 9082.7 | 0.068 | 439.6 | [11 January 2024](https://nssdc.gsfc.nasa.gov/planetary/factsheet/mercuryfact.html) |
| Venus | 2601.3 | 0.77 | 226.6 | [11 January 2024](https://nssdc.gsfc.nasa.gov/planetary/factsheet/venusfact.html) |
| Earth | 1361.0 | 0.306 | 254.0 | [21 December 2021](http://web.archive.org/web/20220524013055/https://nssdc.gsfc.nasa.gov/planetary/factsheet/earthfact.html) |
| Mars | 586.2 | 0.250 | 209.8 | [19 May 2025](https://nssdc.gsfc.nasa.gov/planetary/factsheet/marsfact.html) |

The Earth sheet of 15 November 2024 lists an albedo of 0.294 with the same 254.0 K. These 2 values do not agree, as 0.294 gives 255.1 K, so the test takes the version of 2021. The test also runs the example of the model description, an albedo of 0.3, which gives 254.6 K.

[Absorbed starlight at the top of the column](../atmos_clim/agni.md#absorbed-starlight-at-the-top-of-the-column) compares the same flux with the one that AGNI absorbs. A unit test, `test_equilibrium_temperature_uses_the_flux_that_enters_the_dummy_atmosphere`, does this for the dummy atmosphere at 3 geometries.

**Why it matters.** `T_eqm` decides whether the atmosphere leaves the planet as a boil-off, and it sets the space temperature of the grey-body surface of the interior modules. The [boil-off wind](https://proteus-framework.org/ZEPHYRUS/) starts when the atmosphere is hot enough for its weight, so a planet that is 10.7 % too hot can lose gas that it holds in fact.

![Equilibrium temperature against the stellar flux times 1 minus the albedo, with 4 planets](../../assets/validation/star_wrapper_equilibrium_temperature.svg#only-light){ width="80%" }
![Equilibrium temperature against the stellar flux times 1 minus the albedo, with 4 planets](../../assets/validation/star_wrapper_equilibrium_temperature_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the stellar flux times 1 minus the albedo in W m$^{-2}$, on a log scale, and the y-axis the equilibrium temperature in K. The solid line is the code with the default geometry. The hollow marks are the fact-sheet values of the 4 planets, which the test asserts. The dashed line is the form without the cosine, which the test rejects. A pass means that the marks lie on the solid line; the tolerance of 0.1 K is too small to see.

??? info "Test details"
    - Reference: NASA planetary fact sheets (table above), and the law T_eqm = (S (1 - A) / (4 sigma))^0.25 (analytical limit).
    - Tolerance: 0.1 K against the fact sheets and 254.6 K at an albedo of 0.3. The relative tolerance is 5e-6 for the global mean and 1e-12 for the cosine of 48.19 degrees. Each temperature lies more than 20 K below the value without the cosine and more than 50 K from the cube and fifth roots.
    - Test id: `tests/star/test_wrapper.py::test_equilibrium_temperature_of_the_rocky_planets`
    - Command: `pytest -m reference_pinned tests/star/test_wrapper.py --validation-plots`

## Orbit-averaged distance for the stellar flux

**Why this check exists.** On an eccentric orbit the distance to the star changes, and the stellar flux goes as $1/r^2$. An average of the wrong quantity, such as the mean distance, gives a wrong flux without an error message.

**What it tests.** `flux_weighted_distance` returns the distance that gives the orbit-averaged flux. Averaging $1/r^2$ over one orbit gives $1 / (a^2 \sqrt{1 - e^2})$, with $a$ the semi-major axis and $e$ the eccentricity. So the distance with that flux is $a (1 - e^2)^{1/4}$, which is $0.774597\, a$ at $e = 0.8$. The test also checks that the result is positive and shorter than $a$.

**How we know the right answer.** The orbit average of the inverse-square law is an analytical result. The time-averaged separation $a (1 + e^2 / 2)$, which `hf_row['separation']` holds, gives $1.32\, a$ at $e = 0.8$ instead. The 2 distances give fluxes that differ by a factor of 2.904, which the test checks.

**Why it matters.** `update_instellation` uses this distance for the bolometric flux, and, with the stellar tracks of Spada et al. (2013)[^cite-spada2013] in MORS, for the XUV (X-ray and extreme-ultraviolet) flux too. The source docstring notes that the time-averaged separation remains the right quantity for the orbit plots and the Roche-limit checks, so both distances are in use. The Roche limit is the distance inside which the tides of one body pull apart a second body held together only by its own gravity.

![Flux-weighted distance over the semi-major axis against eccentricity](../../assets/validation/star_wrapper_flux_weighted_distance.svg#only-light){ width="80%" }
![Flux-weighted distance over the semi-major axis against eccentricity](../../assets/validation/star_wrapper_flux_weighted_distance_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the eccentricity $e$ and the y-axis the distance over the semi-major axis. The line is `flux_weighted_distance`, and the squares are $(1 - e^2)^{1/4}$ (context). The dashed line is the time-averaged separation $1 + e^2/2$, which the test rejects. The filled circle is the asserted code value at $e$ = 0.8, 0.774597. A pass means that the circle sits on the line, below 1 and far from the dashed line.

??? info "Test details"
    - Reference: orbital average of the inverse-square law, <1/r^2> = 1 / (a^2 sqrt(1 - e^2)) (analytical limit).
    - Tolerance: relative 1e-12 on a (1 - e^2)^(1/4); relative 1e-3 on the flux ratio 2.904; more than 0.3 a from 1.32 a.
    - Test id: `tests/star/test_wrapper.py::test_flux_weighted_distance_pins_the_orbit_averaged_inverse_square_law`
    - Command: `pytest -m reference_pinned tests/star/test_wrapper.py --validation-plots`

## Last verified

- Equilibrium temperature, 2026-12-27.
- Orbit-averaged distance, 2026-09-29.

[^cite-spada2013]: F. Spada, P. Demarque, Y.-C. Kim, A. Sills, *[The radius discrepancy in low-mass stars: Single versus binaries](https://doi.org/10.1088/0004-637x/776/2/87)*, The Astrophysical Journal, 776, 87, 2013. [SciX](https://scixplorer.org/abs/2013ApJ...776...87S/abstract).
