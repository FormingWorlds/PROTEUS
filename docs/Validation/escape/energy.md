# energy.py Validation

## What this page checks

This page checks `src/proteus/escape/energy.py` and the escape rates that it records. Boil-off is the fastest loss of gas in PROTEUS, and the power of the star and the interior limits it. Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. If this limit is wrong, a young planet keeps or loses its whole atmosphere at the wrong time. The [explanation of the limit](../../Explanations/model.md#does-a-fast-loss-have-enough-energy) defines each term.

## Source under test
`src/proteus/escape/energy.py` (the energy budget of a loss in the helpfile) and `src/proteus/escape/dispatcher.py` (the inputs of the limit, and the rate).

## Reference-pinned tests

| Test ID | Reference | What is pinned |
|---|---|---|
| `test_energy::test_boiloff_follows_the_parker_wind_up_to_the_energy_limit` | Isothermal Parker wind of Owen & Wu (2016)[^cite-owenwu2016]; first law of a steady stream with the potential of planet and star of Erkaev et al. (2007)[^cite-erkaev2007] | The boil-off rate of 7 atmosphere columns without the limit to `rtol=1e-8`, and with it to `rtol=1e-6`. The columns `esc_energy_ratio` and `esc_limit_interior` to `rtol=1e-6`. |
| `test_energy::test_a_coupled_run_loses_its_gas_at_the_power_at_hand` | The same first law; the time estimate from the first loss step | The energy, the rate and the mass of each loss step of a coupled run to `rtol=1e-6`. The loss of 1.2 × 10$^{22}$ kg in 30 to 130 years. |

## Boil-off stops at the power at hand

**Why this check exists.** PROTEUS passes the mass, the radii, the fluxes, the heat capacity and the whole atmosphere column to ZEPHYRUS. A wrong unit of the opacity or the wrong temperature of the wind changes the boil-off rate. A limit that is not applied lets the gas leave 48 times too fast in 1 of these cases.

**What it tests.** The test runs the dispatcher through PROTEUS on 7 atmosphere columns, each with the limit off and on. 6 columns are isothermal, of pure hydrogen or helium, on a planet of 5 Earth masses. Their level at 20 mbar, where the wind starts, is at 0.3, 0.5 and 0.8 Bondi radii. The Bondi radius is the radius where the wind reaches its sound speed. The last column is a loss step of a planet of 0.77 Earth masses, with rounded values. Its 20 mbar level is above the Bondi radius.

**How we know the right answer.** Without the limit the rate is $4 \pi G M\,\mathcal{M} / (\kappa c_s)$ (Owen & Wu 2016), with the planet mass $M$, the gravitational constant $G$, the opacity $\kappa$ (m$^2$ kg$^{-1}$) and the sound speed $c_s$. $\mathcal{M}$ is the Mach number of the wind at the 20 mbar level. Below the Bondi radius the test finds it as the root of the Parker equation, while ZEPHYRUS takes a closed form. Above the Bondi radius both hold it at 1, because no more gas can leave than at the sound speed. With the limit the rate is the smaller of this value and the first law: the power of star and interior over the energy that 1 kg of gas needs. The test writes the first law again, with the disc of the starlight from the roots of a cubic equation.

**Why it matters.** Boil-off can remove a whole atmosphere in the first years of a run. The limit then sets how long the planet keeps it.

![Boil-off rate against the radius of the 20 mbar level](../../assets/validation/escape_boiloff_energy_limit.svg#only-light){ width="80%" }
![Boil-off rate against the radius of the 20 mbar level](../../assets/validation/escape_boiloff_energy_limit_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the radius of the 20 mbar level over the Bondi radius. The y-axis is the boil-off rate over $4 \pi G M / (\kappa c_s)$, the rate at Mach 1, so the line is the Mach number of the wind. Circles are PROTEUS without the limit, and crosses PROTEUS with it. The short bars are the expected rate with the limit. A pass means that each circle lies on the line and each cross on its bar. Without the limit hydrogen and helium share the same points, because the scaled wind does not depend on the gas. The limit does depend on it: at 0.5 Bondi radii it lowers the rate of hydrogen by 2% and leaves that of helium.

**Known limit.** Both sides take the photosphere at 20 mbar, the Mach number of 1 above the Bondi radius and the gas mixture of the column as given. In the 6 isothermal columns the limit is near or above the wind, so only the last column tests its size over a wide range.

??? info "Test details"
    - Reference: Owen & Wu (2016) for the wind; first law of a steady stream, with the potential of planet and star of Erkaev et al. (2007), for the limit.
    - Tolerance: relative 1e-8 without the limit and 1e-6 with it. A wind at the equilibrium temperature must miss by more than 5%, and an opacity in cm$^2$ g$^{-1}$ by more than 5 times. Without the limit the last column must be more than 40 times too fast.
    - Test id: `tests/escape/test_energy.py::test_boiloff_follows_the_parker_wind_up_to_the_energy_limit`
    - Command: `pytest -m reference_pinned tests/escape/test_energy.py --validation-plots`
    - Last compared: 24 December 2026.

## A coupled run loses its gas over decades

**Why this check exists.** The first case tests single steps. In a run each step changes the gas, the surface temperature and the radius that the next step reads. If the run reads a value of the wrong step, or if the limit is not applied in the loop, the planet loses its gas at the wrong time.

**What it tests.** A planet of 0.77 Earth masses evolves with its interior, its atmosphere and its outgassing beside a star of 0.51 solar masses. It loses its gas by boil-off. The test takes each loss step of this run until 1.2 × 10$^{22}$ kg are gone, 10 steps in total. This mass equals 94% of the first atmosphere. The magma ocean replaces a small part of it, and the surface pressure falls from 2512 to 212 bar. The test checks 4 things: the energy of each step, the rate that PROTEUS finds for the stored state, the lost mass from the rate and the length of the step, and the time that the loss takes. A second run without the limit shows the wrong result.

**How we know the right answer.** The first law gives the largest rate of each step, as in the first case. The first loss step alone gives an estimate of the time: the gas mass over the limited rate of this step is 65 years. The planet cools and shrinks while it loses gas, so the estimate holds within a factor of 2, from 30 to 130 years.

**Why it matters.** This time decides how much gas is left when the magma ocean freezes.

![Lost gas and power of a coupled run against time](../../assets/validation/escape_coupled_energy_limit.svg#only-light){ width="80%" }
![Lost gas and power of a coupled run against time](../../assets/validation/escape_coupled_energy_limit_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the time since the loss began, in years. The upper panel shows the gas that is lost, in 10$^{22}$ kg. The lower panel shows the power ratio: the power that the loss needs over the power of star and interior. Circles are the run with the limit, and squares the run without it. A pass means that the circles reach the dotted line of the upper panel between 30 and 130 years, and never lie above 1 in the lower panel. With the limit the planet needs 68 years to lose this mass. Without it the planet needs 11 years, and 10 of them are the first time step of the loss. The power ratio belongs to the rate. PROTEUS also caps the mass that 1 step can remove, so the first step without the limit takes only 4% of the mass that its rate asks for.

**Known limit.** The test reads stored steps and does not run the interior or the radiative transfer again. In the run the interior does not lose the heat that lifts the gas, so the gas leaves too fast. The run has 1 planet on a circular orbit.

??? info "Test details"
    - Reference: first law of a steady stream, with the potential of planet and star of Erkaev et al. (2007), for each step; an estimate from the first step for the time.
    - Tolerance: relative 1e-6 for the energy, the rate and the mass of each step; 30 to 130 years for the time. The run without the limit must lose the gas in less than 30 years and need more than 40 times the power in each stored loss step.
    - Data: `tests/data/escape/boil_off_coupled_loss.json`, 2 runs of PROTEUS with Aragog, AGNI, CALLIOPE and ZEPHYRUS.
    - Test id: `tests/escape/test_energy.py::test_a_coupled_run_loses_its_gas_at_the_power_at_hand`
    - Command: `pytest -m reference_pinned tests/escape/test_energy.py --validation-plots`
    - Last compared: 27 December 2026.

[^cite-owenwu2016]: J. E. Owen, Y. Wu, *[Atmospheres of Low-mass Planets: The “Boil-off”](https://doi.org/10.3847/0004-637X/817/2/107)*, The Astrophysical Journal, 817, 107, 2016. [SciX](https://scixplorer.org/abs/2016ApJ...817..107O/abstract).
[^cite-erkaev2007]: N. V. Erkaev, Yu. N. Kulikov, H. Lammer, F. Selsis, D. Langmayr, G. F. Jaritz, H. K. Biernat, *[Roche lobe effects on the atmospheric loss from “Hot Jupiters”](https://doi.org/10.1051/0004-6361:20066929)*, Astronomy & Astrophysics, 472, 329-334, 2007. [SciX](https://scixplorer.org/abs/2007A%26A...472..329E/abstract).
