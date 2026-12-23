# dispatcher.py Validation

## What this page checks

This page checks `src/proteus/escape/dispatcher.py`, the coupling of PROTEUS to the escape regime dispatcher of ZEPHYRUS. The dispatcher chooses how the atmosphere escapes at each step and returns a mass loss rate for each element. ZEPHYRUS validates the physics of each regime in its own documentation. This page checks what PROTEUS adds: the planet state and the atmosphere column it hands over, the units of the settings, the rates it writes back, and the check of their energy need. Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. If this coupling is wrong, every escape rate of a run is wrong while the ZEPHYRUS tests still pass.

## Source under test
`src/proteus/escape/dispatcher.py` (the settings conversion, the atmosphere column handed to the dispatcher, and the helpfile record of its result) and `src/proteus/escape/energy.py` (the power that a loss needs over the power at hand).

## Reference-pinned tests

| Test ID | Reference | What is pinned |
|---|---|---|
| `test_dispatcher::test_energy_limited_state_matches_the_energy_limited_formula` | Energy-limited escape, $\dot M = \epsilon \pi R_\mathrm{xuv}^2 F_\mathrm{xuv} R_p / (G M_p)$ (Erkaev et al. 2007[^cite-erkaev2007], without the tidal factor), as the released `zephyrus.escape.EL_escape` evaluates it | The rate of a state the dispatcher labels energy-limited, at three XUV fluxes, to `rel=1e-12`, with the per-element rates summing to the bulk rate. |
| `test_energy::test_constant_heat_capacity_gives_the_closed_form` | First law of a steady stream with a constant heat capacity and the stellar tide of Erkaev et al. (2007) | The ratio of the power that a boil-off needs to the power at hand, at 7 surface temperatures, to `rtol=1e-4`. |

## An energy-limited state escapes at the energy-limited rate

**Why this check exists.** PROTEUS builds the planet state that the dispatcher reads: the mass, the radius, the orbit, the XUV flux, and the atmosphere column. A wrong unit or a radius taken from the wrong level changes every rate, and the ZEPHYRUS tests cannot see it.

**What it tests.** A planet of 5 Earth masses and 1.5 Earth radii with an isothermal envelope of hydrogen and helium at 800 K, at 0.1 au from a Sun-like star, at XUV fluxes of 1, 10, and 100 W m⁻². The photon and recombination limits are off, so the hydrodynamic rate is the energy-limited one. The test runs the dispatcher through PROTEUS and checks that it labels the state energy-limited and that the rate equals the energy-limited formula at the radius of the 0.02 bar level of the same column. It also checks that the rates of hydrogen and helium sum to the bulk rate and that the rate is proportional to the XUV flux.

**How we know the right answer.** The energy-limited rate is a closed form. The test evaluates it with the released ZEPHYRUS function `EL_escape` (`scaling = 2`), which ZEPHYRUS validates against Erkaev et al. (2007), at the photospheric radius read from the column.

**Why it matters.** The energy-limited rate is a closed form that can be evaluated by hand, so a coupling error shows here directly. The case does not reproduce the rates of the `el` scheme, which PROTEUS used before the dispatcher. That scheme takes the $R_\mathrm{xuv}^3$ form, which the dashed line shows at the same radius, and reads $R_\mathrm{xuv}$ at `escape.zephyrus.Pxuv` (5e-5 bar by default) rather than at the 0.02 bar level.

**Known limit.** The case checks the coupling on one branch. The other branches (boil-off, recombination- and photon-limited winds, Jeans escape, and Roche-lobe overflow) take the same inputs, but their rates are pinned only in ZEPHYRUS. The next case checks the energy need of boil-off.

![Escape rate against XUV flux for an energy-limited state](../../assets/validation/escape_dispatcher_energy_limited.svg#only-light){ width="80%" }
![Escape rate against XUV flux for an energy-limited state](../../assets/validation/escape_dispatcher_energy_limited_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the XUV flux, and the y-axis the bulk escape rate, both on logarithmic axes. The solid line is the energy-limited formula at the photospheric radius. The circles are the rates of the dispatcher run through PROTEUS. The dashed line is the same formula with $R_\mathrm{xuv}^3$ in place of $R_\mathrm{xuv}^2 R_p$, the form PROTEUS used before the dispatcher, which sits above by $R_\mathrm{xuv}/R_p$. A pass means that the circles lie on the solid line.

??? info "Test details"
    - Reference: Erkaev et al. (2007) energy-limited escape, through `zephyrus.escape.EL_escape` with `scaling = 2`.
    - Tolerance: relative 1e-12 on the rate. The $R_\mathrm{xuv}^3$ form must miss by more than 5%.
    - Test id: `tests/escape/test_dispatcher.py::test_energy_limited_state_matches_the_energy_limited_formula`
    - Command: `pytest -m reference_pinned tests/escape/test_dispatcher.py --validation-plots`
    - Last compared: 13 November 2026.

## The power that a fast loss needs follows from the first law

**Why this check exists.** ZEPHYRUS sets no energy limit on boil-off. The column `esc_energy_ratio` marks the steps where that rate needs more power than star and interior give. A wrong sign of the heat term, a lift without the pull of the star, or a wrong area for the starlight would mark the wrong steps.

**What it tests.** A planet of 0.76 Earth masses loses a hydrogen envelope by boil-off at 2.6 × 10$^{14}$ kg s$^{-1}$. Every level of its atmosphere gets the same heat capacity, 9000 J kg$^{-1}$ K$^{-1}$, and the surface temperature goes from 1500 to 4500 K. The test runs the dispatcher through PROTEUS and compares the column with the closed form.

**How we know the right answer.** The energy that 1 kg of gas needs is the lift to the Hill radius, plus half the squared sound speed, minus the heat that it gives off. With a constant heat capacity $c_p$ this heat is $c_p (T_\mathrm{surf} - T_\mathrm{out})$, with the temperatures of the surface and of the outflow. The result can then be written down by hand. The [explanation of the column](../../Explanations/model.md#does-a-fast-loss-have-enough-energy) defines each term.

**Why it matters.** Boil-off can remove a whole atmosphere early in a run. Where the ratio is above 1, the time that this takes is too short, and a study must not read it as a result.

![Ratio of needed power to power at hand against the surface temperature](../../assets/validation/escape_energy_ratio.svg#only-light){ width="80%" }
![Ratio of needed power to power at hand against the surface temperature](../../assets/validation/escape_energy_ratio_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the surface temperature, and the y-axis the ratio of the needed power to the power at hand. The solid line is the closed form, and the circles are the values of the helpfile column. A hotter surface gives the gas more heat to pay for its lift, so the ratio falls. The dashed line leaves this heat out. A pass means that the circles lie on the solid line.

**Known limit.** The heat capacity is constant here, so this case does not check the integral over a real column. The test `test_stored_loss_steps_give_the_ratio_of_a_separate_evaluation` does that. It compares 1 boil-off step and 1 step of Roche-lobe overflow of 2 coupled runs with a separate evaluation, within 1%.

??? info "Test details"
    - Reference: first law of a steady stream, with the potential of planet and star of Erkaev et al. (2007).
    - Tolerance: relative 1e-4. The lift alone must miss by more than 15%, and a lift without the pull of the star by more than 2%.
    - Test id: `tests/escape/test_energy.py::test_constant_heat_capacity_gives_the_closed_form`
    - Command: `pytest -m reference_pinned tests/escape/test_energy.py --validation-plots`
    - Last compared: 23 December 2026.

[^cite-erkaev2007]: N. V. Erkaev, Yu. N. Kulikov, H. Lammer, F. Selsis, D. Langmayr, G. F. Jaritz, H. K. Biernat, *[Roche lobe effects on the atmospheric loss from “Hot Jupiters”](https://doi.org/10.1051/0004-6361:20066929)*, Astronomy & Astrophysics, 472, 329-334, 2007. [SciX](https://scixplorer.org/abs/2007A%26A...472..329E/abstract).
