# energy.py Validation

## What this page checks

This page checks `src/proteus/escape/energy.py`. It compares the power that a gas loss needs with the power that the star and the interior give. The result is the helpfile column `esc_energy_ratio`. A value above 1 marks a step whose loss is too fast. Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. If this ratio is wrong, the escape rates stay the same, but a user can trust a loss time that is not possible. The [explanation of the column](../../Explanations/model.md#does-a-fast-loss-have-enough-energy) defines each term.

## Source under test
`src/proteus/escape/energy.py` (the energy need of the gas, the heat that it gives off, and the power at hand).

## Reference-pinned tests

| Test ID | Reference | What is pinned |
|---|---|---|
| `test_energy::test_constant_heat_capacity_gives_the_closed_form` | First law of a steady stream with a constant heat capacity, with the potential of planet and star of Erkaev et al. (2007)[^cite-erkaev2007] | The ratio at 7 surface temperatures, to `rtol=1e-4`. |

## The power that a fast loss needs follows from the first law

**Why this check exists.** ZEPHYRUS sets no energy limit on boil-off. The column marks the steps where that rate needs more power than star and interior give. A wrong sign of the heat term, a lift without the pull of the star, or a wrong area for the starlight would mark the wrong steps.

**What it tests.** A planet of 0.77 Earth masses loses its envelope by boil-off. The test replaces the envelope with pure hydrogen and gives every level the same heat capacity, 9000 J kg$^{-1}$ K$^{-1}$. The surface temperature goes from 1500 to 4500 K. The test runs the dispatcher through PROTEUS and compares the column with the closed form.

**How we know the right answer.** 1 kg of gas needs the energy for its lift to the Hill radius, plus half the squared sound speed, minus the heat that it gives off. With a constant heat capacity $c_p$ this heat is $c_p (T_\mathrm{surf} - T_\mathrm{out})$, with the temperatures of the surface and of the outflow. The result can then be written down by hand.

**Why it matters.** Boil-off can remove a whole atmosphere early in a run. Where the ratio is above 1, the time that this takes is too short, and a study must not read it as a result.

![Ratio of needed power to power at hand against the surface temperature](../../assets/validation/escape_energy_ratio.svg#only-light){ width="80%" }
![Ratio of needed power to power at hand against the surface temperature](../../assets/validation/escape_energy_ratio_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the surface temperature, and the y-axis the ratio of the needed power to the power at hand. The solid line is the closed form, and the circles are the values of the helpfile column. A hotter surface gives the gas more heat to pay for its lift, so the ratio falls. The dashed line leaves this heat out. A pass means that the circles lie on the solid line.

**Known limit.** Both sides use the escape rate of the dispatcher, so this case does not check the rate. The heat capacity is constant here, so the integral over a real column is not checked either. The test `test_stored_loss_steps_give_the_ratio_of_a_separate_evaluation` takes real columns. It compares the ratio of 1 step of boil-off and 1 step of Roche-lobe overflow with a separate evaluation, to a relative tolerance of 0.2%. The 2 columns come from coupled runs, with rounded values at about 20 levels each.

??? info "Test details"
    - Reference: first law of a steady stream, with the potential of planet and star of Erkaev et al. (2007).
    - Tolerance: relative 1e-4. The ratio without the heat must miss by more than 15%, and the ratio with the potential of the planet alone by more than 2%.
    - Test id: `tests/escape/test_energy.py::test_constant_heat_capacity_gives_the_closed_form`
    - Command: `pytest -m reference_pinned tests/escape/test_energy.py --validation-plots`
    - Last compared: 23 December 2026.

[^cite-erkaev2007]: N. V. Erkaev, Yu. N. Kulikov, H. Lammer, F. Selsis, D. Langmayr, G. F. Jaritz, H. K. Biernat, *[Roche lobe effects on the atmospheric loss from “Hot Jupiters”](https://doi.org/10.1051/0004-6361:20066929)*, Astronomy & Astrophysics, 472, 329-334, 2007. [SciX](https://scixplorer.org/abs/2007A%26A...472..329E/abstract).
