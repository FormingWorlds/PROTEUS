# Validation: the radiogenic heat of a wet mantle

## What this page checks

This page checks how much radiogenic heat a mantle gives when part of its mass is dissolved water. The radioactive isotopes stay in the silicate, so only the silicate mass may give heat. Zalmoxis writes the silicate mass fraction of each mantle node, and Aragog multiplies its radiogenic heating by it. [The radiogenic heat of a wet mantle](../../Explanations/model.md#the-radiogenic-heat-of-a-wet-mantle) explains the formula.

Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. Here the right answer is the silicate mass times the heating per kilogram. Without the fraction, the radiogenic power of a run with `interior_struct.zalmoxis.dry_mantle = false` would be too high by the share of the volatiles in the mantle. The page has 1 case, which says why the check exists, what it tests, how we know the right answer and why it matters. A box "Test details" ends the case.

## Source under test

`silicate_mass_fraction` and `check_silicate_mass` in `src/proteus/interior_struct/silicate_fraction.py`, and the call in `src/proteus/interior_struct/zalmoxis.py` that writes the fraction to column 6 of `data/zalmoxis_output.dat`.

## The radiogenic power is that of the silicate mass

**Why this check exists.** Zalmoxis writes the fraction and Aragog reads it. If the column is missing, the heat of the whole mantle mass goes into the model without an error message. If it holds a wrong share, the heat is wrong by the difference.

**What it tests.** The test takes 7 states of a coupled run of a planet of 3.02 Earth masses. The mantle holds 4.1 % of dissolved water in the first state and 0.1 % in the last, because the water leaves the mantle while it freezes. For each state the test solves the structure again with Zalmoxis and the PALEOS tables. PROTEUS then builds the Aragog solver on the file of this structure, and the solver gives the radiogenic power. The test does this 2 times: with column 6, and with the same file cut to 5 columns. With column 6 the power must equal the silicate mass times the heating, to 0.5 %.

**How we know the right answer.** The silicate mass follows from the mass budget: the mantle mass less the mass of water that the outgassing module dissolved in it. The heating in W per kilogram of silicate follows from the radioactive decay law. Neither value uses column 6.

**Why it matters.** The radiogenic power enters the energy balance of the mantle. Without column 6 it is 4.3 % too high in the first state, and the error changes while the water leaves the mantle.

![Radiogenic power against time with and without the silicate fraction, and the silicate mass times the heating](../../assets/validation/interior_struct_silicate_power.svg#only-light){ width="80%" }
![Radiogenic power against time with and without the silicate fraction, and the silicate mass times the heating](../../assets/validation/interior_struct_silicate_power_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The powers are calculated for each structure alone, not taken from the output of the coupled run. The x-axis is the time in the coupled run, in million years. The y-axis is the radiogenic power of the mantle in TW ($10^{12}$ W); it does not start at 0. The line is the silicate mass times the heating. Circles are the Aragog power with column 6, and squares the power without it. A pass means that the circles lie on the line within 0.5 %, about 2 TW. The squares start above the line by the share of the water and come down to it when the water has left.

The line rises by 1.1 %, for 2 reasons. The run holds the oxygen fugacity, so oxygen leaves the volatiles and joins the silicate, whose mass grows by 1.9 %. The heating per kilogram falls by 0.8 % because the isotopes decay.

**Known limit.** The circles lie 0.07 % to 0.31 % below the line. The structure takes the melt fraction of each node from the melting curves, and the outgassing module uses the melt fraction of the Aragog mantle. The structure puts the water into slightly more melt, so it counts slightly too much water. In the last state, where 1.3 % of the mantle is melt, this error (0.29 %) is larger than the error without column 6 (0.17 %). The heating also counts isotopes per kilogram of silicate, so the oxygen that joins the silicate brings 1.9 % more isotopes with it.

??? info "Test details"
    - Date of the last comparison: 2026-12-24, with Zalmoxis 26.12.10 and Aragog with cell masses from the structure.
    - Reference: silicate mass of the budget, $M_\mathrm{int} - M_\mathrm{core} - M_\mathrm{H_2O}$, times the decay law with the isotope data and the star age (0.01 Gyr at the start) of the run; states in `tests/interior_struct/fixtures/silicate_fraction/wet_states.npz`.
    - Tolerance: relative 0.5 % with column 6. Without it the power must be the budget value over 1 minus the water share, to 0.1 %, and more than 1 % too high in each state with more than 1 % of water.
    - Test id: `tests/interior_struct/test_slow_silicate_fraction.py::test_the_radiogenic_power_is_that_of_the_silicate_mass`
    - Command: `pytest tests/interior_struct/test_slow_silicate_fraction.py --validation-plots`

## The effect in coupled runs

The error is a share of the radiogenic heat, which is itself a small part of the heat that the planet loses. The table gives the radiogenic heat over the heat lost, from the start until 5 % of the mantle is melt, from the output of complete coupled runs. It is not a result of the test above.

| Planet | Water in the molten mantle | Radiogenic heat over heat lost |
|---|---|---|
| 1 Earth mass | 0.03 % | 0.02 % |
| 3 Earth masses | 4.2 % | 0.16 % |

The fraction changes at most 4.3 % of this share, less than 0.01 % of the heat lost. It therefore corrects the energy balance and has almost no effect on the time at which the mantle freezes.

## Other tests

| Test | What it checks |
|---|---|
| `tests/interior_struct/test_silicate_fraction.py::test_the_fraction_follows_the_melt_fraction_of_the_node` | the fraction of a molten, a half molten and a solid node |
| `tests/interior_struct/test_silicate_fraction.py::test_the_species_are_those_of_the_density` | the fraction uses the same mixture as the density, for water, hydrogen and both |
| `tests/interior_struct/test_silicate_fraction.py::test_the_fraction_stays_between_its_end_members` | the fraction lies in (0, 1] and between the values of the melt and the solid, for random inputs |
| `tests/interior_struct/test_silicate_fraction.py::test_the_column_integrates_to_the_silicate_mass` | the silicate mass of a uniform shell; a dissolved volatile that the density leaves out counts as silicate |
| `tests/interior_struct/test_silicate_fraction.py::test_a_silicate_mass_beyond_the_tolerance_is_logged` | the warning starts at 0.5 %, on both sides |
| `tests/interior_struct/test_zalmoxis.py::test_zalmoxis_solver_writes_the_silicate_fraction_of_its_density` | column 6 of the file is the fraction at the pressure and temperature of its row, at the surface pressure in a last row with a pressure of 0, and 1 in a dry mantle |
| `tests/interior_struct/test_zalmoxis.py::test_the_mesh_file_has_5_columns_or_a_silicate_fraction` | the readers take 5 columns or a valid column 6, and refuse other files |
