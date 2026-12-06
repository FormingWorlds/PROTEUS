# Validation: valid pressure range of the melting curves

## What this page checks

This page checks the guard that stops a run when the mantle is deeper than the valid pressure range of its melting curves (`src/proteus/interior_energetics/melting_guard.py`).
A melting-curve set is a solidus file and a liquidus file, each a list of pressure and temperature rows.
The guard finds the pressure up to which a set is valid, and the run stops with `MeltingCurveRangeError` when the mantle goes deeper.
Validation here means that we run the code on the served sets and compare the limits it finds with what the rows of the records show.
If this part of the code is wrong, a run uses melting temperatures that are clipped or swapped without a message, or a run stops on a set that is valid.
The box "Test details" at the end of the case gives the reference, the tolerance, the test id and the command.
The checks themselves are described in [Valid pressure range of a melting-curve set](../../Reference/melting_curves.md#valid-pressure-range-of-a-melting-curve-set).

**Terms of this page.**

- Solidus and liquidus: the temperatures at which the mantle starts to melt and is fully molten, as functions of pressure.
- EOS ceiling: the highest temperature of the equation of state (EOS) table `temperature_melt.dat` at a pressure. The entropy path maps each liquidus row to an entropy with this table; a row at or above the ceiling gets the entropy of the table edge.
- Valid to: the pressure of the last row before the first faulty row.

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/interior_energetics/test_melting_guard.py::test_served_sets_fail_where_the_records_show` | The rows of the served records [15728072](https://doi.org/10.5281/zenodo.15728072) (`Wolf_Bower+2018`), [15728091](https://doi.org/10.5281/zenodo.15728091) (`Monteux+600`) and [15728138](https://doi.org/10.5281/zenodo.15728138) (`Monteux-600`), mapped with the 1 TPa EOS tables of record [19473625](https://doi.org/10.5281/zenodo.19473625) | The limits of the 3 served sets, from the P-T files through the derivation of the P-S curves that a run uses. Pressures match to `rel=1e-9` (the rows lie on a 1 GPa grid). | 2026-12-06 |

## The served sets fail where their rows show

**Why this check exists.** The served sets come with a fixed EOS table, and each of them stops being valid at a known row. The guard must find that row in the files that a run reads, not in a copy of them.

**What it tests.** The test derives the limits of the 3 served sets with the code that a run uses. For `Wolf_Bower+2018` the liquidus is at the EOS ceiling from 398 GPa, so the set is valid to 397 GPa; its solidus rises above its liquidus from 475 GPa, and above the ceiling of the solid table from 871 GPa. The stored file limit of the set, which the paths without an EOS table use, must equal the table-edge limit of 397 GPa. The `Monteux+600` set fails from its first row, because its solidus lies 600 K above its liquidus. The `Monteux-600` liquidus reaches the EOS ceiling at 714 GPa. All 3 sets start at 0 GPa and end at 999 GPa, so the file start applies to no mantle, and the file end lies beyond every other limit and changes no result.

**How we know the right answer.** The rows of the records give it. In record 15728072, the liquidus rows from 398 GPa hold the EOS ceiling, not a melting temperature; this is visible in the plot, where the liquidus lies on the ceiling. The order fault is the first row where the solidus temperature is higher than the liquidus temperature.

**Why it matters.** Beyond 397 GPa the `Wolf_Bower+2018` liquidus is a property of the EOS table, not of the mantle material. A run with a deeper mantle would melt and freeze at the wrong temperatures without a message.

![Wolf_Bower+2018 solidus, liquidus and EOS ceiling against pressure](../../assets/validation/interior_energetics_melting_guard_wolf_bower.svg#only-light){ width="80%" }
![Wolf_Bower+2018 solidus, liquidus and EOS ceiling against pressure](../../assets/validation/interior_energetics_melting_guard_wolf_bower_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the pressure in GPa, and the y-axis the temperature in kK. The solid lines are the solidus and liquidus rows of record 15728072 (every 20th row). The dotted line is the EOS ceiling of `temperature_melt.dat` in record 19473625. The dashed line marks the first table-edge row of the liquidus (398 GPa), and the dash-dotted line the first row where the solidus is above the liquidus (475 GPa). A pass means that the guard finds these 2 rows; the set is then valid to 397 GPa.

??? info "Test details"
    - Reference: the rows of records 15728072, 15728091 and 15728138, with the EOS tables of record 19473625.
    - Tolerance: `rel=1e-9` on each pressure.
    - Test id: `tests/interior_energetics/test_melting_guard.py::test_served_sets_fail_where_the_records_show`
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_melting_guard.py --validation-plots`
