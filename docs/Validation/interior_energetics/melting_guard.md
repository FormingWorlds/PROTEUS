# Validation: valid pressure range of the melting curves

## What this page checks

This page checks the guard that stops a run when the mantle is deeper than the valid pressure range of its melting curves (`src/proteus/interior_energetics/melting_guard.py`).
A melting-curve set is a solidus file and a liquidus file, each a list of pressure and temperature rows.
Validation here means that we run the code on the 3 served sets and compare the limits it finds with what the rows of the records show.
If this part of the code is wrong, a run uses melting temperatures that are clipped or swapped without a message, or a run stops on a set that is valid.
The checks themselves are described in [Valid pressure range of a melting-curve set](../../Reference/melting_curves.md#valid-pressure-range-of-a-melting-curve-set); the box "Test details" gives the reference, the tolerance and the command.

**Terms of this page.**

- Solidus and liquidus: the temperatures at which the mantle starts to melt and is fully molten, as functions of pressure.
- EOS ceiling: the highest temperature of the equation of state (EOS) table `temperature_melt.dat` at a pressure. The entropy path maps each liquidus row to an entropy with this table; a row at or above the ceiling gets the entropy of the table edge.
- EOS floor: the lowest temperature of the EOS table at a pressure. A row at or below the floor also gets the entropy of the table edge.
- Entropy path: the way SPIDER and Aragog read a set. PROTEUS maps each P-T row to an entropy with the EOS table.
- Valid to: the pressure of the last row before the first faulty row.

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/interior_energetics/test_melting_guard.py::test_served_sets_fail_where_the_records_show` | The rows of the served records [15728072](https://doi.org/10.5281/zenodo.15728072) (`Wolf_Bower+2018`), [15728091](https://doi.org/10.5281/zenodo.15728091) (`Monteux+600`) and [15728138](https://doi.org/10.5281/zenodo.15728138) (`Monteux-600`), mapped with the 1 TPa EOS tables of record [19473625](https://doi.org/10.5281/zenodo.19473625) | The limits of the 3 served sets, from the P-T files through the derivation of the P-S curves that a run uses. Pressures match to `rel=1e-9` (the rows lie on a 1 GPa grid). | 2026-12-06 |

## The served sets fail where their rows show

**Why this check exists.** The served sets come with a fixed EOS table, and each of them stops being valid at a known row. The test fails when the guard puts a limit 1 row too deep or too shallow (1 GPa is far outside the tolerance), or when it reads the limit from a file other than the one a run reads.

**What it tests.** The test derives the limits of the 3 served sets with the code that a run uses:

| `melting_dir` | First fault | Valid to (entropy path) | Valid to (no EOS table) |
|---|---|---|---|
| `Wolf_Bower+2018` | liquidus at the EOS ceiling from 398 GPa; solidus above liquidus from 475 GPa; solidus at the ceiling of the solid table from 871 GPa | 397 GPa | 397 GPa (stored file limit) |
| `Monteux-600` | liquidus at the EOS ceiling from 714 GPa | 713 GPa | 999 GPa (file end) |
| `Monteux+600` | solidus above liquidus from the first row; liquidus at the EOS ceiling from 617 GPa | no row | no row |

In the `Monteux+600` files the solidus lies 600 K above the liquidus on every row, and in the `Monteux-600` files 600 K below it. All 3 sets start at 0 GPa and end at 999 GPa, so the file start gives no warning, and the file end lies beyond every other limit and changes no result. No row of the 3 sets lies below the lowest temperature of the EOS tables.

**How we know the right answer.** The order fault (475 GPa) and the file ends (0 and 999 GPa) come from the rows of the records alone. The table-edge faults (398, 617, 714 and 871 GPa) come from the rows together with the EOS ceiling of record 19473625. The plot shows the liquidus meeting the ceiling near 400 GPa, but the 1 GPa step between 397 and 398 GPa is too small to see. The liquidus lies 2.9 × 10<sup>-5</sup> (relative) below the ceiling at 397 GPa, and every row from 398 GPa lies 5 × 10<sup>-12</sup> to 1.4 × 10<sup>-11</sup> above it, so the sign of the difference separates the 2 rows. The guard also counts a row within 10<sup>-9</sup> (relative) of the ceiling or the floor as on it, so a row that round-off moves just inside the table stays a table-edge row; unit tests check that margin. These numbers come from a script on the same files; the served-set test does not assert them.

**Why it matters.** Beyond 397 GPa the `Wolf_Bower+2018` liquidus is a property of the EOS table, not of the mantle material. A run with a deeper mantle would melt and freeze at the wrong temperatures without a message.

**Known limit.** This page checks the limits of the served sets. The other checks (the file start, a set from a local folder, the Zalmoxis structure) are covered by the unit tests in `tests/interior_energetics/test_melting_guard.py`.

![Wolf_Bower+2018 solidus, liquidus and EOS ceiling against pressure](../../assets/validation/interior_energetics_melting_guard_wolf_bower.svg#only-light){ width="80%" }
![Wolf_Bower+2018 solidus, liquidus and EOS ceiling against pressure](../../assets/validation/interior_energetics_melting_guard_wolf_bower_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the pressure in GPa, and the y-axis the temperature in kK. The solid lines are the solidus and liquidus rows of record 15728072 (every 20th row). The dotted line is the EOS ceiling of `temperature_melt.dat` in record 19473625. The dashed line marks the first table-edge row of the liquidus (398 GPa), and the dash-dotted line the first row where the solidus is above the liquidus (475 GPa). A pass means that the guard finds these 2 rows; the set is then valid to 397 GPa.

??? info "Test details"
    - Reference: the rows of records 15728072, 15728091 and 15728138, with the EOS tables of record 19473625.
    - Tolerance: `rel=1e-9` on each pressure.
    - Test id: `tests/interior_energetics/test_melting_guard.py::test_served_sets_fail_where_the_records_show`
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_melting_guard.py --validation-plots`
