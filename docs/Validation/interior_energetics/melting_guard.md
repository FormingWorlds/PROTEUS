# Validation: valid pressure range of the melting curves

## What this page checks

At what pressure do the melting curves of a run stop giving usable temperatures?
PROTEUS stops a run whose mantle is deeper than that pressure (`src/proteus/interior_energetics/melting_guard.py`).
A melting-curve set is a solidus file and a liquidus file, each a list of pressure and temperature rows.
Validation here means that we run the code on the 3 served sets and compare the range it finds with what the rows of the records show.
If this part of the code is wrong, a run uses melting temperatures that are clipped or swapped without a message, or a run stops on a set that is valid.
The range is described in [Valid pressure range of a melting-curve set](../../Reference/melting_curves.md#valid-pressure-range-of-a-melting-curve-set); the box "Test details" gives the reference, the tolerance and the command.

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/interior_energetics/test_slow_melting_guard_served.py::test_wolf_bower_fails_where_the_record_shows` | The rows of the served record [15728072](https://doi.org/10.5281/zenodo.15728072) (`Wolf_Bower+2018`), mapped with the 1 TPa EOS tables of record [19473625](https://doi.org/10.5281/zenodo.19473625) | The end of the range with and without the EOS table to `rel=1e-9` (the rows lie on a 1 GPa grid), the reason of each, and that the stored limit equals the derived one. | 2026-12-22 |
| `tests/interior_energetics/test_slow_melting_guard_served.py::test_monteux_minus_600_ends_at_its_liquidus_table_edge` | The rows of the served record [15728138](https://doi.org/10.5281/zenodo.15728138) (`Monteux-600`), with the same EOS tables | The end of the range with and without the EOS table to `rel=1e-9`, and the reason of the first. | 2026-12-22 |
| `tests/interior_energetics/test_slow_melting_guard_served.py::test_monteux_plus_600_ends_at_its_liquidus_table_edge` | The rows of the served record [25570486](https://doi.org/10.5281/zenodo.25570486) (`Monteux+600`), with the same EOS tables | The end of the range with and without the EOS table to `rel=1e-9`, and the reason of the first. | 2026-12-22 |

### Terms used on this page

- Solidus and liquidus: the temperatures at which the mantle starts to melt and is fully molten, as functions of pressure.
- EOS table: the equation of state (EOS) table that maps a temperature of the liquidus (`temperature_melt.dat`) or of the solidus (`temperature_solid.dat`) to an entropy, for SPIDER and Aragog.
- EOS ceiling: the highest temperature of an EOS table at a pressure. A row at or above it gets the entropy of the table edge, not of the curve.
- Valid to: the pressure of the last row before the first faulty row.

## The served sets fail where their rows show

**Why this check exists.** The served sets come with a fixed EOS table, and each of them stops being valid at a known row. The test fails when the guard puts a limit 1 row too deep or too shallow (1 GPa is far outside the tolerance).

**What it tests.** The 3 tests, 1 for each served set, derive the range with the code that a run uses:

| `melting_dir` | First faulty row | Valid to (SPIDER, Aragog) | Valid to (no EOS table) |
|---|---|---|---|
| `Wolf_Bower+2018` | liquidus at the EOS ceiling from 398 GPa; solidus above liquidus from 475 GPa | 397 GPa | 397 GPa (stored limit) |
| `Monteux-600` | liquidus at the EOS ceiling from 714 GPa | 713 GPa | 999 GPa (last row) |
| `Monteux+600` | liquidus at the EOS ceiling from 539 GPa | 538 GPa | 999 GPa (last row) |

**How we know the right answer.** The order fault (475 GPa) and the last row (999 GPa) come from the rows of the records alone. The rows at the EOS ceiling (398, 539 and 714 GPa) come from the rows together with the tables of record 19473625. At 397 GPa the `Wolf_Bower+2018` liquidus lies 2.9 × 10<sup>-5</sup> (relative) below the ceiling, and every row from 398 GPa lies 5 × 10<sup>-12</sup> to 1.4 × 10<sup>-11</sup> above it. A row within 10<sup>-9</sup> (relative) of the ceiling also counts as on it, so round-off does not move the limit. These relative differences come from a script on the same files; the tests do not assert them.

**Why it matters.** Beyond 397 GPa the `Wolf_Bower+2018` liquidus is a property of the EOS table, not of the mantle material. A run with a deeper mantle would melt and freeze at the wrong temperatures without a message.

**Known limit.** The 3 tests fetch the 4 records, so they run in the nightly slow tier, not in the unit tier of a pull request. Unit tests in `tests/interior_energetics/test_melting_guard.py` cover the other cases. The same slow file shows why a set that starts deeper than the mantle top stops the Zalmoxis structure and a two-phase gradient: `test_zalmoxis_takes_the_solid_density_shallower_than_the_first_row` and `test_a_two_phase_gradient_takes_the_solid_table_shallower_than_the_first_row`.

![Wolf_Bower+2018 solidus, liquidus and EOS ceiling against pressure](../../assets/validation/interior_energetics_melting_guard_wolf_bower.svg#only-light){ width="80%" }
![Wolf_Bower+2018 solidus, liquidus and EOS ceiling against pressure](../../assets/validation/interior_energetics_melting_guard_wolf_bower_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the pressure in GPa, and the y-axis the temperature in kK (1 kK = 1000 K). The solid lines are the solidus and liquidus rows of record 15728072 (every 20th row). The dotted line is the EOS ceiling of `temperature_melt.dat` in record 19473625. The dashed line marks the last liquidus row below the ceiling (397 GPa), and the dash-dotted line the last row where the solidus is below the liquidus (474 GPa). A pass means that the guard ends the range at these rows; the lower one, 397 GPa, is the end of the set.

??? info "Test details"
    - Reference: the rows of records 15728072, 25570486 and 15728138, with the EOS tables of record 19473625.
    - Tolerance: `rel=1e-9` on each end of a range above 0; the start of the range and the stored limit are compared exactly.
    - Test ids: `tests/interior_energetics/test_slow_melting_guard_served.py::test_wolf_bower_fails_where_the_record_shows` (the plot), `::test_monteux_minus_600_ends_at_its_liquidus_table_edge` and `::test_monteux_plus_600_ends_at_its_liquidus_table_edge`
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_slow_melting_guard_served.py --validation-plots`
    - CI: the misc shard of the nightly slow tier, on Linux and macOS.
