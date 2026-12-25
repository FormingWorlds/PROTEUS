# Validation: the bridgmanite entropy of the tables

## What this page checks

Does Aragog compute the right heat flow and melting temperature from the tables of pressure and entropy that PROTEUS writes for a PALEOS mantle? If the tables were wrong, Aragog would move heat where no heat flows, or melt the mantle at a wrong temperature. Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance.

The setting `interior_struct.zalmoxis.brg_entropy` chooses the entropy of bridgmanite and post-perovskite, the solid MgSiO$_3$ phases above 12 GPa:

- `debye893` corrects it to agree with laboratory data.
- `paleos` takes it from the PALEOS files.

The choice changes how fast a magma ocean freezes. A coupled run of 1 Earth mass with Aragog and AGNI (80 levels) reaches a melt fraction of 0.10 after 0.77 Myr with `debye893` and after 0.91 Myr with `paleos`, and a melt fraction of 0.01 after 2.44 and 2.13 Myr.

Zalmoxis makes the correction, and [its own page](https://proteus-framework.org/Zalmoxis/Validation/bridgmanite_entropy.html) compares the entropy with laboratory data. The cases below check what Aragog computes from the tables.

## Source under test
In a run, `src/proteus/interior_struct/table_options.py` sets the option before the first table is read. The cases below set it directly in Zalmoxis, let `generate_spider_tables` in `src/proteus/interior_struct/zalmoxis.py` write the tables and read them with Aragog.

## Reference-pinned tests

| Test ID | Reference | What is pinned |
|---|---|---|
| `test_brg_entropy_tables::test_a_mantle_of_uniform_temperature_conducts_almost_no_heat` | Fourier's law (analytical) | Largest magnitude of the conductive flux of Aragog at the inner nodes, at 400, 700 and 1300 K on 81 nodes: below 8 mW m$^{-2}$ with `debye893`, above 15 mW m$^{-2}$ at 1300 K with `paleos`, and smaller with `debye893` at each temperature |
| `test_brg_entropy_tables::test_aragog_reads_the_solidus_at_the_written_solidus` | 0.8 times the PALEOS liquidus, the input of the tables | Solid temperature at the written solidus within 5 K at 20000 pressures |

## Conduction in a mantle of uniform temperature

**Why this check exists.** Aragog evolves the entropy of the mantle and computes conduction from the entropy gradient. At 12 GPa pyroxene changes to bridgmanite and the solid entropy drops, also when the temperature is the same on both sides. Between 2 mesh cells Aragog then sees an entropy gradient that no temperature gradient belongs to, and it computes a false heat flow. An entropy of bridgmanite that is too low makes this drop, and the false flow, larger.

**What it tests.** PROTEUS writes the tables of a 1 Earth-mass planet with both options. The test gives every cell of an Aragog mantle the same temperature: 400, 700 or 1300 K. The mesh has 81 nodes; its cells are equal in Aragog's mass coordinate. With `debye893` the magnitude of the conductive flux must stay below 8 mW m$^{-2}$ at every node between the 2 boundaries. At each temperature its largest value must be smaller than with `paleos`, and at 1300 K `paleos` must give more than 15 mW m$^{-2}$.

**How we know the right answer.** Fourier's law says that heat flows by conduction only along a temperature gradient. The right answer is 0.

**Why it matters.** A false flow heats the mantle on one side of 12 GPa and cools it on the other. It matters most in the late evolution, when the mantle is solid and conduction carries the heat through the cold lid.

![Conductive flux of Aragog against pressure in a mantle of uniform temperature](../../assets/validation/interior_struct_brg_entropy_conduction.svg#only-light){ width="80%" }
![Conductive flux of Aragog against pressure in a mantle of uniform temperature](../../assets/validation/interior_struct_brg_entropy_conduction_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the pressure in GPa near the phase change, the y-axis the conductive flux in mW m$^{-2}$ with its sign. Each colour is one temperature, each mark a mesh node. Solid lines are the default `debye893`, dotted lines `paleos`. The test takes the largest distance from 0 at all inner nodes, also those outside the plot. A pass means:

- The solid lines stay between the 2 thin grey lines, the limit.
- At each temperature the solid line stays closer to 0 than the dotted line at its largest distance.
- At 1300 K the dotted line goes further from 0 than 15 mW m$^{-2}$.

The false flux is negative, downwards, and largest at the node at 12.3 GPa:

| Temperature (K) | `debye893` (mW m$^{-2}$) | `paleos` (mW m$^{-2}$) |
|---:|---:|---:|
| 400 | -4.2 | -9.3 |
| 700 | -5.1 | -13.4 |
| 1300 | -6.2 | -20.6 |

**Known limit.** The false flux is smaller, not 0, because the entropy still drops a little at 12 GPa. Its size grows with a finer mesh: 7.6 mW m$^{-2}$ at 1300 K with 161 nodes, against 6.2 mW m$^{-2}$ with 81.

??? info "Test details"
    - Reference: Fourier's law, 0 at uniform temperature.
    - Tolerance: magnitude below 8 mW m$^{-2}$ at every inner node for the 3 temperatures; `paleos` must give more than 15 at 1300 K and more than `debye893` at each temperature, which shows that the test tells the 2 entropies apart.
    - Test id: `tests/interior_struct/test_brg_entropy_tables.py::test_a_mantle_of_uniform_temperature_conducts_almost_no_heat` (slow tier)
    - Command: `pytest -m reference_pinned tests/interior_struct/test_brg_entropy_tables.py --validation-plots`

## Solidus that Aragog reads

**Why this check exists.** The solidus is the temperature at which the last melt freezes when the mantle cools. Zalmoxis writes this curve and the tables, and Aragog reads them. A different interpolation in the 2 codes, or a curve that belongs to other tables, would melt the mantle at a wrong temperature.

**What it tests.** Aragog reads the entropy of the solidus and then the temperature at that entropy, at 20000 pressures from 1 bar to 349.9 GPa, just below the end of the tables, for both options. The temperature must be the solidus temperature within 5 K.

**How we know the right answer.** The solidus temperature is the input of the tables: 0.8 times the PALEOS liquidus, a formula in pressure. The liquidus is the temperature above which the rock is fully molten.

**Why it matters.** The solidus sets when the last melt of the magma ocean freezes.

![Error of the solid temperature at the solidus against pressure for both entropies](../../assets/validation/interior_struct_brg_entropy_solidus.svg#only-light){ width="80%" }
![Error of the solid temperature at the solidus against pressure for both entropies](../../assets/validation/interior_struct_brg_entropy_solidus_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the pressure in GPa, the y-axis the magnitude of the temperature error in K. Each curve joins the largest errors in 200 equal parts of the logarithm of pressure, each at the middle of its part. Each colour is one entropy, and the 2 curves lie almost on each other. The grey line is the limit of 5 K. A pass means that both curves stay below it. The largest error is 0.7 K for both entropies, at 9.2 GPa. The other narrow peaks are smaller.

**Known limit.** The liquidus formula is the same in the tables and in the reference, so this case does not check the formula. The [liquidus case](zalmoxis.md#mgsio3-liquidus-at-135-gpa) checks it at 1 pressure. The [Zalmoxis page](https://proteus-framework.org/Zalmoxis/Validation/equation_of_state.html#solidus-read-back-from-the-solid-table-for-6-planet-masses) shows the same error for 6 planet masses.

??? info "Test details"
    - Reference: 0.8 times the PALEOS liquidus.
    - Tolerance: 5 K at every pressure.
    - Test id: `tests/interior_struct/test_brg_entropy_tables.py::test_aragog_reads_the_solidus_at_the_written_solidus` (slow tier)
    - Command: `pytest -m reference_pinned tests/interior_struct/test_brg_entropy_tables.py --validation-plots`

## Coverage

The unit tests in `tests/interior_struct/test_table_options.py` check that:

- a new run and a resumed run use the intended entropy, and a resume records the entropy it keeps;
- a resume passes over an incomplete table folder, and stops when no recorded folder is complete, when the recorded shared folder is gone, on tables of the other entropy and on a broken run record that it needs;
- the run keeps its earlier tables when a build is interrupted, lacks a file or cannot write its key, when the new folder cannot be moved, and when SIGTERM or SIGKILL ends the job just before or after this move;
- a resume of tables without the 2 phase masks builds them again with the entropy of the run;
- the tables of the 2 options have different keys, and a key without the option means the default of the Zalmoxis release that made the tables;
- the heat capacity and the adiabatic gradient of the initial state of an accreted planet follow the option.

## Last verified
2026-12-25
