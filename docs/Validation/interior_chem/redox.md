# Validation: `src/proteus/interior_chem/redox.py`

## What this page checks

As a magma ocean freezes, the growing crystals take up ferrous and ferric iron in different proportions.
These tests check how the iron ratio in the melt changes and how the model converts that ratio to oxygen fugacity.
They use a crystallisation sequence from Schaefer et al. (2024)[^cite-schaefer2024], the code archived by Schaefer & Elkins-Tanton (2025)[^cite-schaefer2025] and independent calibrations.
Last comparison on 2026-10-22.

| Test id | Reference | Source page | Scope |
|---|---|---|---|
| `tests/interior_chem/test_redox.py::test_crystallisation_step_replays_the_schaefer_2024_run` | Committed replay of the Schaefer et al. (2024) Earth model, 1000 km, initial Fe3+/FeT = 0.1, run 570 | Section 2.5, Table 3, Table S2; fixture `tests/interior_chem/fixtures/schaefer2024_1000km_replay.csv` | Feeds the bulk solid/melt D of FeO and FeO1.5 and the solid fraction of each of the 96 steps of that run to `_fe_into_new_solid` and checks that the liquid Fe3+/FeT matches at every step to 1e-10 (8e-14 observed), and that the fixture is Schaefer's equilibrium mass balance (to 1e-10). Guards: D times the melt concentration before the step misses by 1.7e-3, Rayleigh fractionation over each step by 8e-4, and a constant D(Fe2+) = 0.85, or the two D swapped, by more than 0.05. |
| `tests/interior_chem/test_redox.py::test_bridgmanite_coefficients_follow_schaefer_2024_in_the_lower_mantle` | Same run | Section 3.1, p. 11 (Fe3+/FeT flat to decreasing across the lower mantle and transition zone) | The tracker's own bridgmanite coefficients on Schaefer's crystallisation sequence: at P >= 22 GPa Fe3+/FeT falls monotonically, by 60-100 % of the drop in their run (74 %), within 5e-3 of it. Guard: D(Fe2+) = 0.85 makes it rise instead. |
| `tests/interior_chem/test_redox.py::test_pyroxene_coefficients_give_the_shallow_rise_of_schaefer_2024` | Same run | Section 3.1, p. 11 (Fe3+/FeT increases below 15 GPa) | The tracker's pyroxene coefficients make Fe3+/FeT rise monotonically from 15 to 2.5 GPa, by 1-3 times the rise in their run (2.3 times); the minimum lies between their 15 GPa and the 22 GPa cutoff. Guard: the pyroxene D(FeO) of their model run (0.345) gives a fall. |
| `tests/interior_chem/test_redox.py::test_surface_fo2_reproduces_schaefer_fo2lowp_h22_on_their_melt` | Schaefer et al. (2024) archived code, `fO2lowP_H22.m`, `IW_H21.m`, `makefigures_Earth.m`; mean values for the 1000 km model stored in the test at three steps | Eq 13, which is Eq 21 of Hirschmann (2022)[^cite-hirschmann2022], at 1 bar; Hirschmann (2021)[^cite-hirschmann2021] IW | Surface log10 fO2 and Delta-IW at steps 0, 50 and 90 of that run (2448, 1951, 1390 K; their melt composition and Fe3+/Fe2+) within 1e-6 of a numpy port of the archived functions. Guard: the fixed BSE composition of the tracker misses their evolving melt by more than 0.3 log units at step 90. Last compared 2026-10-26. |
| `tests/interior_chem/test_redox.py::test_bulk_prescription_follows_the_schaefer_2024_run` | Committed replay | Section 3.1 | With `planet.interior_chem.partition_coefficients = "bulk_BSE"` the tracker differs from run 570 by less than 0.01 at each step and turns at 12-18 GPa as their run does. Guard: the `mgsio3` coefficients miss by more than 0.02 and turn at 22 GPa. |
| `tests/interior_chem/test_redox.py::test_the_pressure_term_moves_metal_formation_away_from_the_coolest_cell` | Schaefer et al. (2024) | Section 3.1.1 | The pressure term moves the maximum iron activity from the coolest cell to a deeper cell. This test does not require metal saturation. |
| `tests/interior_chem/test_redox.py::test_hirschmann_iw_buffer_matches_oneill_eggins_at_one_bar_and_the_solid_volume_slope` | Hirschmann (2021) against O'Neill & Eggins (2002)[^cite-oneill2002] | Table 6 (p. 163), reaction Fe(s) + 0.5 O2 = FeO(liq), of O'Neill & Eggins (2002) | The IW buffer at 1 bar and its pressure slope from the solid molar volumes. |

## Crystallisation on the Schaefer et al. (2024) sequence

**Why this check exists.** The tracker's partition coefficients decide how the melt Fe3+/FeT changes as the magma ocean freezes. A wrong set changes the fO2 of every later outgassing step without any error.

**What it tests.** It feeds the crystallisation sequence of run 570 in the committed CSV (1000 km Earth magma ocean, f_0 = 0.1: the pressure and the solid fraction of each of its 96 steps) to the tracker's crystallisation step with the `bulk_BSE` coefficients, and with the `mgsio3` coefficients as the guard.

**How we know the right answer.** Run 570 gives the melt Fe3+/FeT after each step. `bulk_BSE` takes the bulk coefficients of the same run's layers, so it should follow that run.

**Why it matters.** It is the closest published reference for the redox evolution of a crystallising Earth magma ocean.

![Melt ferric fraction on the Schaefer et al. (2024) crystallisation sequence](../../assets/validation/redox_schaefer2024_crystallisation.svg#only-light){ width="80%" }
![Melt ferric fraction on the Schaefer et al. (2024) crystallisation sequence](../../assets/validation/redox_schaefer2024_crystallisation_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the pressure of the layer that crystallises in GPa, from the base of the magma ocean (left) to the surface (right); the y-axis is the melt Fe3+/FeT in mol/mol. Circles are run 570 (every fourth step and the last), the band is that run within 0.01, the solid line is `bulk_BSE` and the dashed line is `mgsio3`. The dotted line marks 22 GPa. A pass means that the solid line stays inside the band, with its minimum between 12 and 18 GPa, while the dashed line leaves the band (by up to 0.042, near 3 GPa) and turns at 22 GPa.

??? info "Test details"
    - Reference: Schaefer et al. (2024); run 570 (fixture `tests/interior_chem/fixtures/schaefer2024_1000km_replay.csv`).
    - Tolerance: 0.01 at every step; minimum between 12 and 18 GPa; `mgsio3` must miss by more than 0.02 and turn above 21 GPa.
    - Test id: `tests/interior_chem/test_redox.py::test_bulk_prescription_follows_the_schaefer_2024_run`
    - Command: `pytest -m reference_pinned tests/interior_chem/test_redox.py --validation-plots`

## Partition coefficients

The tracker uses only the MgSiO3 phases: bridgmanite at P >= 22 GPa and a
1:1 mix of clinopyroxene and orthopyroxene below. All D are solid/melt
ratios of mass concentration, the basis of Schaefer et al. (2024).

| Phase | D(Fe2+) | Source | D(Fe3+) | Source |
|---|---|---|---|---|
| Bridgmanite | 0.44 +- 0.19 | Table S1 (experimental D(FeO), n = 20) | 0.75 | Table 3, from Boujibar et al. (2016)[^cite-boujibar2016], Huang et al. (2023)[^cite-huang2023], Kuwahara & Nakada (2023)[^cite-kuwahara2023] |
| Clinopyroxene | 0.38 +- 0.23 | Table S1 (n = 40; Mallmann & O'Neill (2009)[^cite-mallmann2009]) | 0.45 | Table 3, Mallmann & O'Neill (2009) |
| Orthopyroxene | 0.69 +- 0.46 | Table S1 (n = 20; Mallmann & O'Neill (2009)) | 0.70 x D_cpx | Table 3, Eq 6 |
| Cpx/Opx 1:1 | 0.535 | Mean; equal Cpx and Opx fractions in their 2.5-15 GPa layer | 0.383 | Mean |

The sign of D(Fe3+) - D(Fe2+) decides whether a crystallising phase lowers
or raises the melt Fe3+/FeT. It is positive for bridgmanite (0.31) and
negative for the pyroxene mix (-0.15), which gives the fall in the lower
mantle and the rise above it, as in Schaefer et al. (2024) Section 3.1.

Schaefer et al. (2024) use Table S1 only to derive the exchange
coefficients Kd(Fe/Mg) = D(FeO)/D(MgO) of their Table S2; their model
applies the Kd, and D(FeO) follows from the mass balance against the
magma-ocean liquid. In their archived 1000 km run (f_0 = 0.1) the median
D(FeO) is 0.385 for bridgmanite, 0.33 for Cpx and 0.36 for Opx, lower than
Table S1 because their liquid is richer in MgO than the experimental melts
(D(MgO) of Opx 1.24 there against 2.36 in Table S1). With those values the
pyroxene mix has D(Fe2+) = 0.345 < D(Fe3+) and Fe3+/FeT falls at every
depth, so they do not give the shallow rise. Both sets lie within the
Table S1 uncertainties, which straddle D(Fe3+) for the pyroxenes: the sign
of the shallow trend is not constrained by these data. The bulk
D(FeO) = 0.85 they quote in Section 2.5 is for fertile upper-mantle
peridotite, not for any of these minerals.

## The `bulk_BSE` prescription

`planet.interior_chem.partition_coefficients = "bulk_BSE"` gives each cell the bulk D of
the full mineral assemblage of its Schaefer et al. (2024) layer. The model uses the following coefficients for a 1000 km magma ocean.

| Layer | D(Fe2+) | D(Fe3+) | D(Fe3+), Table 3 x mineral fractions |
|---|---|---|---|
| P >= 22 GPa | 0.45 | 0.83 | 0.71 |
| 18-22 GPa | 0.59 | 1.60 | 1.59 |
| 15-18 GPa | 0.42 | 1.14 | 1.14 |
| 2.5-15 GPa | 0.39 | 0.30 | 0.29 |
| P < 2.5 GPa | 0.97 | 0.76 | depends on the spinel temperature |

On the crystallisation sequence in the CSV, the largest absolute difference
in liquid Fe3+/FeT between `bulk_BSE` and run 570 is 0.00955.
The comparison covers one draw. It cannot establish the difference from the
ensemble mean or the effect of excluding draws that fail mass balance.

## Offset of the `mgsio3` prescription

Schaefer's layers also hold magnesiowuestite, majorite, ringwoodite,
wadsleyite, olivine, garnet and spinel. With the coefficients above on the
crystallisation sequence of run 570, the liquid Fe3+/FeT follows the shape
of that run (a fall, then a rise) but differs from it by:

| Pressure | Largest difference | Cause |
|---|---|---|
| >= 22 GPa | +0.0034 (drop 74 % of theirs) | the bulk D(Fe3+) in run 570 is 0.87, compared with 0.75 for bridgmanite in `mgsio3`. The layer in run 570 also contains 5 % magnesiowuestite |
| 15-22 GPa | +0.030 | wadsleyite, ringwoodite and majorite have D(Fe3+) = 1.2-1.6; here the pyroxenes already raise Fe3+/FeT, so the minimum moves from 15 to 22 GPa |
| 2.5-15 GPa | +0.042 | the rise is 2.3 times theirs and starts from a higher value |
| < 2.5 GPa | +0.041 at 2.34 GPa, +0.028 at the last step | the mineral model omits the spinel layer |

Final Fe3+/FeT: 0.122 here against 0.093 in their run. The agreement is
qualitative: the direction of change matches in the lower mantle and below
15 GPa, the transition-zone fall is missing, and the amplitudes differ by
up to a factor of about 2. This offset belongs to the mineralogy and the
choice of D(Fe2+), not to the bookkeeping, which the first test checks
with Schaefer's own coefficients. A coupled run compared with their results
carries this offset plus whatever the coupling adds.

## Re-derivation note

Schaefer equilibrates the solid formed in a step with the residual liquid.
For a species with partition coefficient D and a crystallised mass fraction
s of the magma ocean, the moles left in the liquid scale by
`(1 - s) / (1 - s + s D)`, and the tracker applies the same factor in each
cell, so on a one-cell replay the two agree to round-off. Taking up D times
the melt concentration before the step instead, a factor `1 - s D`, differs
by `s**2 D (1 - D) / (1 - s + s D)` per step; in run 570, where s grows from
0.008 to 0.16 as the magma ocean shrinks, that puts Fe3+/FeT off by up to
1.7e-3, and it goes negative for `s > 1 / D`.

## Where the replay data come from

The original file of 1000 draws for this replay is not public.
The Earth example `code/Earth/output.mat` in [version 1 of the archive](https://purl.stanford.edu/yg376bh0915/version/1)
contains 10 draws. It cannot supply index 570.
The separate file `outputs/Earth/1000 km/Fe30_10.mat` contains 1000 draws but does not reproduce the sequence in the CSV.

Use the committed CSV to check the mass balance and the liquid iron fraction at each step.

```console
pytest tests/interior_chem/test_redox.py::test_crystallisation_step_replays_the_schaefer_2024_run
```

The generator `tests/interior_chem/fixtures/make_schaefer2024_replay.py` requires the original input.
It rejects a draw if the relative mass balance error exceeds 1e-9 at any step.

[^cite-schaefer2024]: L. Schaefer, K. Pahlevan, L. T. Elkins-Tanton, *[Ferric Iron Evolution During Crystallization of the Earth and Mars](https://doi.org/10.1029/2023JE008262)*, Journal of Geophysical Research: Planets, 129, e2023JE008262, 2024. [SciX](https://scixplorer.org/abs/2024JGRE..12908262S/abstract).
[^cite-schaefer2025]: L. Schaefer, L. Elkins-Tanton, *[Ferric iron evolution in magma ocean models](https://doi.org/10.25740/yg376bh0915)*, Stanford Digital Repository, 2025.
[^cite-hirschmann2022]: M. M. Hirschmann, *[Magma oceans, iron and chromium redox, and the origin of comparatively oxidized planetary mantles](https://doi.org/10.1016/j.gca.2022.04.005)*, Geochimica et Cosmochimica Acta, 328, 221-241, 2022. [SciX](https://scixplorer.org/abs/2022GeCoA.328..221H/abstract).
[^cite-hirschmann2021]: M. M. Hirschmann, *[Iron-wüstite revisited: A revised calibration accounting for variable stoichiometry and the effects of pressure](https://doi.org/10.1016/j.gca.2021.08.039)*, Geochimica et Cosmochimica Acta, 313, 74-84, 2021. [SciX](https://scixplorer.org/abs/2021GeCoA.313...74H/abstract).
[^cite-oneill2002]: H. St. C. O'Neill, S. M. Eggins, *[The effect of melt composition on trace element partitioning: an experimental investigation of the activity coefficients of FeO, NiO, CoO, MoO$_2$ and MoO$_3$ in silicate melts](https://doi.org/10.1016/S0009-2541(01)00414-4)*, Chemical Geology, 186, 151-181, 2002. [SciX](https://scixplorer.org/abs/2002ChGeo.186..151O/abstract).
[^cite-boujibar2016]: A. Boujibar, N. Bolfan-Casanova, D. Andrault, M. A. Bouhifd, N. Trcera, *[Incorporation of Fe2+ and Fe3+ in bridgmanite during magma ocean crystallization](https://doi.org/10.2138/am-2016-5561)*, American Mineralogist, 101, 1560-1570, 2016. [SciX](https://scixplorer.org/abs/2016AmMin.101.1560B/abstract).
[^cite-huang2023]: R. Huang, T. Boffa Ballaran, C. A. McCammon, D. J. Frost, *[The composition and redox state of hydrous partial melts generated at the top of the lower mantle](https://doi.org/10.1016/j.epsl.2023.118447)*, Earth and Planetary Science Letters, 624, 118447, 2023. [SciX](https://scixplorer.org/abs/2023E%26PSL.62418447H/abstract).
[^cite-kuwahara2023]: H. Kuwahara, R. Nakada, *[Partitioning of Fe2+ and Fe3+ between bridgmanite and silicate melt: Implications for redox evolution of the Earth's mantle](https://doi.org/10.1016/j.epsl.2023.118197)*, Earth and Planetary Science Letters, 615, 118197, 2023. [SciX](https://scixplorer.org/abs/2023E%26PSL.61518197K/abstract).
[^cite-mallmann2009]: G. Mallmann, H. St. C. O'Neill, *[The Crystal/Melt Partitioning of V during Mantle Melting as a Function of Oxygen Fugacity Compared with some other Elements (Al, P, Ca, Sc, Ti, Cr, Fe, Ga, Y, Zr and Nb)](https://doi.org/10.1093/petrology/egp053)*, Journal of Petrology, 50, 1765-1794, 2009. [SciX](https://scixplorer.org/abs/2009JPet...50.1765M/abstract).
