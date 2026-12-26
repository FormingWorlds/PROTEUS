# Validation: the surface gravity with dissolved volatiles

## What this page checks

This page checks the size and the sign of one known limit: the surface gravity that a dry structure gives when the mantle melt holds dissolved volatiles. A dry structure is the dummy structure, the SPIDER structure, or Zalmoxis with `interior_struct.zalmoxis.dry_mantle = true`. It solves the radius $R_\mathrm{int}$ and the mass $M_\mathrm{int}$ of the interior without the dissolved volatiles. The formulas are derived in [The gravity with dissolved volatiles](../../Explanations/model.md#the-gravity-with-dissolved-volatiles).

If the sign were wrong, a correction would make the surface pressure worse instead of better.

## Source under test

`warn_dry_gravity` in `src/proteus/interior_struct/common.py`, which logs a warning when the dissolved volatiles are more than 0.4 % of $M_\mathrm{int}$. The main loop in `src/proteus/proteus.py` calls it after each outgassing step until the first warning. It changes no value. The warning gives the dissolved mass, its share and the direction of the error, and links to the formulas. The 2 cases with a plot check the numbers behind it: the size of the error, and the density of dissolved water. [Other tests](#other-tests) check the warning itself.

## The error of the dry gravity follows the first-order law

**Why this check exists.** Dissolved volatiles add mass, which raises the gravity, and volume, which lowers it. The [model page](../../Explanations/model.md#the-gravity-with-dissolved-volatiles) gives the net effect of dissolved water as 2 factors times the dissolved share. They come from a first-order law, which must be close to the exact values at the 0.4 % of the warning.

**What it tests.** The test takes a planet of mean density $\rho_m$ and adds water of density $\rho_d$ and mass $x M$, with $x$ from $10^{-5}$ to $10^{-1}$. It compares the exact gravity and surface pressure of this planet, relative to the dry planet, with the law $\delta g/g = x\,(1 - 2\rho_m/3\rho_d)$ and $\delta P/P = x\,(1 - 4\rho_m/3\rho_d)$.

**How we know the right answer.** The volumes of the 2 parts add up, so the exact radius is known: $R^3 = R_\mathrm{dry}^3\,(1 + x\,\rho_m/\rho_d)$. The gravity and the pressure follow from the shell theorem. A correct first-order law leaves an error that falls as $x^2$.

**Why it matters.** The gravity sets the surface pressure, and with it how much gas the melt dissolves and how fast the surface cools.

![Excess of the dry gravity and of the dry surface pressure over the wet values against the dissolved share](../../assets/validation/interior_struct_dry_gravity_error.svg#only-light){ width="90%" }
![Excess of the dry gravity and of the dry surface pressure over the wet values against the dissolved share](../../assets/validation/interior_struct_dry_gravity_error_dark.svg#only-dark){ width="90%" }

**How to read the plot.** The x-axis is the dissolved mass over the dry interior mass. The y-axis is how far the dry value lies above the wet value, in percent of the wet value. Lines are the exact values and circles the first-order law, for a molten Zalmoxis planet of 1 Earth mass on the PALEOS tables [v1.3.0](https://doi.org/10.5281/zenodo.22776069) ($\rho_m$ = 4070 and $\rho_d$ = 1600 kg m$^{-3}$) and the planet of `input/dummy.toml` (5688 and 1816 kg m$^{-3}$). The dotted line is the 0.4 % at which the warning starts, where the pressure of both planets is about 1 % too high. At a share of 10 % the law gives a gravity error 1.2 times the exact one.

**Known limit.** The factors hold for small shares and for the densities of these 2 planets. At a share of 73 % the exact sphere with the dummy densities has a gravity that is too high by 0.38 times the share and a pressure that is too high by 2.5 times, instead of 1.1 and 3.2 times. The atmosphere mass is the same in both planets. In a run with CALLIOPE or atmodeller the solubility laws see the new pressure and change that mass. The added load does not compress the mantle further in this law.

??? info "Test details"
    - Reference: the exact 2-density sphere.
    - Tolerance: the error of the law falls with $x$ at a slope of 2 ± 0.1 on log axes, for $x \le 10^{-2}$; the gravity factor is 0.65 to 1.15; the pressure factor is 2.0 to 4.2, with the dissolved mass left out or added at the dry radius as in atmodeller; at the 0.4 % of the warning the pressure error is 0.9 to 1.7 %.
    - Test id: `tests/interior_struct/test_dry_gravity.py::test_dissolved_water_lowers_the_gravity_by_the_first_order_law`
    - Command: `pytest tests/interior_struct/test_dry_gravity.py`

## Two sources agree on the density of dissolved water

**Why this check exists.** The sign depends on the density of the dissolved volatile. For small shares, a solute with a density below $2\rho_m/3$ lowers the gravity, and a denser one raises it.

**What it tests.** The test compares the density of water in silicate melt from 2 publications at 10 to 120 GPa and at 3000 and 4000 K.

**How we know the right answer.** Karki et al. (2021)[^cite-karki2021] give an equation of state for the partial molar volume of water in silicate melt (Table 2, and the thermal pressure on p. 4). Solomatova & Caracas (2021)[^cite-solomatova2021] publish tables of the partial molar volumes of H2O and CO2 in pyrolite melt ([data](https://doi.org/10.5281/zenodo.4334000)). Both come from first-principles molecular dynamics, by different groups.

**Why it matters.** If dissolved water were 2 times as dense, the gravity error would almost vanish for the dummy planet, and the dry gravity of the Zalmoxis planet would be too low instead of too high.

![Density of dissolved H2O and CO2 against pressure at 3000 and 4000 K](../../assets/validation/interior_struct_dissolved_density.svg#only-light){ width="90%" }
![Density of dissolved H2O and CO2 against pressure at 3000 and 4000 K](../../assets/validation/interior_struct_dissolved_density_dark.svg#only-dark){ width="90%" }

**How to read the plot.** Circles and squares are the tables of Solomatova & Caracas (S&C), triangles the equation of Karki et al. The horizontal lines are $2\rho_m/3$ of the 2 planets. A solute below the line lowers the gravity. The 2 sources for water differ by at most 12 % of the Solomatova & Caracas value. Water is below the line of the dummy planet at every pressure of the plot, and below the line of the Zalmoxis planet up to the points at 80 GPa.

**Known limit.** The whole mantle sets the sign. The first case therefore takes 1 density per planet: the dissolved mass over the volume that it adds, for water spread evenly by mass over the mantle profile of a run. With the equation of Karki et al., and the temperature held at 4000 K where the mantle is hotter than their fit, this gives 1622 to 1720 kg m$^{-3}$ for Zalmoxis planets with $1.6\times10^{20}$ to $5\times10^{22}$ kg of H, and 1816 kg m$^{-3}$ for the dummy planet. The average takes 0.1 GPa for every lower pressure, because the equation has no solution at the surface pressure. It weights each node of the profile with $r^2\rho\,\Delta r$, where $\Delta r$ is the mean distance to its neighbours, or the full distance at the 2 end nodes. With the midpoint of each cell instead, the dummy planet gives 1869 kg m$^{-3}$, and its gravity factor is 1.03 instead of 1.09. No test repeats this average. The test has no data for N2, S or H2 in silicate melt.

**The density in the wet Zalmoxis structure.** With `dry_mantle = false` Zalmoxis does not use the equation of Karki et al.: it takes the density of pure water from the PALEOS table, which is lower than that of water in melt below about 10 GPa. In its wet solves the water adds the volume of a density of 1550 to 1610 kg m$^{-3}$, so the gravity factor is 0.71 to 0.73, against 0.60 to 0.65 with the 1622 to 1720 kg m$^{-3}$ above. The plot takes 1600 kg m$^{-3}$.

??? info "Test details"
    - Reference: Karki et al. (2021), Table 2; Solomatova & Caracas (2021), tables at 3000 and 4000 K.
    - Tolerance: 12 % of the Solomatova & Caracas value between the 2 sources for water at each pressure.
    - Test id: `tests/interior_struct/test_dry_gravity.py::test_two_sources_agree_on_the_density_of_dissolved_water`
    - Command: `pytest tests/interior_struct/test_dry_gravity.py`

## Other tests

| Test | What it checks |
|---|---|
| `tests/interior_struct/test_common.py::test_a_dry_structure_warns_above_0_4_percent_of_dissolved_volatiles` | no warning at 0.39 %, a warning at 0.41 % that names the share, the direction and the docs page; the row stays as it was |
| `tests/interior_struct/test_common.py::test_the_dry_gravity_warning_names_the_wet_option_only_where_it_loads` | the warning advises `dry_mantle = false` only for a mantle that loads with it (MgSiO$_3$) |
| `tests/interior_struct/test_common.py::test_the_dry_gravity_warning_starts_above_its_threshold_and_counts_the_sealed_melt` | no warning at exactly 0.4 %, and the volatiles under a sealed lid count once |
| `tests/interior_struct/test_common.py::test_each_volatile_element_counts_in_the_dry_gravity_warning` | each volatile element in the melt counts; the solid mantle and the atmosphere do not |
| `tests/interior_struct/test_common.py::test_a_wet_zalmoxis_mantle_does_not_warn` | a wet Zalmoxis mantle gives no warning |
| `tests/test_proteus.py::test_the_dry_gravity_warning_is_checked_until_it_is_logged_once` | the main loop warns on the step that crosses the limit, and once only |
| `tests/test_proteus.py::test_a_resumed_run_checks_the_dry_gravity_warning` | each start checks again, also on an object that logged the warning before |

[^cite-karki2021]: B. B. Karki, D. B. Ghosh, S. Karato, *[Behavior and properties of water in silicate melts under deep mantle conditions](https://doi.org/10.1038/s41598-021-90124-7)*, Scientific Reports, 11, 10588, 2021. [SciX](https://scixplorer.org/abs/2021NatSR..1110588K/abstract).
[^cite-solomatova2021]: N. V. Solomatova, R. Caracas, *[Buoyancy and structure of volatile-rich silicate melts](https://doi.org/10.1029/2020JB021045)*, Journal of Geophysical Research: Solid Earth, 126, e2020JB021045, 2021. [SciX](https://scixplorer.org/abs/2021JGRB..12621045S/abstract).
