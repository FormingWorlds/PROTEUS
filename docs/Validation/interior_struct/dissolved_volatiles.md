# Validation: the surface gravity with dissolved volatiles

## What this page checks

This page checks the size and the sign of one known limit: the surface gravity that a dry structure gives when the mantle melt holds dissolved volatiles. A dry structure is the dummy structure, the SPIDER structure, or Zalmoxis with `interior_struct.zalmoxis.dry_mantle = true`. It solves the radius $R_\mathrm{int}$ and the mass $M_\mathrm{int}$ of the interior without the dissolved volatiles. The formulas are derived in [The gravity with dissolved volatiles](../../Explanations/model.md#the-gravity-with-dissolved-volatiles).

If the sign were wrong, a correction would make the surface pressure worse instead of better.

## Source under test

`warn_dry_gravity` in `src/proteus/interior_struct/common.py`, which logs a warning when the dissolved volatiles are more than 0.4 % of $M_\mathrm{int}$. The main loop in `src/proteus/proteus.py` calls it after each outgassing step until the first warning. It changes no value. The 2 cases with a plot check the numbers behind the warning: the size of the error, and the density of dissolved water. [Other tests](#other-tests) check the warning itself.

## The error of the dry gravity follows the first-order law

**Why this check exists.** Dissolved volatiles add mass, which raises the gravity, and volume, which lowers it. The warning quotes 2 factors for the net effect of dissolved water. They come from a first-order law, which must be close to the exact values at the 0.4 % of the warning.

**What it tests.** The test takes a planet of mean density $\rho_m$ and adds water of density $\rho_d$ and mass $x M$, with $x$ from $10^{-5}$ to $10^{-1}$. It compares the exact gravity and surface pressure of this planet, relative to the dry planet, with the law $\delta g/g = x\,(1 - 2\rho_m/3\rho_d)$ and $\delta P/P = x\,(1 - 4\rho_m/3\rho_d)$.

**How we know the right answer.** The volumes of the 2 parts add up, so the exact radius is known: $R^3 = R_\mathrm{dry}^3\,(1 + x\,\rho_m/\rho_d)$. The gravity and the pressure follow from the shell theorem. A correct first-order law leaves an error that falls as $x^2$.

**Why it matters.** The gravity sets the surface pressure, and with it how much gas the melt dissolves and how fast the surface cools.

![Excess of the dry gravity and of the dry surface pressure over the wet values against the dissolved share](../../assets/validation/interior_struct_dry_gravity_error.svg#only-light){ width="90%" }
![Excess of the dry gravity and of the dry surface pressure over the wet values against the dissolved share](../../assets/validation/interior_struct_dry_gravity_error_dark.svg#only-dark){ width="90%" }

**How to read the plot.** The x-axis is the dissolved mass over the dry interior mass. The y-axis is how far the dry value lies above the wet value, in percent of the wet value. Lines are the exact values and circles the first-order law, for a molten Zalmoxis planet of 1 Earth mass on the PALEOS tables [v1.3.0](https://doi.org/10.5281/zenodo.22776069) ($\rho_m$ = 4070 and $\rho_d$ = 1600 kg m$^{-3}$) and the planet of `input/dummy.toml` (5688 and 1816 kg m$^{-3}$). The dotted line is the 0.4 % at which the warning starts, where the pressure is 1.0 % (Zalmoxis) and 1.3 % (dummy) too high. At a share of 10 % the law gives a gravity error 1.2 times the exact one.

**Known limit.** The atmosphere mass is the same in both planets. In a run with CALLIOPE or atmodeller the solubility laws see the new pressure and change that mass. The added load does not compress the mantle further in this law.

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

**Known limit.** The whole mantle sets the sign. The first case therefore takes 1 density per planet: the dissolved mass over the volume that it adds, for water spread evenly by mass over the mantle profile of a run. With the equation of Karki et al., and the temperature held at 4000 K where the mantle is hotter than their fit, this gives 1622 to 1720 kg m$^{-3}$ for Zalmoxis planets with $1.6\times10^{20}$ to $5\times10^{22}$ kg of H, and 1816 kg m$^{-3}$ for the dummy planet. The plot takes 1600 kg m$^{-3}$ for the Zalmoxis planet. No test repeats this average. The test has no data for N2, S or H2 in silicate melt.

??? info "Test details"
    - Reference: Karki et al. (2021), Table 2; Solomatova & Caracas (2021), tables at 3000 and 4000 K.
    - Tolerance: 12 % of the Solomatova & Caracas value between the 2 sources for water at each pressure.
    - Test id: `tests/interior_struct/test_dry_gravity.py::test_two_sources_agree_on_the_density_of_dissolved_water`
    - Command: `pytest tests/interior_struct/test_dry_gravity.py`

## Other tests

| Test | What it checks |
|---|---|
| `tests/interior_struct/test_common.py::test_a_dry_structure_warns_above_0_4_percent_of_dissolved_volatiles` | no warning at 0.39 %, a warning at 0.41 % that names the share and the factors; the row stays as it was |
| `tests/interior_struct/test_common.py::test_the_dry_gravity_warning_starts_above_its_threshold_and_counts_the_sealed_melt` | no warning at exactly 0.4 %, and the volatiles under a sealed lid count |
| `tests/interior_struct/test_common.py::test_a_wet_zalmoxis_mantle_does_not_warn` | a wet Zalmoxis mantle gives no warning |
| `tests/test_proteus.py::test_the_dry_gravity_warning_is_checked_until_it_is_logged_once` | the main loop warns on the step that crosses the limit, and once only |

[^cite-karki2021]: B. B. Karki, D. B. Ghosh, S. Karato, *[Behavior and properties of water in silicate melts under deep mantle conditions](https://doi.org/10.1038/s41598-021-90124-7)*, Scientific Reports, 11, 10588, 2021. [SciX](https://scixplorer.org/abs/2021NatSR..1110588K/abstract).
[^cite-solomatova2021]: N. V. Solomatova, R. Caracas, *[Buoyancy and structure of volatile-rich silicate melts](https://doi.org/10.1029/2020JB021045)*, Journal of Geophysical Research: Solid Earth, 126, e2020JB021045, 2021. [SciX](https://scixplorer.org/abs/2021JGRB..12621045S/abstract).
