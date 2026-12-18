# Validation: the surface gravity with dissolved volatiles

## What this page checks

This page checks the size and the sign of one known limit: the surface gravity that a dry structure gives when the mantle melt holds dissolved volatiles. A dry structure is the dummy structure, the SPIDER structure, or Zalmoxis with `interior_struct.zalmoxis.dry_mantle = true`. It solves the radius $R_\mathrm{int}$ and the mass $M_\mathrm{int}$ of the interior without the dissolved volatiles. The formulas are derived in [The gravity with dissolved volatiles](../../Explanations/model.md#the-gravity-with-dissolved-volatiles).

If the sign were wrong, a correction would make the surface pressure worse instead of better.

## Source under test

`warn_dry_gravity` in `src/proteus/interior_struct/common.py`, which logs a warning once per run when the dissolved volatiles are more than 0.4 % of $M_\mathrm{int}$. It changes no value.

## The error of the dry gravity follows the first-order law

**Why this check exists.** Dissolved volatiles add mass, which raises the gravity, and volume, which lowers it. The warning quotes 2 factors for the net effect of dissolved water. They come from a first-order law, which must hold up to the shares that occur in a run.

**What it tests.** The test takes a planet of mean density $\rho_m$ and adds water of density $\rho_d$ and mass $x M$, with $x$ from $10^{-5}$ to $10^{-1}$. It compares the exact gravity and surface pressure of this planet with the law $\delta g/g = x\,(1 - 2\rho_m/3\rho_d)$ and $\delta P/P = x\,(1 - 4\rho_m/3\rho_d)$.

**How we know the right answer.** The volumes of the 2 parts add up, so the exact radius is known: $R^3 = R_\mathrm{dry}^3\,(1 + x\,\rho_m/\rho_d)$. The gravity and the pressure follow from the shell theorem. A correct first-order law leaves an error that falls as $x^2$.

**Why it matters.** The gravity sets the surface pressure, and with it how much gas the melt dissolves and how fast the surface cools.

![Excess of the dry gravity and of the dry surface pressure over the wet values against the dissolved share](../../assets/validation/interior_struct_dry_gravity_error.svg#only-light){ width="90%" }
![Excess of the dry gravity and of the dry surface pressure over the wet values against the dissolved share](../../assets/validation/interior_struct_dry_gravity_error_dark.svg#only-dark){ width="90%" }

**How to read the plot.** The x-axis is the dissolved mass over the dry interior mass. The y-axis is how far the dry value lies above the wet value. Lines are the exact values and circles the first-order law, for a molten Zalmoxis planet of 1 Earth mass on the PALEOS tables [v1.3.0](https://doi.org/10.5281/zenodo.22776069) ($\rho_m$ = 4070 and $\rho_d$ = 1600 kg m$^{-3}$) and the planet of `input/dummy.toml` (5688 and 1816 kg m$^{-3}$). The dotted line is the 0.4 % at which the warning starts, where the pressure is about 1 % too high.

**Known limit.** The atmosphere mass is the same in both planets. In a run the solubility laws see the new pressure and change that mass. The added load does not compress the mantle further in this law.

??? info "Test details"
    - Reference: the exact 2-density sphere.
    - Tolerance: the error of the law falls with $x$ at a slope of 2 ± 0.1 on log axes, for $x \le 10^{-2}$; the factors are 0.65 to 1.15 for the gravity and 2.0 to 3.3 for the pressure.
    - Test id: `tests/interior_struct/test_dry_gravity.py::test_dissolved_water_lowers_the_gravity_by_the_first_order_law`
    - Command: `pytest tests/interior_struct/test_dry_gravity.py`

## Two sources agree on the density of dissolved water

**Why this check exists.** The sign depends on the density of the dissolved volatile. Below $2\rho_m/3$ a solute lowers the gravity, above it raises the gravity.

**What it tests.** The test compares the density of water in silicate melt from 2 publications at 10 to 120 GPa and at 3000 and 4000 K.

**How we know the right answer.** Karki et al. (2021)[^cite-karki2021] give an equation of state for the partial molar volume of water in silicate melt (Table 2, and the thermal pressure on p. 4). Solomatova & Caracas (2021)[^cite-solomatova2021] publish tables of the partial molar volumes of H2O and CO2 in pyrolite melt ([data](https://doi.org/10.5281/zenodo.4334000)). Both come from first-principles molecular dynamics, by different groups.

**Why it matters.** A water density 2 times too low would turn a gravity that is too high into one that is right.

![Density of dissolved H2O and CO2 against pressure at 3000 and 4000 K](../../assets/validation/interior_struct_dissolved_density.svg#only-light){ width="90%" }
![Density of dissolved H2O and CO2 against pressure at 3000 and 4000 K](../../assets/validation/interior_struct_dissolved_density_dark.svg#only-dark){ width="90%" }

**How to read the plot.** Circles and squares are the tables of Solomatova & Caracas (S&C), triangles the equation of Karki et al. The horizontal lines are $2\rho_m/3$ of the 2 planets. A solute below the line lowers the gravity. The 2 sources for water differ by at most 12 %. Water is below the line of the dummy planet at every pressure, and below the line of the Zalmoxis planet up to about 80 GPa.

**Known limit.** The whole mantle sets the sign. Averaged by mass over the mantle, water has a density of about 1600 kg m$^{-3}$ in the Zalmoxis planet, well below the line. The test has no data for N2, S or H2 in silicate melt.

??? info "Test details"
    - Reference: Karki et al. (2021), Table 2; Solomatova & Caracas (2021), tables at 3000 and 4000 K.
    - Tolerance: 12 % between the 2 sources for water at each pressure.
    - Test id: `tests/interior_struct/test_dry_gravity.py::test_two_sources_agree_on_the_density_of_dissolved_water`
    - Command: `pytest tests/interior_struct/test_dry_gravity.py`

## Other tests

| Test | What it checks |
|---|---|
| `tests/interior_struct/test_common.py::test_a_dry_structure_warns_above_0_4_percent_of_dissolved_volatiles` | the warning starts at 0.4 % and leaves the row as it was |
| `tests/interior_struct/test_common.py::test_a_wet_zalmoxis_mantle_does_not_warn` | a wet Zalmoxis mantle gives no warning |

[^cite-karki2021]: B. B. Karki, D. B. Ghosh, S. Karato, *[Behavior and properties of water in silicate melts under deep mantle conditions](https://doi.org/10.1038/s41598-021-90124-7)*, Scientific Reports, 11, 10588, 2021. [SciX](https://scixplorer.org/abs/2021NatSR..1110588K/abstract).
[^cite-solomatova2021]: N. V. Solomatova, R. Caracas, *[Buoyancy and structure of volatile-rich silicate melts](https://doi.org/10.1029/2020JB021045)*, Journal of Geophysical Research: Solid Earth, 126, e2020JB021045, 2021. [SciX](https://scixplorer.org/abs/2021JGRB..12621045S/abstract).
