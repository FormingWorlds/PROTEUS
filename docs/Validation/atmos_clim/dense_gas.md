# Light in dense gas

## What this page checks

This page checks how AGNI, the atmosphere model, treats light in dense gas with the options `dense_scattering` and `refraction` ([what they do](../../Explanations/model.md#scattering-and-refraction-in-dense-gas)). Dense gas scatters a different amount of light per kilogram than thin gas, often much less, and its refractive index is larger than 1. We compare the code with published equations of state, a simulation of molecules, exact solutions for light in gas, and another program. If this part is wrong, the heat loss `F_atm` of a deep atmosphere and its cooling time are wrong. Each case says why it exists, what it tests, how we know the answer and why it matters. Its "Test details" box holds the reference, the tolerance and the command.

## Source under test
`light_factors` and `volume_structure` in the AGNI module `fluid` (`src/phys/fluid.jl`), used by `radtrans!` in `src/energy/radtrans.jl`, with the options `agni.dense_scattering` and `agni.refraction` that `init_agni_atmos` in `src/proteus/atmos_clim/agni.py` hands over

## Tests

The tests in `tests/integration/test_slow_agni_dense_gas.py` run the real AGNI and SOCRATES with the default spectral file (Proudspire, 64 bands). $S(0)$, the structure factor, says how large the changes of density in a gas are, relative to a dilute gas.

| Test | Reference | What it checks |
|---|---|---|
| `test_dense_nitrogen_and_carbon_dioxide_follow_their_equations_of_state` | Reference equations of state | $S(0)$ of N$_2$ within 5 % and of CO$_2$ within 10 % |
| `test_hot_nitrogen_follows_its_second_virial_coefficient` | Interaction of 2 N$_2$ molecules | The first correction to the ideal gas law at 1,500 to 3,000 K, within 4 cm$^3$ mol$^{-1}$ |
| `test_hot_and_deep_gas_stays_near_other_descriptions` | Other equations of state and a molecular simulation | $S(0)$ of 4 gases to 100,000 bar, within 10 % |
| `test_gas_colder_than_the_floor_has_a_known_miss` | The same references at 500 to 650 K | The size of the known error for cold gas |
| `test_steam_near_its_critical_point_has_a_known_miss` | Reference equation of state of water | $S(0)$ of steam at 700 to 1,200 K |
| `test_the_density_law_is_stable_for_each_gas` | Definition of $S(0)$ | Density rises with pressure in 300 states drawn from the 16 gases, 200 to 6,000 K, to 250,000 bar |
| `test_at_1_bar_dense_gas_changes_nothing` | The same column without the options | Each band flux at 1 bar within 0.5 % |
| `test_dense_nitrogen_lets_more_light_through` | Exact solution of the two-stream equations | Light through N$_2$ from 10 to 10,000 bar, within 1 % |
| `test_the_second_gas_array_acts_in_each_layer` | The same exact solution | SOCRATES uses a factor that the test sets for each layer, within 1 % |
| `test_starlight_follows_the_two_stream_solution_in_dense_nitrogen` | Exact solution with a direct beam, without the refractive index | Starlight at the ground below 10,000 bar of N$_2$, within 1 % |
| `test_a_solved_atmosphere_loses_more_heat_with_the_options` | The same atmosphere without the options | The solver finds a balance with both options, and gas without values stops the run |
| `test_the_heat_flow_through_thick_gas_grows_with_the_index` | Diffusion of light in thick gas | The heat flow grows by the squared refractive index |
| `test_heat_loss_agrees_with_the_second_program` | A second program | Heat loss of whole atmospheres of N$_2$ and CO with the options, relative to the one without them, to 15 % |
| `test_a_new_atmosphere_repeats_the_dense_gas_fluxes_in_all_bits` | The first atmosphere | An atmosphere that is built again gets the same fluxes |

## Density of nitrogen and carbon dioxide

**Why this check exists.** The scattering of dense gas follows from its structure factor $S(0) = k_\mathrm{B} T (\partial n/\partial p)_T$, where $k_\mathrm{B}$ is the Boltzmann constant, $T$ the temperature, $p$ the pressure and $n$ the number of molecules per m$^3$. A law with molecules that are too large or too small gives a wrong $S(0)$, and the deep gas then lets through too much or too little light.

**What it tests.** The test compares $S(0)$ in AGNI with published values: 48 states of N$_2$ at 700, 800, 900 and 1,000 K up to 21,900 bar, and 60 states of CO$_2$ at 700 to 1,100 K up to 8,000 bar. Over this range $S(0)$ falls from 1 to about 0.03 for N$_2$ and 0.06 for CO$_2$.

**How we know the right answer.** The references are the equations of state of Span et al. (2000)[^cite-span2000] for N$_2$ and of Span & Wagner (1996)[^cite-span1996] for CO$_2$. They follow laboratory measurements of the density and the speed of sound. We take the values from the program CoolProp and store them in `tests/validation/data/dense_gas/reference.csv`. The constants of AGNI are fits that used these equations, so this case shows the quality of the fit. The next case also uses 2 sets of data that the fit did not use: a simulation of molecules, and values from the forces between 2 N$_2$ molecules.

**Why it matters.** $S(0)$ sets how much ultraviolet and visible light the deep gas sends back to a magma ocean.

![Structure factor of N2 and CO2 against pressure at 700, 1000 and 2000 K, with reference values](../../assets/validation/atmos_clim_dense_gas_structure_factor.svg#only-light){ width="90%" }
![Structure factor of N2 and CO2 against pressure at 700, 1000 and 2000 K, with reference values](../../assets/validation/atmos_clim_dense_gas_structure_factor_dark.svg#only-dark){ width="90%" }

**How to read the plot.** The x-axis is the pressure in bar and the y-axis the structure factor $S(0)$, both on log scales. The left panel is N$_2$, the right panel CO$_2$. Colours are temperatures. Lines are AGNI, circles every second reference value at 700 and 1,000 K. A solid line covers the range of the reference, a dashed line lies beyond it. The test asserts all reference values, and the circles lie on the lines.

??? info "Test details"
    - Reference: Span et al. (2000) for N$_2$ and Span & Wagner (1996) for CO$_2$, from CoolProp 8.2.0.
    - Tolerance: relative 5 % (N$_2$) and 10 % (CO$_2$). The largest differences are 4.4 % and 4.7 %.
    - Test id: `tests/integration/test_slow_agni_dense_gas.py::test_dense_nitrogen_and_carbon_dioxide_follow_their_equations_of_state`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest tests/integration/test_slow_agni_dense_gas.py::test_dense_nitrogen_and_carbon_dioxide_follow_their_equations_of_state --validation-plots`
    - Last compared: 1 January 2027.

## Hot and deep gas

**Why this check exists.** The deep gas above a magma ocean has 1,500 to 3,500 K and up to 100,000 bar and more. No measurement of $S(0)$ covers this range, so AGNI extends its law there. This case is a guard against a wrong extension. It is not evidence that the law is right at depth.

**What it tests.** A first test looks at N$_2$ from 1,500 to 3,000 K at low pressure. The second virial coefficient $B$ is the first correction to the ideal gas law: the volume per mole is $RT/p + B$. The test compares $B$ in AGNI with 4 published values. A second test compares $S(0)$ of N$_2$, CO, CO$_2$ and H$_2$O at 2,500 K and 10,000 to 100,000 bar, and of CO at 1,000 to 2,500 K and 1,000 to 100,000 bar.

**How we know the right answer.** Hellmann et al. (2026)[^cite-hellmann2026] calculate $B$ from the forces between 2 N$_2$ molecules. For deep gas we use the equations of state of Belonoshko & Saxena (1992)[^cite-belonoshko1992] for N$_2$ and CO, and of Zhang & Duan (2009)[^cite-zhang2009] for CO$_2$ and H$_2$O. The fit of AGNI used these equations too. For CO we also simulated 500 molecules with the interaction of Zaug et al. (2013)[^cite-zaug2013], which follows from the speed of sound in dense CO. The fit did not use the simulation or the values of $B$.

**Why it matters.** Most of the heat of a deep atmosphere crosses gas in this range.

![Difference between the structure factor in AGNI and in the references against pressure, for N2, CO, CO2 and H2O](../../assets/validation/atmos_clim_dense_gas_misses.svg#only-light){ width="80%" }
![Difference between the structure factor in AGNI and in the references against pressure, for N2, CO, CO2 and H2O](../../assets/validation/atmos_clim_dense_gas_misses_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the pressure in bar on a log scale and the y-axis the difference between AGNI and the reference in %. Filled marks are gas at 700 K and above, which must lie in the shaded band of 10 %. The CO$_2$ marks also show the states of the first case, which its test asserts. Open marks are colder gas, for which AGNI uses its values at 700 K.

**Known limit: gas colder than 700 K.** Colder gas takes the values at 700 K. For CO $S(0)$ is then too high, and for CO$_2$ at 600 K and below it is too low. The law is not meant for gas below 700 K deeper than about 1,000 bar.

| Gas | Temperature (K) | Pressure (bar) | Difference in $S(0)$ | Within 10 % |
|---|---:|---:|---:|---|
| CO | 600 | 1,000 to 80,000 | +8.8 to +25.5 % | 1 of 9 states |
| CO$_2$ | 650 | 50 to 300 | +0.9 to +1.9 % | 4 of 4 |
| CO$_2$ | 600 | 50 to 300 | -1.8 to -0.4 % | 4 of 4 |
| CO$_2$ | 550 | 50 to 300 | -6.5 to -2.2 % | 4 of 4 |
| CO$_2$ | 500 | 50 to 300 | -13.8 to -4.9 % | 2 of 4 |

The density law, taken at 600 K in place of 700 K, stays within 10 % for CO. So the limit of 700 K causes the larger difference.

??? info "Test details"
    - Reference: Hellmann et al. (2026), Eq. 15 and Table 2; Belonoshko & Saxena (1992), Eqs. 3 and 4; Zhang & Duan (2009), Eqs. 8 to 11; simulations with the interaction on p. 5678 of Zaug et al. (2013), where repeated runs differ by at most 3.8 %.
    - Tolerance: 4 cm$^3$ mol$^{-1}$ for $B$, where the differences are -3.6 to -1.0; relative 10 % for $S(0)$, where the differences are -9.1 to +5.4 %. Cold gas: -7 to +2 % for CO$_2$ at 550 to 650 K, -14 to -4 % at 500 K, and +8 to +26 % for CO.
    - Test ids: `test_hot_nitrogen_follows_its_second_virial_coefficient`, `test_hot_and_deep_gas_stays_near_other_descriptions` and `test_gas_colder_than_the_floor_has_a_known_miss` in `tests/integration/test_slow_agni_dense_gas.py`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest tests/integration/test_slow_agni_dense_gas.py -k "virial or deep_gas or colder" --validation-plots`
    - Last compared: 1 January 2027.

## Steam near its critical point

**Why this check exists.** Steam just above 700 K is still close to its critical point (647 K and 221 bar). There its density changes strongly from place to place. The law could miss these changes.

**What it tests.** The test compares $S(0)$ of steam in AGNI with the reference at 700, 750, 800, 900, 1,000 and 1,200 K, each at 11 pressures from 100 to 8,000 bar.

**How we know the right answer.** The reference is the equation of state of water of Wagner & Pruß (2002)[^cite-wagner2002], taken from CoolProp.

**Why it matters.** A planet with much water can have such an atmosphere. Near the critical point steam of 300 bar scatters more light than AGNI calculates, and steam of 500 bar less.

**Known limit.** $S(0)$ has a peak where the gas is easiest to compress. At 700 K AGNI puts this peak at a pressure that is too high: 450 bar in place of 350 bar. So AGNI gives too little scattering below about 400 bar and too much above it. The error gets smaller as the steam gets hotter.

| Steam at | Largest difference below 0 | Largest difference above 0 |
|---|---:|---:|
| 700 K | -59 % (350 bar) | +148 % (450 bar) |
| 750 K | -29 % (400 bar) | +25 % (600 bar) |
| 800 K | -15 % (400 bar) | +10 % (8,000 bar) |
| 900 to 1,200 K | -4 % | +7 % |

**Effect on the heat loss.** It is small, because so much gas lies above these layers. We took fixed temperatures with 650 to 800 K at 400 bar and gave steam the values of the reference in place of the law. In pure steam, in N$_2$ and in SO$_2$ with 15 % steam, and in 2 mixtures with more steam, the net heat flow at the top changes by 0.02 W m$^{-2}$ or less, and at any level by less than 0.1 W m$^{-2}$.

![Structure factor of steam against pressure at 700 to 1000 K, with reference values](../../assets/validation/atmos_clim_dense_gas_steam.svg#only-light){ width="80%" }
![Structure factor of steam against pressure at 700 to 1000 K, with reference values](../../assets/validation/atmos_clim_dense_gas_steam_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the pressure in bar and the y-axis the structure factor $S(0)$, both on log scales. Colours are temperatures. Lines are AGNI, circles the reference. A perfect law would run through all circles. At 700 K the peak of the line lies to the right of the peak of the circles. At 1,000 K the line runs through the circles. The plot leaves out 900 and 1,200 K, which the test also checks.

??? info "Test details"
    - Reference: Wagner & Pruß (2002), from CoolProp 8.2.0.
    - Tolerance: 7 % at 900 to 1,200 K. Below 900 K the largest difference on each side is the one in the table, to 0.5 percentage points.
    - Test id: `tests/integration/test_slow_agni_dense_gas.py::test_steam_near_its_critical_point_has_a_known_miss`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest tests/integration/test_slow_agni_dense_gas.py::test_steam_near_its_critical_point_has_a_known_miss --validation-plots`
    - Last compared: 1 January 2027.

## Light from thin to dense nitrogen

**Why this check exists.** A correct factor has no effect if AGNI does not use it for the light of the ground.

**What it tests.** A black ground at 3500 K lies below N$_2$ with 10 to 10,000 bar at the ground, all at 3500 K. Below 290 nm N$_2$ only scatters. The test compares the share of the light of the ground that leaves the gas, with and without the 2 options, in 4 bands.

**How we know the right answer.** For a gas that only scatters, the two-stream equations have the exact solution $F_\mathrm{top} / F_\mathrm{ground} = 1 / (1 + 0.83\,\tau)$, where $F_\mathrm{ground}$ and $F_\mathrm{top}$ are the upward light at the ground and at the top. The optical depth $\tau$ says how strongly the column scatters. It sums the scattering coefficient times the mass of each layer. In dense gas we multiply each layer by the [scattering factor](../../Explanations/model.md#the-scattering-factor-of-dense-gas) $f$. For heat radiation we also divide it by the squared refractive index $n_\mathrm{r}^2$. The test calculates both with its own solution of the density equation. It uses the gas constants of AGNI, so this case does not test these constants.

**Why it matters.** This share decides how much light of a hot ground leaves a deep atmosphere.

![Share of the light of the ground that leaves nitrogen against ground pressure, with and without the dense gas options](../../assets/validation/atmos_clim_dense_gas_pressure.svg#only-light){ width="80%" }
![Share of the light of the ground that leaves nitrogen against ground pressure, with and without the dense gas options](../../assets/validation/atmos_clim_dense_gas_pressure_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the pressure at the ground in bar and the y-axis the share of the light between 264 and 290 nm that leaves, both on log scales. Lines are the exact solution, marks AGNI. "Dilute" is the result without the 2 options, "Dense" the result with both. The lines meet at low pressure. At 10,000 bar 1.7 times more light leaves with the 2 options.

??? info "Test details"
    - Reference: exact solution of the two-stream equations, with the diffusivity 1.66 of the Elsasser scheme.
    - Tolerance: relative 1 % for each band and column. The options change the share by less than 2 % at 10 bar, and by a factor of 1.6 to 1.8 at 10,000 bar.
    - Test id: `tests/integration/test_slow_agni_dense_gas.py::test_dense_nitrogen_lets_more_light_through`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest tests/integration/test_slow_agni_dense_gas.py::test_dense_nitrogen_lets_more_light_through --validation-plots`
    - Last compared: 1 January 2027.

## Starlight in dense nitrogen

**Why this check exists.** AGNI treats starlight with another scheme than heat radiation, and without the refractive index. If starlight lost the scattering factor, or got the division by $n_\mathrm{r}^2$, the wrong amount would reach the ground.

**What it tests.** Starlight of 300 to 500 nm goes down through 10,000 bar of N$_2$ to a black ground. N$_2$ only scatters this light. The star stands overhead and at 70 degrees from the zenith. The test compares the share that reaches the ground, with and without the 2 options. With them, more light must get through.

**How we know the right answer.** For starlight with the cosine $c$ of the zenith angle, the equations that AGNI solves have the exact share $[1 - (1 - e^{-\tau/c})(1/2 - 3c/4)] / (1 + 3\tau/4)$. The optical depth $\tau$ holds the scattering factor $f$, but not $n_\mathrm{r}^2$. The test calculates $f$ with its own solution of the density equation. The factors 3/4 and 1/2 belong to the two-stream scheme PIFM80 that AGNI uses for starlight. So this case shows that AGNI solves its own equations. It does not show that these equations hold for starlight that is never absorbed: such light would need $n_\mathrm{r}^2$ too ([known limits](#what-remains-uncertain)).

**Why it matters.** This share decides how much starlight reaches the ground below a deep atmosphere.

![Share of the starlight that reaches the ground below nitrogen against wavelength, with and without the dense gas options](../../assets/validation/atmos_clim_dense_gas_starlight.svg#only-light){ width="80%" }
![Share of the starlight that reaches the ground below nitrogen against wavelength, with and without the dense gas options](../../assets/validation/atmos_clim_dense_gas_starlight_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the wavelength in nm, and each circle is 1 band of AGNI. The y-axis is the share of the starlight that reaches the ground, on a log scale. Lines are the exact solution, circles AGNI. "Dilute" is the result without the 2 options, "Dense" the result with both. The angle is the one between the star and the zenith. The circles must lie on the lines.

??? info "Test details"
    - Reference: exact solution of the two-stream equations (PIFM80) without the refractive index.
    - Tolerance: relative 1 % for each band. The share with the options is more than 1.5 times the share without them.
    - Test id: `tests/integration/test_slow_agni_dense_gas.py::test_starlight_follows_the_two_stream_solution_in_dense_nitrogen`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest tests/integration/test_slow_agni_dense_gas.py::test_starlight_follows_the_two_stream_solution_in_dense_nitrogen --validation-plots`
    - Last compared: 1 January 2027.

## Heat flow through thick gas

**Why this check exists.** The refractive index must act on the light that the gas itself emits, not only on the light of the ground.

**What it tests.** Steam with 30 % CO$_2$ and 10,000 bar at the ground cools with height from 3000 K. The test compares the heat flow of the light with and without `refraction`, at each level deeper than 1,000 bar.

**How we know the right answer.** In gas that is thick at all wavelengths, light diffuses from hot to cold gas. The heat flow is then inversely proportional to the optical depth between 2 levels, and refraction divides this depth by $n_\mathrm{r}^2$. So the heat flow at a level grows by the $n_\mathrm{r}^2$ of the layers beside it.

**Why it matters.** With the same temperatures, a deep atmosphere loses more heat, and the planet cools faster.

![Ratio of the heat flow with and without refraction against pressure, with the squared refractive index](../../assets/validation/atmos_clim_dense_gas_refraction.svg#only-light){ width="80%" }
![Ratio of the heat flow with and without refraction against pressure, with the squared refractive index](../../assets/validation/atmos_clim_dense_gas_refraction_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the pressure in bar on a log scale and the y-axis the ratio of the heat flow with refraction to the one without it. The line is $n_\mathrm{r}^2$ of each layer. Each circle is a level between 2 layers, and the test asserts that it lies between their values within 0.5 %.

??? info "Test details"
    - Reference: diffusion of light in thick gas, Kowalski & Saumon (2004)[^cite-kowalski2004].
    - Tolerance: between the squared refractive indices of the 2 layers, plus or minus 0.5 %.
    - Test id: `tests/integration/test_slow_agni_dense_gas.py::test_the_heat_flow_through_thick_gas_grows_with_the_index`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest tests/integration/test_slow_agni_dense_gas.py::test_the_heat_flow_through_thick_gas_grows_with_the_index --validation-plots`
    - Last compared: 1 January 2027.

## Heat loss of 2 whole atmospheres against another program

**Why this check exists.** The cases above test the parts one by one. This one tests what they give together: the heat loss of an atmosphere with the density law, the light and the convection in place.

**What it tests.** Two atmospheres have 50,000 bar of gas above a ground at 3000 K, one of pure N$_2$ and one of pure CO. No starlight falls on them. We calculated the heat loss of each one 3 times: without CO scattering, with the scattering of thin gas, and with both options. For N$_2$ the first 2 settings are the same, because the standard light scattering of AGNI already contains N$_2$.

**How we know the right answer.** A second program did the same calculation with its own density law, its own light transfer and its own solver. Both programs used the same pressures and the same file of absorption data. Each result was ready before the other one was seen. We compare how many times larger the heat loss is with both options than in the first row of the table. The limit was set to 15 % before the comparison.

**Why it matters.** This ratio says how much the scattering and the 2 options together change the cooling of a planet.

| Heat loss [kW m$^{-2}$] | N$_2$, AGNI | N$_2$, second program | CO, AGNI | CO, second program |
|---|---:|---:|---:|---:|
| Without the options, CO does not scatter | 146.6 | 155.2 | 1,452 | 1,531 |
| Without the options, CO scatters | 146.6 | 155.2 | 151.3 | 169.2 |
| With both options | 309.4 | 314.3 | 237.2 | 259.1 |
| With both options, divided by the first row | 2.110 | 2.025 | 0.1634 | 0.1692 |

The ratio of AGNI is 4.2 % larger for N$_2$ and 3.5 % smaller for CO.

**How to read the table.** N$_2$ scatters light in all 3 rows. With both options dense N$_2$ scatters less light back, and its refractive index raises the heat flow through thick layers, so the atmosphere loses 2.1 times the heat of the first row. CO scatters much light, so it loses about 10 times less heat as soon as the scattering of CO counts. The 2 options then raise the heat loss again, as in N$_2$. The last number of CO stays below 1, because its first row leaves out all scattering. The table does not show how much each option does alone.

![Heat loss of the 2 atmospheres with each setting, from AGNI and from the second program](../../assets/validation/atmos_clim_dense_gas_heat_loss.svg#only-light){ width="80%" }
![Heat loss of the 2 atmospheres with each setting, from AGNI and from the second program](../../assets/validation/atmos_clim_dense_gas_heat_loss_dark.svg#only-dark){ width="80%" }

**How to read the plot.** Each line of the plot is one atmosphere with one setting of the table. AGNI (circle) lies 2 to 11 % below the second program (square) in each line, while the 3 settings of CO lie up to a factor of 10 apart.

**Limits.**

- Both programs take the absorption from the same file, so an error in this file stays hidden.
- The second program follows the light in 12 directions, AGNI in 2. With 2 directions the second program gives 1 to 6 % less heat loss, and its ratios are 2.003 and 0.1625.
- No data reach the deepest layers. Of the 50 layers, the density of the second program is extrapolated in the lowest 8 in N$_2$ and in the lowest 17 in CO.

??? info "Test details"
    - Reference: a second program with its own density law, radiative transfer and solver.
    - Tolerance: 15 % for each heat loss and for the ratio in the last row, 0.5 % for the net heat flow at all levels. Without the options the heat loss must miss the value with both options by more than 30 %.
    - Test id: `tests/integration/test_slow_agni_dense_gas.py::test_heat_loss_agrees_with_the_second_program`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest tests/integration/test_slow_agni_dense_gas.py::test_heat_loss_agrees_with_the_second_program`
    - AGNI needs several starts and hours to solve such an atmosphere. So the test sets the temperatures that AGNI found and calculates the heat flow again. The flow must be the same at every level. The test repeats the heat losses of AGNI in the table to 0.2 % or better.
    - Setup: gravity 10 m s$^{-2}$, radius of the ground 10,000 km, albedo of the ground 0.1, 50 layers, Proudspire spectral file with 64 bands.
    - Last compared: 1 January 2027.

## Checks of the code

These checks look at how AGNI uses the law. They have no published reference and no plot.

### A factor in each layer

**Why this check exists.** AGNI hands the scattering factors to SOCRATES, the radiation code, in a second array of gas amounts. SOCRATES could ignore this array, or use an entry for another layer.

**What it tests.** After 1 call of AGNI the test fills the second array itself, with the factors 0.25 and 0.75 in alternate layers. It runs SOCRATES and reads the factor back in each layer with an optical depth above 0.01. It does not test in which layer AGNI puts its own factor.

**How we know the right answer.** The exact solution of [Light from thin to dense nitrogen](#light-from-thin-to-dense-nitrogen) also holds inside the gas: the upward light grows across a layer with the optical depth of this layer. So the growth across 1 layer gives its factor.

**Why it matters.** The factor changes with depth, so SOCRATES must use each value for its own layer.

??? info "Test details"
    - Reference: exact solution of the two-stream equations.
    - Tolerance: relative 1 %.
    - Test id: `tests/integration/test_slow_agni_dense_gas.py::test_the_second_gas_array_acts_in_each_layer`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest tests/integration/test_slow_agni_dense_gas.py::test_the_second_gas_array_acts_in_each_layer`
    - Last compared: 1 January 2027.

### Thin gas keeps its fluxes

**Why this check exists.** A run with a thin atmosphere must keep its results when the options are on.

**What it tests.** At 1 bar the test runs N$_2$, CO and steam with CO$_2$, with and without the options.

**How we know the right answer.** A gas at 1 bar is close to an ideal gas. So the column without the options is the reference.

**Why it matters.** The options stay on for a whole run, also after the planet has lost most of its gas.

??? info "Test details"
    - Reference: the same column without the options.
    - Tolerance: each band flux changes by less than 0.5 % or 1e-5 W m$^{-2}$, the round-off of the smallest fluxes.
    - Test id: `tests/integration/test_slow_agni_dense_gas.py::test_at_1_bar_dense_gas_changes_nothing`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest tests/integration/test_slow_agni_dense_gas.py::test_at_1_bar_dense_gas_changes_nothing`
    - Last compared: 1 January 2027.

### Heat loss of a solved deep atmosphere

**Why this check exists.** A run does not use fixed temperatures. AGNI looks for the temperatures at which the atmosphere loses as much heat as it gets, and it does this with the factors of the dense gas in place.

**What it tests.** AGNI solves N$_2$ with 5,000 bar above a ground at 2500 K, without convection, once with and once without the options. A second part runs pure S$_2$ with 100,000 bar at 1000 K, where the law gives no value.

**How we know the right answer.** In a solved atmosphere the net heat flow is the same at all heights. With the options N$_2$ scatters less light back, so the heat loss must be larger. AGNI gives 292 kW m$^{-2}$ without the options and 374 kW m$^{-2}$ with them, 28 % more. A state without a value must stop the run.

**Why it matters.** The heat loss sets how fast the planet cools.

??? info "Test details"
    - Reference: the same atmosphere without the options.
    - Tolerance: 1 % for the net flux at all heights. The 2 heat losses are within 2 % of the values above, and the solver finds each one in its first attempt.
    - Test id: `tests/integration/test_slow_agni_dense_gas.py::test_a_solved_atmosphere_loses_more_heat_with_the_options`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest tests/integration/test_slow_agni_dense_gas.py::test_a_solved_atmosphere_loses_more_heat_with_the_options`
    - Last compared: 1 January 2027.

### The density law is stable and a new atmosphere repeats its fluxes

**Why this check exists.** A density that falls with pressure has no meaning. A run that resumes builds its atmosphere again. With other factors it would then change its heat loss.

**What it tests.** One test draws 300 states of the 16 gases from 200 to 6,000 K and 1 Pa to 250,000 bar. In each, the density rises with pressure and $S(0)$ is above 0. Another test builds an atmosphere of CO and CO$_2$ twice, with the same temperatures, and compares the factors and the fluxes. It does not stop and resume a run.

**How we know the right answer.** $S(0)$ is by definition $k_\mathrm{B} T$ times the derivative of the density, with 700 K for colder gas. The same atmosphere must give the same result.

**Why it matters.** Every layer of a run uses this law.

??? info "Test details"
    - Reference: the definition of $S(0)$, and the first atmosphere.
    - Tolerance: relative 2e-5 for $S(0)$, equal in all bits for the fluxes.
    - Test ids: `test_the_density_law_is_stable_for_each_gas` and `test_a_new_atmosphere_repeats_the_dense_gas_fluxes_in_all_bits` in `tests/integration/test_slow_agni_dense_gas.py`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest tests/integration/test_slow_agni_dense_gas.py -k "density_law_is_stable or new_atmosphere_repeats"`
    - Last compared: 1 January 2027.

## What remains uncertain

With both options the heat loss still has an uncertainty of about 20 %. This is an estimate, not a test.

We used model atmospheres of 2 planets, one with much N$_2$ and one with much CO. We changed the density law, $f$ and $n_\mathrm{r}^2 - 1$ (10 % each), and the effect of the neighbours on the absorption. Together these changes move the heat loss by 9 to 10 %. The pairs of molecules in the first item below come on top.

- **Pairs of molecules.** Pairs of close molecules also scatter light. AGNI does not include this. A simple upper estimate lowers the heat loss by 5 % in the planet with N$_2$ and by 18 % in the planet with CO.
- **CO at depth.** A planet with CO gas has a larger uncertainty if CO breaks up into CO$_2$ and carbon at depth.
- **No data.** No measurement gives $S(0)$ of any gas at 2,000 K and more than 10,000 bar.
- **Refraction.** With `refraction` the exchange of heat between a layer and the light is too weak, except in gas that is thick to light or that only scatters. In another radiation code, the exact form of this exchange changes the heat loss of 4 deep atmospheres by 0.3 % or less. Two tests in AGNI that include a part of it gave 0.4 and 1.1 %.
- **Starlight that is only scattered.** Starlight keeps the full mass of each layer. For starlight that is never absorbed this is wrong where $n_\mathrm{r}^2$ is above 1: AGNI then lets too little of it through. We looked at 6 atmospheres of hot rocky planets, with 700 to 105,000 bar of mostly CO or N$_2$. At the depth where 1 % of the starlight is left, $n_\mathrm{r}^2$ is between 1.02 and 1.30.
- **Slanted starlight.** The beam of the star bends towards the vertical in dense gas. AGNI keeps its direction. With the default angle of 48 degrees the way of the beam through a layer is then too long by 1 % where $n_\mathrm{r}^2$ is 1.02, and by 13 % where it is 1.30. With the bending, about 1.0 to 1.7 % of the beam would be left where AGNI has 1 % left. This estimate uses 1 value of $n_\mathrm{r}^2$ for the whole way of the beam, the largest one.
- **Mixtures.** In a mixture AGNI adds the volumes of the pure gases.
- **Steam alone.** When steam is the only gas and some of it condenses, AGNI finds no valid composition for those layers: with one of the 2 options the run stops there with the message `failure (no values for dense gas)`, and without them AGNI calculates a wrong heat loss without this message.
- **Sulphur vapour.** Pure S$_2$ has no value in this law above about 9,000 bar at 700 K, 18,300 bar at 1,500 K, 32,700 bar at 3,000 K and 49,700 bar at 5,000 K, because its refractive index then comes close to a singularity of the equation. A run with such gas stops. Mixtures with S$_2$ reach this limit at higher pressures: at 1,500 K, N$_2$ has no value with more than 50 % S$_2$ at 100,000 bar, and with more than 32 % at 300,000 bar. All other gases have values to 300,000 bar.

[^cite-span2000]: R. Span, E. W. Lemmon, R. T. Jacobsen, W. Wagner, A. Yokozeki, *[A Reference Equation of State for the Thermodynamic Properties of Nitrogen for Temperatures from 63.151 to 1000 K and Pressures to 2200 MPa](https://doi.org/10.1063/1.1349047)*, Journal of Physical and Chemical Reference Data, 29, 1361-1433, 2000. [SciX](https://scixplorer.org/abs/2000JPCRD..29.1361S/abstract).
[^cite-span1996]: R. Span, W. Wagner, *[A New Equation of State for Carbon Dioxide Covering the Fluid Region from the Triple-Point Temperature to 1100 K at Pressures up to 800 MPa](https://doi.org/10.1063/1.555991)*, Journal of Physical and Chemical Reference Data, 25, 1509-1596, 1996. [SciX](https://scixplorer.org/abs/1996JPCRD..25.1509S/abstract).
[^cite-wagner2002]: W. Wagner, A. Pruß, *[The IAPWS Formulation 1995 for the Thermodynamic Properties of Ordinary Water Substance for General and Scientific Use](https://doi.org/10.1063/1.1461829)*, Journal of Physical and Chemical Reference Data, 31, 387-535, 2002. [SciX](https://scixplorer.org/abs/2002JPCRD..31..387W/abstract).
[^cite-hellmann2026]: R. Hellmann, G. Garberoglio, A. H. Harvey, *[Recommended Second Virial Coefficients for Nitrogen and Oxygen](https://doi.org/10.48550/arXiv.2607.24634)*, arXiv:2607.24634, 2026.
[^cite-belonoshko1992]: A. B. Belonoshko, S. K. Saxena, *[A unified equation of state for fluids of C-H-O-N-S-Ar composition and their mixtures up to very high temperatures and pressures](https://doi.org/10.1016/0016-7037(92)90157-E)*, Geochimica et Cosmochimica Acta, 56, 3611-3626, 1992. [SciX](https://scixplorer.org/abs/1992GeCoA..56.3611B/abstract).
[^cite-zhang2009]: C. Zhang, Z. Duan, *[A model for C-O-H fluid in the Earth's mantle](https://doi.org/10.1016/j.gca.2009.01.021)*, Geochimica et Cosmochimica Acta, 73, 2089-2102, 2009. [SciX](https://scixplorer.org/abs/2009GeCoA..73.2089Z/abstract).
[^cite-zaug2013]: J. M. Zaug, J. A. Carter, S. Bastea, M. R. Armstrong, J. C. Crowhurst, L. E. Fried, *[Experimental Measurement of Speeds of Sound in Dense Supercritical Carbon Monoxide and Development of a High-Pressure, High-Temperature Equation of State](https://doi.org/10.1021/jp401510m)*, The Journal of Physical Chemistry B, 117, 5675-5682, 2013. [SciX](https://scixplorer.org/abs/2013JPCB..117.5675Z/abstract).
[^cite-kowalski2004]: P. M. Kowalski, D. Saumon, *[Radiative Transfer in the Refractive Atmospheres of Very Cool White Dwarfs](https://doi.org/10.1086/386280)*, The Astrophysical Journal, 607, 970-981, 2004. [SciX](https://scixplorer.org/abs/2004ApJ...607..970K/abstract).
