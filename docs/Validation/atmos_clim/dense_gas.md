# Light in dense gas

## What this page checks

This page checks how AGNI, the atmosphere model, treats light in dense gas with the options `dense_scattering` and `refraction` ([what they do](../../Explanations/model.md#scattering-and-refraction-in-dense-gas)). Dense gas scatters another amount of light per kilogram than thin gas, often much less, and its refractive index is larger than 1. We compare the code with published equations of state, a simulation of molecules, and exact solutions for light in gas. If this part is wrong, the heat loss `F_atm` of a deep atmosphere and its cooling time are wrong. Each case says why it exists, what it tests, how we know the answer and why it matters. Its "Test details" box holds the reference, the tolerance and the command.

## Source under test
`light_factors` and `volume_structure` in the AGNI module `fluid` (`src/phys/fluid.jl`), used by `radtrans!` in `src/energy/radtrans.jl`, with the options `agni.dense_scattering` and `agni.refraction` that `init_agni_atmos` in `src/proteus/atmos_clim/agni.py` hands over

## Tests

The tests in `tests/integration/test_slow_agni_dense_gas.py` run the real AGNI and SOCRATES with the default spectral file (Proudspire, 64 bands).

| Test | Reference | What it checks |
|---|---|---|
| `test_dense_nitrogen_and_carbon_dioxide_follow_their_equations_of_state` | Reference equations of state | $S(0)$ of N$_2$ within 5 % and of CO$_2$ within 10 % |
| `test_hot_nitrogen_follows_its_second_virial_coefficient` | Interaction of 2 N$_2$ molecules | The first correction to the ideal gas law at 1,500 to 3,000 K, within 4 cm$^3$ mol$^{-1}$ |
| `test_hot_and_deep_gas_stays_near_other_descriptions` | Other equations of state and a molecular simulation | $S(0)$ of 4 gases to 100,000 bar, within 10 % |
| `test_gas_colder_than_the_floor_has_a_known_miss` | The same references at 500 to 650 K | The size of the known error for cold gas |
| `test_the_density_law_is_stable_for_each_gas` | Definition of $S(0)$ | Density rises with pressure in 300 states drawn from the 16 gases, 200 to 6,000 K, to 250,000 bar |
| `test_at_1_bar_dense_gas_changes_nothing` | The same column without the options | Each band flux at 1 bar within 0.5 % |
| `test_dense_nitrogen_lets_more_light_through` | Exact solution of the two-stream equations | Light through N$_2$ from 10 to 10,000 bar, within 1 % |
| `test_the_second_gas_array_acts_in_each_layer` | The same exact solution | A factor set by hand in each layer, within 1 % |
| `test_starlight_follows_the_two_stream_solution_in_dense_nitrogen` | Exact solution with a direct beam | Starlight at the ground below 10,000 bar of N$_2$, within 1 % |
| `test_a_solved_atmosphere_loses_more_heat_with_the_options` | The same atmosphere without the options | The solver finds a balance with both options, and gas without values stops the run |
| `test_the_heat_flow_through_thick_gas_grows_with_the_index` | Diffusion of light in thick gas | The heat flow grows by the squared refractive index |
| `test_a_new_atmosphere_repeats_the_dense_gas_fluxes_in_all_bits` | The first atmosphere | A run that resumes gets the same fluxes |

## Density of nitrogen and carbon dioxide

**Why this check exists.** The scattering of dense gas follows from its structure factor $S(0) = k_\mathrm{B} T (\partial n/\partial p)_T$, with $n$ the number of molecules per m$^3$. A law with molecules that are too large or too small gives a wrong $S(0)$, and the deep gas then lets through too much or too little light.

**What it tests.** The test compares $S(0)$ in AGNI with published values: 48 states of N$_2$ at 700, 800, 900 and 1,000 K up to 21,900 bar, and 60 states of CO$_2$ at 700 to 1,100 K up to 8,000 bar. Over this range $S(0)$ falls from 1 to about 0.03 for N$_2$ and 0.06 for CO$_2$.

**How we know the right answer.** The references are the equations of state of Span et al. (2000)[^cite-span2000] for N$_2$ and of Span & Wagner (1996)[^cite-span1996] for CO$_2$. They follow laboratory measurements of the density and the speed of sound. We take the values from the program CoolProp and store them in `tests/validation/data/dense_gas/reference.csv`. The constants of AGNI are fits that used these equations, so this case shows the quality of the fit. The next case uses data that the fit did not use.

**Why it matters.** $S(0)$ sets how much ultraviolet and visible light the deep gas sends back to a magma ocean.

![Structure factor of N2 and CO2 against pressure at 700, 1000 and 2000 K, with reference values](../../assets/validation/atmos_clim_dense_gas_structure_factor.svg#only-light){ width="90%" }
![Structure factor of N2 and CO2 against pressure at 700, 1000 and 2000 K, with reference values](../../assets/validation/atmos_clim_dense_gas_structure_factor_dark.svg#only-dark){ width="90%" }

**How to read the plot.** The x-axis is the pressure in bar and the y-axis the structure factor $S(0)$, both on log scales. The left panel is N$_2$, the right panel CO$_2$. Colours are temperatures. Lines are AGNI, circles every second reference value at 700 and 1,000 K. A solid line covers the range of the reference, a dashed line lies beyond it. The test asserts all reference values, and the circles lie on the lines.

??? info "Test details"
    - Reference: Span et al. (2000) for N$_2$ and Span & Wagner (1996) for CO$_2$, from CoolProp 8.2.0.
    - Tolerance: relative 5 % (N$_2$) and 10 % (CO$_2$). The largest differences are 4.4 % and 4.7 %.
    - Test id: `tests/integration/test_slow_agni_dense_gas.py::test_dense_nitrogen_and_carbon_dioxide_follow_their_equations_of_state`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest tests/integration/test_slow_agni_dense_gas.py::test_dense_nitrogen_and_carbon_dioxide_follow_their_equations_of_state --validation-plots`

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

At 600 K the equation itself stays within 10 % for CO; only the limit of 700 K causes the larger difference.

**Known limit: steam near its critical point.** Just above 700 K steam is still close to its critical point (647 K and 221 bar), where its density changes strongly from place to place. At 700 K and 300 bar the reference equation of water (Wagner & Pruss 2002, from CoolProp)[^cite-wagner2002] gives $S(0) = 4.9$ and AGNI 2.2. At 1,000 K the difference is 4 % or less at 1,000 and 3,000 bar.

??? info "Test details"
    - Reference: Hellmann et al. (2026), Eq. 15 and Table 2; Belonoshko & Saxena (1992), Eqs. 3 and 4; Zhang & Duan (2009), Eqs. 8 to 11; simulations with the interaction on p. 5678 of Zaug et al. (2013), where repeated runs differ by at most 3.8 %.
    - Tolerance: 4 cm$^3$ mol$^{-1}$ for $B$, where the differences are -3.6 to -1.0; relative 10 % for $S(0)$, where the differences are -9.1 to +5.4 %. Cold gas: -7 to +2 % for CO$_2$ at 550 to 650 K, -14 to -4 % at 500 K, and +8 to +26 % for CO.
    - Test ids: `test_hot_nitrogen_follows_its_second_virial_coefficient`, `test_hot_and_deep_gas_stays_near_other_descriptions` and `test_gas_colder_than_the_floor_has_a_known_miss` in `tests/integration/test_slow_agni_dense_gas.py`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest -m reference_pinned tests/integration/test_slow_agni_dense_gas.py --validation-plots`

## Light from thin to dense nitrogen

**Why this check exists.** A correct factor has no effect if AGNI does not use it for the light, or uses it in the wrong layer.

**What it tests.** A black ground at 3500 K lies below N$_2$ of 10 to 10,000 bar, all at 3500 K. Below 290 nm N$_2$ only scatters. The test compares the share of the light of the ground that leaves the gas, with and without the 2 options, in 4 bands.

A second test uses the same solution. It sets the factors 0.25 and 0.75 in alternate layers by hand and reads each factor back: across a layer the upward light grows with the optical depth of this layer. A third test sends starlight of 300 to 500 nm down through 10,000 bar of N$_2$ and compares the share that reaches a black ground.

A fourth test needs no solution. At 1 bar it runs N$_2$, CO and steam with CO$_2$ with and without the options. Each band flux changes by less than 0.5 % or 1e-5 W m$^{-2}$, the round-off of the smallest fluxes.

**How we know the right answer.** For a gas that only scatters, the two-stream equations have the exact solution $F_\mathrm{top} / F_\mathrm{ground} = 1 / (1 + 0.83\,\tau)$. The optical depth $\tau$ sums the scattering coefficient times the mass of each layer. In dense gas we multiply each layer by the factor $f$. For heat radiation we also divide it by the squared refractive index $n_\mathrm{r}^2$. The test calculates both with its own solution of the density equation. It uses the gas constants of AGNI, so this case does not test these constants.

For starlight with the cosine $c$ of the zenith angle the exact share is $[1 - (1 - e^{-\tau/c})(1/2 - 3c/4)] / (1 + 3\tau/4)$. The factors 3/4 and 1/2 belong to the 2-stream scheme PIFM80 that AGNI uses for starlight.

**Why it matters.** This share decides how much light of a hot ground leaves a deep atmosphere.

![Share of the light of the ground that leaves nitrogen against ground pressure, with and without the dense gas options](../../assets/validation/atmos_clim_dense_gas_pressure.svg#only-light){ width="80%" }
![Share of the light of the ground that leaves nitrogen against ground pressure, with and without the dense gas options](../../assets/validation/atmos_clim_dense_gas_pressure_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the pressure at the ground in bar and the y-axis the share of the light between 264 and 290 nm that leaves, both on log scales. Lines are the exact solution, marks AGNI. "Dilute" is the result without the 2 options, "Dense" the result with both. The lines meet at low pressure. At 10,000 bar 1.7 times more light leaves with the 2 options.

??? info "Test details"
    - Reference: exact solution of the two-stream equations, with the diffusivity 1.66 of the Elsasser scheme for heat radiation and PIFM80 for starlight.
    - Tolerance: relative 1 % for each band and column.
    - Test ids: `test_dense_nitrogen_lets_more_light_through`, `test_the_second_gas_array_acts_in_each_layer`, `test_starlight_follows_the_two_stream_solution_in_dense_nitrogen` and `test_at_1_bar_dense_gas_changes_nothing` in `tests/integration/test_slow_agni_dense_gas.py`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest tests/integration/test_slow_agni_dense_gas.py -k "lets_more_light or second_gas_array or starlight or at_1_bar" --validation-plots`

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

## The density law is stable and a resumed run repeats its fluxes

**Why this check exists.** A density that falls with pressure has no meaning. A resumed run with other factors would change its heat loss.

**What it tests.** One test draws 300 states of the 16 gases from 200 to 6,000 K and 1 Pa to 250,000 bar. In each, the density rises with pressure and $S(0)$ is above 0. Another test builds an atmosphere of CO and CO$_2$ twice and compares the factors and the fluxes.

**How we know the right answer.** $S(0)$ is by definition $k_\mathrm{B} T$ times the derivative of the density, with 700 K for colder gas. The same atmosphere must give the same result.

**Why it matters.** Every layer of a run uses this law.

No plot: both checks are identities of the code.

??? info "Test details"
    - Reference: the definition of $S(0)$, and the first atmosphere.
    - Tolerance: relative 2e-5 for $S(0)$, equal in all bits for the fluxes.
    - Test ids: `test_the_density_law_is_stable_for_each_gas` and `test_a_new_atmosphere_repeats_the_dense_gas_fluxes_in_all_bits` in `tests/integration/test_slow_agni_dense_gas.py`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest tests/integration/test_slow_agni_dense_gas.py -k "density_law_is_stable or new_atmosphere_repeats"`

## What remains uncertain

With both options the heat loss still has an uncertainty of about 20 percent. This is an estimate, not a test: we changed each input of the law in columns of 2 planets, one with much N$_2$ and one with much CO. The doubts in the density law, in $f$ and in $n_\mathrm{r}^2 - 1$ (10 % each) and in the effect of the neighbours on the absorption together change the heat loss by 9 to 10 %. Pairs of molecules (below) come on top. A planet with CO gas has more if CO breaks up into CO$_2$ and carbon at depth.

- No measurement gives $S(0)$ of any gas at 2,000 K and more than 10,000 bar.
- Pairs of close molecules also scatter light. AGNI does not include this. A simple upper estimate lowers the heat loss by 5 % in the planet with N$_2$ and by 18 % in the planet with CO.
- With `refraction` the exchange of heat between a layer and the light is too weak, except in gas that is thick to light or that only scatters. The exact form changes the heat loss of 4 deep atmospheres by 0.3 % or less in another radiation code. Two partial tests in AGNI gave 0.4 and 1.1 %.
- Starlight keeps the full mass of each layer. For starlight that is only scattered and never absorbed this is wrong where $n_\mathrm{r}^2$ is above 1: AGNI then lets too little of it through. We looked at 6 atmospheres of hot rocky planets, with 700 to 105,000 bar of mostly CO or N$_2$. At the depth where 1 % of the starlight is left, $n_\mathrm{r}^2$ is between 1.02 and 1.30.
- In a mixture AGNI adds the volumes of the pure gases.
- Almost pure S$_2$ has no value in this law above about 9,000 bar at 700 K, 18,300 bar at 1,500 K, 32,700 bar at 3,000 K and 49,700 bar at 5,000 K, because its refractive index then comes close to a singularity of the equation. A run with such gas stops. All other gases have values to 300,000 bar.

[^cite-span2000]: R. Span, E. W. Lemmon, R. T. Jacobsen, W. Wagner, A. Yokozeki, *[A Reference Equation of State for the Thermodynamic Properties of Nitrogen for Temperatures from 63.151 to 1000 K and Pressures to 2200 MPa](https://doi.org/10.1063/1.1349047)*, Journal of Physical and Chemical Reference Data, 29, 1361-1433, 2000.
[^cite-span1996]: R. Span, W. Wagner, *[A New Equation of State for Carbon Dioxide Covering the Fluid Region from the Triple-Point Temperature to 1100 K at Pressures up to 800 MPa](https://doi.org/10.1063/1.555991)*, Journal of Physical and Chemical Reference Data, 25, 1509-1596, 1996.
[^cite-wagner2002]: W. Wagner, A. Pruß, *[The IAPWS Formulation 1995 for the Thermodynamic Properties of Ordinary Water Substance for General and Scientific Use](https://doi.org/10.1063/1.1461829)*, Journal of Physical and Chemical Reference Data, 31, 387-535, 2002.
[^cite-hellmann2026]: R. Hellmann, G. Garberoglio, A. H. Harvey, *[Recommended Second Virial Coefficients for Nitrogen and Oxygen](https://arxiv.org/abs/2607.24634)*, arXiv:2607.24634, 2026.
[^cite-belonoshko1992]: A. B. Belonoshko, S. K. Saxena, *[A unified equation of state for fluids of C-H-O-N-S-Ar composition and their mixtures up to very high temperatures and pressures](https://doi.org/10.1016/0016-7037(92)90157-E)*, Geochimica et Cosmochimica Acta, 56, 3611-3626, 1992.
[^cite-zhang2009]: C. Zhang, Z. Duan, *[A model for C-O-H fluid in the Earth's mantle](https://doi.org/10.1016/j.gca.2009.01.021)*, Geochimica et Cosmochimica Acta, 73, 2089-2102, 2009. [SciX](https://scixplorer.org/abs/2009GeCoA..73.2089Z/abstract).
[^cite-zaug2013]: J. M. Zaug, J. A. Carter, S. Bastea, M. R. Armstrong, J. C. Crowhurst, L. E. Fried, *[Experimental Measurement of Speeds of Sound in Dense Supercritical Carbon Monoxide and Development of a High-Pressure, High-Temperature Equation of State](https://doi.org/10.1021/jp401510m)*, The Journal of Physical Chemistry B, 117, 5675-5682, 2013.
[^cite-kowalski2004]: P. M. Kowalski, D. Saumon, *[Radiative Transfer in the Refractive Atmospheres of Very Cool White Dwarfs](https://doi.org/10.1086/386280)*, The Astrophysical Journal, 607, 970-981, 2004.
