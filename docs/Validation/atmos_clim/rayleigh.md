# Rayleigh scattering in AGNI

## What this page checks

[Rayleigh scattering](../../Explanations/model.md#scattering-of-ultraviolet-light) is the scattering of light by molecules, which sends part of the light of a magma ocean back to the surface. This page checks the scattering coefficients of AGNI, the atmosphere model, and their effect on the light. It covers the ultraviolet bands without starlight and, with `atmos_clim.agni.scatter_missing_gases = true`, CO, SO$_2$, H$_2$S, NH$_3$, S$_2$ and methane. If a wavelength band has the coefficient 0, the heat loss `F_atm` of a run can be far too large.

Validation means that we compare the code with an answer from another source: published refractive indices, laboratory measurements of molecules, the exact solution for a gas that only scatters, and Planck's law. Each case says why it exists, what it tests, how we know the answer and why it matters.

## Source under test
`fill_dark_bands`, `rayleigh_coefficients`, `mass_scattering` and `add_missing_gases` in `src/proteus/atmos_clim/rayleigh.py`, called by `init_agni_atmos` in `src/proteus/atmos_clim/agni.py`

## Tests

The tests in `tests/integration/test_slow_agni_rayleigh.py` use a PHOENIX spectrum with a first wavelength of 300 nm. In the 4 bands without starlight (200 to 290 nm) the weight is the Planck function at 5722 K, the temperature of the star. Band 5 (290 to 318 nm) keeps the weight of the star spectrum, which is zero below 300 nm. The examples use Proudspire, the default spectral file, with 64 bands unless stated otherwise.

| Test | Reference | What it checks |
|---|---|---|
| `test_agni_scatters_with_carbon_monoxide_and_sulfur_dioxide` | Our own band averages of the dispersion fits, and a methane measurement | The coefficients of 5 gases in all 64 bands to 0.1 %, and the methane correction |
| `test_each_extra_gas_follows_its_measured_refractivity` (in `tests/atmos_clim/test_rayleigh.py`) | Measured refractivities | The cross sections of CO, SO$_2$, H$_2$S, NH$_3$ and S$_2$ at 3 wavelengths each |
| `test_carbon_monoxide_and_sulfur_dioxide_scatter_as_measured` (in `tests/atmos_clim/test_rayleigh.py`) | Molecular polarisabilities and a CO measurement | The cross sections of CO, SO$_2$ and H$_2$S at 514.5 nm, and of CO at 532.2 nm |
| `test_stellar_and_planck_weights_follow_the_rayleigh_indices` (in `tests/atmos_clim/test_rayleigh.py`) | A methane measurement, and our own averages of the dispersion fits | The methane correction at 532 nm, and the weights of a band with and a band without starlight |
| `test_each_band_holds_the_average_of_the_published_scattering_law` | Refractive indices of water vapour, hydrogen, carbon dioxide and nitrogen | The coefficient of each band below 2 µm to 0.1 % |
| `test_a_scattering_gas_above_a_hot_ground_follows_the_two_stream_solution` | The exact solution of the two-stream equations | The share of the light of the ground that leaves a column of N$_2$, H$_2$ or CO, within 1 % |
| `test_the_star_light_at_the_planet_keeps_its_bits` | The same column with the coefficient 0 in the 4 bands without starlight | The star light and all other bands do not change by a single bit |
| `test_scattering_holds_back_the_ultraviolet_light_of_a_hot_ground` | The energy balance of the atmosphere and Planck's law | The heat loss of a hot planet with a dense atmosphere, with and without scattering below 290 nm |
| `test_an_old_cached_spectral_file_gives_the_same_coefficients` | A run without a cache | A spectral file from the cache gives the same coefficients |
| `test_the_dark_bands_of_each_spectral_file_hold_the_water_law` | Refractive index of water vapour | The coefficient of H$_2$O in each band without starlight, for files with 64 and 256 bands and for a file with H$_2$O as its only gas, to 0.1 % |

## Coefficients against the published laws

**Why this check exists.** A zero coefficient in a band without starlight lets thermal radiation pass through the gas without scattering. A wrong unit or a different gas order can also change the result.

**What it tests.** The test starts AGNI and reads the scattering coefficients $\kappa_\mathrm{sca}$ (the scattering cross-section per kilogram of gas) of 4 gases from the memory of SOCRATES. It compares each with our own band average of the published law, in the 24 bands that end below 2 µm (200 nm to 1.86 µm). An average needs a weight for each wavelength: the bands below 290 nm use the black-body weight, the others the spectrum of the star.

A second test repeats the check for H$_2$O in the bands without starlight of 3 spectral files: Proudspire with 64 and 256 bands, and Snowline with 64 bands. Snowline holds only H$_2$O, and SOCRATES stores the coefficients of a file with 1 gas in another array.

**How we know the right answer.** The test uses the refractive index $n$ at number density $N$ (m$^{-3}$). At wavelength $\lambda$ (m), SOCRATES approximates the scattering cross-section of a molecule (m$^2$) by

$$
\sigma = \frac{8\pi^3}{3} \frac{(n^2-1)^2}{N^2\lambda^4} F.
$$

The dimensionless King factor $F = (6 + 3\delta)/(6 - 7\delta)$ accounts for the dependence of the molecular response on direction. The depolarisation factor $\delta$ has the values of SOCRATES: 0.0221 (H$_2$), 0.0922 (CO$_2$), 0.0305 (N$_2$) and 0 (H$_2$O). We divide by the mass of one molecule and average the result over wavelength. The refractive indices follow the fits used by SOCRATES for each gas.

- Water vapour follows Ciddor (1996)[^cite-ciddor1996].
- Hydrogen follows Peck & Huang (1977)[^cite-peck1977].
- Carbon dioxide follows Bideau-Mehu et al. (1973)[^cite-bideaumehu1973].
- Nitrogen follows Peck & Khanna (1966)[^cite-peck1966].

Each fit covers a limited range of wavelengths. Outside it, SOCRATES keeps the refractive index of the nearest fitted wavelength, and our reference does the same. This applies to N$_2$ below 468 nm and to H$_2$O below 350 nm, so to all 4 bands without starlight. For these 2 gases the test shows that AGNI holds the value of SOCRATES there, not that the value is right. The fits, extended to 250 nm, give coefficients there that are 14 % (N$_2$) and 19 % (H$_2$O) larger.

**Why it matters.** The coefficient sets how much ultraviolet light of a hot ground returns to it.

![Scattering coefficient of H2, CO2, H2O and N2 per band against wavelength, with the published laws](../../assets/validation/atmos_clim_rayleigh_coefficients.svg#only-light){ width="80%" }
![Scattering coefficient of H2, CO2, H2O and N2 per band against wavelength, with the published laws](../../assets/validation/atmos_clim_rayleigh_coefficients_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the wavelength in nm and the y-axis the scattering coefficient in m$^2$ kg$^{-1}$, both on log scales. Each line is the published law at single wavelengths. Each mark is a band average from the memory of SOCRATES, drawn at the band centre. In the shaded range the star spectrum holds no light, and the filled marks use the black-body weight. The open marks use the spectrum of the star. The test compares a mark with the band average of the law, not with the line, so a correct mark can lie slightly off its line.

**Known limit.** The star spectrum starts at 300 nm, inside band 5 (290 to 318 nm), and AGNI keeps the SOCRATES value there. We compare it with an average that continues the spectrum from 300 to 290 nm as a black body, scaled to the mean flux of the first 4 nm. For this star the SOCRATES value is 4 to 5 % below that average, and the test asserts this range. The difference depends on the stellar spectrum.

??? info "Test details"
    - Reference: independent quadrature with the 4 refractive indices above.
    - Tolerance: relative 1e-3 in each band below 2 µm.
    - Needs: the Julia AGNI installation; the test skips unless `PROTEUS_CI_NIGHTLY=1` is set, as in the nightly workflow.
    - Test id: `tests/integration/test_slow_agni_rayleigh.py::test_each_band_holds_the_average_of_the_published_scattering_law`
    - Test id for the 3 spectral files, no plot: `tests/integration/test_slow_agni_rayleigh.py::test_the_dark_bands_of_each_spectral_file_hold_the_water_law`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest -m reference_pinned tests/integration/test_slow_agni_rayleigh.py --validation-plots`

## Carbon monoxide, sulphur dioxide and 3 more gases

**Why this check exists.** A gas can absorb light in some bands but have no scattering data in any band. With a scattering coefficient of 0, too much light escapes through the gaps between its absorption lines.

**What it tests.** The scattering cross section is the effective area of 1 molecule for scattering light. The scattering coefficient is this area per kilogram of gas. The case has 4 parts:

- **All 5 gases against the measured refractivity.** The refractivity is the refractive index minus 1. The cross sections are compared at 3 wavelengths per gas.
- **CO, SO$_2$ and H$_2$S against their polarisability.** The polarisability measures how strongly the electric field of light shifts the charge in a molecule. The comparison is at 514.5 nm.
- **CO and methane against direct measurements of the scattering.** CO is compared at 532.2 nm and methane at 532 nm.
- **The values that AGNI uses.** The test reads the coefficients from the memory of SOCRATES after AGNI took the spectral file from the cache. It checks all 64 bands for the [5 additional gases](../../Reference/api/atmos_clim_rayleigh.md#scattering-by-the-additional-gases) and the methane correction.

**How we know the right answer.** Each part has its own reference:

- **Refractivity.** Cuthbertson & Cuthbertson (1910a)[^cite-cuthbertson1910a], Cuthbertson & Cuthbertson (1910b)[^cite-cuthbertson1910b], Cuthbertson & Cuthbertson (1914)[^cite-cuthbertson1914] and Cuthbertson & Cuthbertson (1920)[^cite-cuthbertson1920] print the measured values beside each dispersion fit. The code uses the fits, so this part finds a wrong constant, but not an error of the laboratory. For S$_2$ and NH$_3$ we found no other measurement near visible wavelengths.
- **Polarisability.** Bogaard et al. (1978)[^cite-bogaard1978], Table 1, give the polarisabilities and the depolarisation ratios, which describe how the response of a molecule depends on its direction. They took many polarisabilities from refractive indices, so this comparison is only partly independent.
- **Direct measurements.** Sneep & Ubachs (2005)[^cite-sneep2005], Table 2, measured CO. He et al. (2021)[^cite-he2021], Table 2, measured methane. The test moves the methane value from 532 nm to the average of its band with the [methane refractive index](../../Reference/api/atmos_clim_rayleigh.md#scattering-by-the-additional-gases) and $\lambda^{-4}$.
- **Band averages.** The test calculates its own averages of the same dispersion fits, with the stellar spectrum as the weight. This part shows that AGNI holds the average of the law, not that the law is right.

**Why it matters.** These gases scatter both starlight and thermal radiation. In a thick CO atmosphere, a small change in the cross section can change the heat loss even if the absorption stays the same.

![Mass scattering coefficients and the CO measurement](../../assets/validation/atmos_clim_rayleigh_missing_gases.svg#only-light){ width="80%" }
![Mass scattering coefficients and the CO measurement](../../assets/validation/atmos_clim_rayleigh_missing_gases_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The horizontal axis is the wavelength in nm and the vertical axis the scattering coefficient in m$^2$ kg$^{-1}$, both on log scales. Each line is the dispersion law of 1 gas. The circles are band averages from the memory of SOCRATES, drawn for every second band up to 1100 nm. The test compares a circle with the average of the law over the band, so a correct circle can lie slightly off its line. The crosses are the CO and SO$_2$ values from the polarisabilities, and the square with its bar is the CO measurement with its uncertainty. The tests in the box below check these comparisons too, and the methane measurement, which the plot does not show.

**Known limit.**

- At 532.2 nm the CO result is 6.4 % above the measured value. It misses our target of 5 % but lies within the uncertainty of the measurement, 6.5 %.
- This difference matters for deep atmospheres of CO. In a separate calculation with 3 such atmospheres, a cross section that is 20 % larger lowered the heat loss by 9 to 11 %. Scaled to 6.4 %, this is about 3 to 4 % in the heat loss. No test covers this estimate.
- The S$_2$ fit is 0.1 to 0.2 % below its own measurements, so its cross section is 0.3 % low. S$_2$ is taken as isotropic (the same response in every direction). A shape like that of O$_2$ would give 10 % more scattering.
- The measurements lie between 480 and 690 nm. They do not test the ultraviolet and the infrared part of the law.

??? info "Test details"
    - Reference: measured refractivities, molecular polarisabilities at 514.5 nm, the CO and methane measurements, and the dispersion laws normalised at 500 nm.
    - Tolerance: 0.1 % for the measured refractivities (0.4 % for S$_2$), 5 % for the polarisabilities and methane, 0.1 % for the band averages. For CO at 532.2 nm the measured range is $(6.19 \pm 0.40) \times 10^{-27}$ cm$^2$.
    - Test ids: `tests/atmos_clim/test_rayleigh.py::test_each_extra_gas_follows_its_measured_refractivity`, `tests/atmos_clim/test_rayleigh.py::test_carbon_monoxide_and_sulfur_dioxide_scatter_as_measured`, `tests/atmos_clim/test_rayleigh.py::test_stellar_and_planck_weights_follow_the_rayleigh_indices`, `tests/integration/test_slow_agni_rayleigh.py::test_agni_scatters_with_carbon_monoxide_and_sulfur_dioxide`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest tests/atmos_clim/test_rayleigh.py tests/integration/test_slow_agni_rayleigh.py -k 'carbon_monoxide or measured_refractivity or stellar_and_planck' --validation-plots`

## Light of a hot ground through a scattering gas

**Why this check exists.** A correct coefficient has no effect if AGNI does not use it for the light that the ground emits.

**What it tests.** A black ground at 3500 K lies below a column of 1 gas, N$_2$, H$_2$ or CO, at 0.1, 1 or 10 bar. A second set of points at 0.02 bar covers optically thin H$_2$. The test needs a gas that only scatters below 290 nm. N$_2$ and H$_2$ do so, and their gas is at 3500 K. Hot CO also absorbs this light, so the CO is at 1000 K, with `agni.scatter_missing_gases = true`. The test compares the light at the top of the atmosphere, $F_\mathrm{top}$, with the light at the ground, $F_\mathrm{ground}$, in each of the 4 bands below 290 nm.

**How we know the right answer.** For a gas that only scatters, the net flux is the same at every height. The two-stream equations then have the exact solution $F_\mathrm{top} / F_\mathrm{ground} = 1 / (1 + 0.83\,\tau)$. Here $\tau$ is the scattering optical depth: the band average of the published law times the mass of gas above 1 m$^2$ of ground. The weight of this average is the Planck function at 5722 K (the star), not at the 3500 K of the ground. The factor 0.83 is half of 1.66, the diffusivity that SOCRATES uses for heat radiation.

**Why it matters.** This share decides how much ultraviolet light of a magma ocean becomes heat loss.

![Share of the light of the ground that leaves the atmosphere against the scattering optical depth](../../assets/validation/atmos_clim_rayleigh_column.svg#only-light){ width="80%" }
![Share of the light of the ground that leaves the atmosphere against the scattering optical depth](../../assets/validation/atmos_clim_rayleigh_column_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the scattering optical depth $\tau$ and the y-axis the share of the light of the ground that leaves the atmosphere, both on log scales. The line is the exact solution. Each mark is 1 band of 1 column: circles for N$_2$, squares for H$_2$ and triangles for CO. With the coefficient 0 all marks would lie at 1.

??? info "Test details"
    - Reference: exact solution of the two-stream equations for a gas that only scatters, with the diffusivity 1.66 of the Elsasser scheme (`ip_elsasser` in SOCRATES).
    - Tolerance: relative 1 % for each band and column; the light of the ground follows Planck's law within 0.2 %.
    - Test id: `tests/integration/test_slow_agni_rayleigh.py::test_a_scattering_gas_above_a_hot_ground_follows_the_two_stream_solution`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest tests/integration/test_slow_agni_rayleigh.py::test_a_scattering_gas_above_a_hot_ground_follows_the_two_stream_solution --validation-plots`

## Star light at the planet

**Why this check exists.** If the Planck weights enter the stellar spectrum, the atmosphere receives extra energy.

**What it tests.** The test uses a column of water vapour and nitrogen at 10 bar. One calculation uses Planck weights in the 4 bands without starlight. The other sets their coefficients to zero. The test compares the stellar flux in each band and the upward and downward shortwave fluxes at each level.

**How we know the right answer.** There is no starlight to scatter in these bands. The shortwave fluxes and the coefficients in all other bands must agree exactly.

**Why it matters.** The difference between the downward and upward shortwave fluxes at the top sets the absorbed stellar power per unit area.

There is no plot because the test asks for identical arrays.

??? info "Test details"
    - Reference: the same column with zero coefficients in the 4 bands without starlight.
    - Tolerance: exact agreement.
    - Test id: `tests/integration/test_slow_agni_rayleigh.py::test_the_star_light_at_the_planet_keeps_its_bits`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest tests/integration/test_slow_agni_rayleigh.py::test_the_star_light_at_the_planet_keeps_its_bits`

## Heat loss of a hot planet with a dense atmosphere

**Why this check exists.** The case above has no absorption and a fixed temperature. In a real atmosphere the gases absorb at other wavelengths, and the temperature follows from the balance of all fluxes. Without scattering below 290 nm, the balance has a heat loss that is far too large.

**What it tests.** A ground at 3528 K lies below 150,000 bar of gas: 78 % H$_2$O, 17 % He, 4 % O$_2$, and 1 % of CO$_2$, SO$_2$ and H$_2$ together. The ground temperature stays fixed, and the gas is the same at every height: no water condenses in the test, because rain changes the gas and with it the heat loss. AGNI solves the temperature of the atmosphere twice: with the coefficients of this page, and with the coefficient 0 below 290 nm. The test compares the net heat loss at the top.

**How we know the right answer.** In a steady atmosphere the net upward flux is the same at every height. At the top it equals the outgoing thermal light minus the absorbed starlight. The test asserts both statements for each solution.

Planck's law gives the difference between the 2 heat losses. The opacity table holds almost no absorption of these gases below 290 nm, so without scattering all light of the ground leaves the planet there. For a black ground at 3528 K the integral over the 4 bands (200 to 290.07 nm) is 3652 W m$^{-2}$, and AGNI finds 3653 W m$^{-2}$.

The heat loss with scattering has no published value. The test keeps it within 1 % of a stored result of AGNI. The test starts each solve from a stored temperature profile (`tests/data/agni_rayleigh/dense_column.json`), so it finds a change of the result, not a dependence on the start.

**Why it matters.** With the coefficient 0 below 290 nm this planet loses 3680 W m$^{-2}$. With scattering it loses 26.9 W m$^{-2}$, 137 times less. Each number is the difference of 2 large ones:

| Light at the top [W m$^{-2}$] | With scattering | Coefficient 0 |
|---|---|---|
| Thermal light that leaves | 991 | 4645 |
| Starlight absorbed | 964 | 964 |
| Heat loss | 26.9 | 3680 |

So the ratio of 137 holds only for this star, with a flux of 4650 W m$^{-2}$ at the planet. The thermal light alone differs by a factor of 4.7. The ratio also compares the heat loss at 1 ground temperature. It is not the ratio of 2 cooling times, because the ground temperature, the gas and the interior change while a planet cools.

![Light that leaves the ground and the top of the atmosphere against wavelength, with and without scattering below 290 nm](../../assets/validation/atmos_clim_rayleigh_dense_column.svg#only-light){ width="80%" }
![Light that leaves the ground and the top of the atmosphere against wavelength, with and without scattering below 290 nm](../../assets/validation/atmos_clim_rayleigh_dense_column_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the wavelength in µm and the y-axis the upward light in W m$^{-2}$ µm$^{-1}$, both on log scales. The dotted line is the light of the ground. The solid line is the light at the top with scattering, the dashed line the light at the top with the coefficient 0. At longer wavelengths these 2 lines lie on each other. In the shaded range the star spectrum holds no light. There the dashed line must match the dotted line within 1 % in each of the 4 bands, because nothing holds the light back. The solid line, summed over these 4 bands, must stay below 1 % of the light that Planck's law gives for the ground.

**Known limit.** This comparison tests the model at high pressure. It does not establish that the scattering law of a thin gas or the available absorption data describe a gas at 150,000 bar. In nature O$_2$ (below about 240 nm) and SO$_2$ also absorb ultraviolet light, but the [opacity table has no data for it](../../Explanations/model.md#scattering-of-ultraviolet-light).

??? info "Test details"
    - Setup: starlight of 4650 W m$^{-2}$ at the planet, gravity 9.5 m s$^{-2}$, ground held at 3528 K, no conduction, no sensible heat and no rain.
    - Reference: the same net flux at every height, the energy balance at the top, Planck's law for the difference, and the stored heat loss with scattering.
    - Tolerance: 1 % for the heat loss with scattering, for the difference and for the dark bands with the coefficient 0; 0.5 % for the thermal light at the top; 0.5 W m$^{-2}$ plus 0.1 % for the net flux between the levels.
    - Test id: `tests/integration/test_slow_agni_rayleigh.py::test_scattering_holds_back_the_ultraviolet_light_of_a_hot_ground`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest tests/integration/test_slow_agni_rayleigh.py::test_scattering_holds_back_the_ultraviolet_light_of_a_hot_ground --validation-plots`

## A cached spectral file

**Why this check exists.** With `atmos_clim.spectral_cache` set, a run can start from a spectral file that an earlier run stored. That file holds the coefficient 0 in the bands without starlight.

**What it tests.** The test writes such a file to a cache, starts a second run from it, and compares the coefficients in the memory of SOCRATES with those of a run without a cache.

**How we know the right answer.** Both runs read the same star and the same gases, so the coefficients must agree to the last bit.

**Why it matters.** A resumed run and a grid of runs with 1 cache then need no new files.

There is no plot because the 2 sets of coefficients are equal.

??? info "Test details"
    - Reference: the coefficients of a run without a cache.
    - Tolerance: exact agreement.
    - Test id: `tests/integration/test_slow_agni_rayleigh.py::test_an_old_cached_spectral_file_gives_the_same_coefficients`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest tests/integration/test_slow_agni_rayleigh.py::test_an_old_cached_spectral_file_gives_the_same_coefficients`

Last verified: 2026-12-31

[^cite-ciddor1996]: P. E. Ciddor, *[Refractive index of air: new equations for the visible and near infrared](https://doi.org/10.1364/AO.35.001566)*, Applied Optics, 35, 1566-1573, 1996.

[^cite-peck1977]: E. R. Peck, S. Huang, *[Refractivity and dispersion of hydrogen in the visible and near infrared](https://doi.org/10.1364/JOSA.67.001550)*, Journal of the Optical Society of America, 67, 1550-1554, 1977.

[^cite-bideaumehu1973]: A. Bideau-Mehu, Y. Guern, R. Abjean, A. Johannin-Gilles, *[Interferometric determination of the refractive index of carbon dioxide in the ultraviolet region](https://doi.org/10.1016/0030-4018(73)90289-7)*, Optics Communications, 9, 432-434, 1973.

[^cite-peck1966]: E. R. Peck, B. N. Khanna, *[Dispersion of nitrogen](https://doi.org/10.1364/JOSA.56.001059)*, Journal of the Optical Society of America, 56, 1059-1063, 1966.

[^cite-sneep2005]: M. Sneep, W. Ubachs, *[Direct measurement of the Rayleigh scattering cross section in various gases](https://doi.org/10.1016/j.jqsrt.2004.07.025)*, Journal of Quantitative Spectroscopy and Radiative Transfer, 92, 293-310, 2005.

[^cite-bogaard1978]: M. P. Bogaard, A. D. Buckingham, R. K. Pierens, A. H. White, *[Rayleigh scattering depolarization ratio and molecular polarizability anisotropy for gases](https://doi.org/10.1039/F19787403008)*, Journal of the Chemical Society, Faraday Transactions 1, 74, 3008-3015, 1978.

[^cite-he2021]: Q. He, Z. Fang, O. Shoshanim, S. S. Brown, Y. Rudich, *[Scattering and absorption cross sections of atmospheric gases in the ultraviolet-visible wavelength range (307-725 nm)](https://doi.org/10.5194/acp-21-14927-2021)*, Atmospheric Chemistry and Physics, 21, 14927-14940, 2021.

[^cite-cuthbertson1910a]: C. Cuthbertson, M. Cuthbertson, *[On the refraction and dispersion of sulphur dioxide and hydrogen sulphide, and their relation to those of their constituents](https://doi.org/10.1098/rspa.1910.0003)*, Proceedings of the Royal Society A, 83, 171-176, 1910.

[^cite-cuthbertson1910b]: C. Cuthbertson, M. Cuthbertson, *[On the refraction and dispersion of air, oxygen, nitrogen, and hydrogen, and their relations](https://doi.org/10.1098/rspa.1910.0002)*, Proceedings of the Royal Society A, 83, 151-171, 1910.

[^cite-cuthbertson1914]: C. Cuthbertson, M. Cuthbertson, *[On the refraction and dispersion of the halogens, halogen acids, ozone, steam, oxides of nitrogen and ammonia](https://doi.org/10.1098/rsta.1914.0001)*, Philosophical Transactions of the Royal Society A, 213, 1-26, 1914.

[^cite-cuthbertson1920]: C. Cuthbertson, M. Cuthbertson, *[On the refraction and dispersion of carbon dioxide, carbon monoxide, and methane](https://doi.org/10.1098/rspa.1920.0020)*, Proceedings of the Royal Society A, 97, 152-159, 1920.
