# Gas continuum in AGNI

## What this page checks

The [gas continuum](../../Explanations/model.md#the-gas-continuum) is absorption between the spectral lines of a gas. Without it, a thick steam atmosphere loses too much heat and the magma ocean cools too fast.

We check whether AGNI passes the requested setting to its radiation code and compare the emitted radiation with 3 published models. Each test gives its reference and tolerance in the test details. The later sections compare heat loss in other atmospheres and in a coupled run.

## Source under test
`init_agni_atmos` in `src/proteus/atmos_clim/agni.py`, the default of `atmos_clim.continua` in `src/proteus/config/_atmos_clim.py`, and the continuum data of the default spectral file

## Tests

At each temperature, the published range spans the lowest to the highest available curve. The test extends this range by half its width on each side.

| Test | Reference | What it checks |
|---|---|---|
| `test_integration_agni_transparent_limit::test_the_continuum_switch_reaches_the_live_agni_atmosphere` | The control flag of SOCRATES, the radiation code inside AGNI | The continuum is on in the live atmosphere by default and off with `continua = false` |
| `test_integration_agni_runaway_limit::test_default_spectral_file_reproduces_the_runaway_radiation_limit` | Goldblatt et al. (2013)[^cite-goldblatt2013], Kopparapu et al. (2013)[^cite-kopparapu2013] and Hamano et al. (2015)[^cite-hamano2015] | With the continuum, the outgoing longwave radiation (OLR) of a steam atmosphere lies in the extended published range from 425 to 1500 K, and equals its stored value at every temperature ([Spectral resolution](spectral_file.md#radiation-limit-of-a-steam-atmosphere)) |
| `test_integration_agni_runaway_limit::test_steam_without_the_continuum_radiates_above_every_published_curve` | The same 3 curves | Without the continuum, the OLR of the same column lies above the extended published range at every temperature by more than its width |

## Gas continuum setting in AGNI

**Why this check exists.** If PROTEUS fails to pass the continuum setting to AGNI, both choices can give the same heat loss.

**What it tests.** The test starts AGNI with a spectral file that contains continuum data. It reads the control flag in SOCRATES, the radiation code inside AGNI, for the default setting and for `continua = false`.

**How we know the right answer.** The flag must be on by default and off when the configuration sets `continua = false`.

**Why it matters.** If the flag stays off, the outgoing radiation of a steam atmosphere can be too high even with the default setting.

There is no plot because the flag has only 2 values, on and off.

??? info "Test details"
    - Reference: the SOCRATES control flag `atmos.control.l_cont_gen` in the live AGNI atmosphere.
    - Tolerance: exact agreement for both settings.
    - Test id: `tests/integration/test_integration_agni_transparent_limit.py::test_the_continuum_switch_reaches_the_live_agni_atmosphere`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest tests/integration/test_integration_agni_transparent_limit.py::test_the_continuum_switch_reaches_the_live_agni_atmosphere`

## Steam atmosphere with and without the continuum

**Why this check exists.** The published models of a steam atmosphere all include an H$_2$O continuum, so their curves tell whether AGNI includes one. The test fails if the 2 settings give the same result, or if the result without the continuum comes close to the extended published range. Then the [steam test](spectral_file.md#radiation-limit-of-a-steam-atmosphere) could no longer tell the 2 settings apart.

**What it tests.** The column is the pure-steam column of the steam test: a water inventory of 270 bar, 45 surface temperatures from 400 to 1500 K, the default spectral file, and one radiation call per temperature. The only change is the switch.

**How we know the right answer.** The 3 published curves level off at 279 to 294 W m$^{-2}$. With the continuum AGNI gives 292.4 to 294.5 W m$^{-2}$, and without it 481.4 to 493.9 W m$^{-2}$, which is 64 to 69 % more. Kopparapu et al. (2013) ran the same experiment with their own model: 291 W m$^{-2}$ with the continuum and 440 W m$^{-2}$ without it (their Fig. 4). In our column, 59 % of the difference at 600 K lies between 763 and 1214 cm$^{-1}$, in the window between the water bands at 8 to 13 µm.

**Why it matters.** The OLR of a thick steam atmosphere sets how fast the planet loses heat while a steam atmosphere covers it. A value 65 % too high makes this phase too short.

![OLR of a pure-steam atmosphere with and without the gas continuum against surface temperature, with 3 published curves](../../assets/validation/atmos_clim_agni_continuum_steam.svg#only-light){ width="80%" }
![OLR of a pure-steam atmosphere with and without the gas continuum against surface temperature, with 3 published curves](../../assets/validation/atmos_clim_agni_continuum_steam_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the surface temperature in K and the y-axis the OLR in W m$^{-2}$. The dashed lines are the 3 published curves and the shaded area shows the published range extended by half the spread on each side. The solid line, with the continuum, follows this range. The dash-dotted line, without it, lies about 189 to 202 W m$^{-2}$ higher from 400 to 1500 K. The plot draws the stored values, so it is the same after every run.

**Known limit.**

- At 400 K the OLR with the continuum lies 0.3 W m$^{-2}$ above the extended published range, so the steam test omits that temperature from the range check.
- The 3 curves use different H$_2$O continua (MT_CKD 2.4, MT_CKD 2.5 and the BPS formalism). The case compares models, not measurements.
- Figure 12a of Hamano et al. (2015) shows all 3 curves for a steam column of 260 bar. The AGNI files contain a 2020 DataThief reading of the figure. An independent reading of the vector paths in the PDF agrees within 1.1 W m$^{-2}$ at all 98 shared points on the 25 K grid from 400 to 1500 K. The 10 bar difference to our column changes the OLR with the continuum by at most 0.03 W m$^{-2}$ up to 1500 K.
- The case covers pure steam up to 1500 K. The published curves go on to 1970 to 2270 K, but there the spectral file is too coarse for this test: at 2200 K, 64 bands and 2048 bands differ by 53 % ([Spectral resolution](spectral_file.md#radiation-limit-of-a-steam-atmosphere)).
- Steam tests the self continuum of H$_2$O. It does not test the other pairs of gases.

??? info "Test details"
    - Reference: the curves of `res/literature_data/runaway` of AGNI, and the stored OLR without the continuum (`olr_proudspire64_no_continuum` in `tests/data/agni_runaway/olr.json`).
    - Tolerance: at 400 to 1500 K the OLR lies above the upper edge of the extended published range by more than its width, and equals its stored value within relative 1e-4.
    - Needs: the Julia AGNI installation; the test skips unless `PROTEUS_CI_NIGHTLY=1` is set, as in the nightly workflow.
    - Test id: `tests/integration/test_integration_agni_runaway_limit.py::test_steam_without_the_continuum_radiates_above_every_published_curve`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest -m reference_pinned tests/integration/test_integration_agni_runaway_limit.py --validation-plots`

## Size of the effect in magma-ocean atmospheres

The table gives the net upward flux `F_atm` at the 9 atmosphere states of the [band-count test](spectral_file.md#net-upward-flux-with-64-bands-against-2048-bands), each solved twice with the default spectral file, once with the continuum and once without. The last column gives the change with 2048 bands, which shows how much of the change depends on the band count.

| State | Main gases and surface pressure | Magma (K) | `F_atm` without (W m$^{-2}$) | `F_atm` with (W m$^{-2}$) | Change, 64 bands (%) | Change, 2048 bands (%) |
|---|---|---|---|---|---|---|
| 1 | 46 % O$_2$, with CO$_2$ and CO, 154 bar | 4168 | 185,191 | 158,335 | -14.5 | -9.0 |
| 2 | CO$_2$ and CO, 91 bar | 3148 | 98,691 | 98,491 | -0.2 | -0.2 |
| 3 | CO$_2$ and CO, 93 bar | 2549 | 40,061 | 40,005 | -0.1 | -0.1 |
| 4 | CO$_2$ and CO, 97 bar | 2112 | 14,223 | 14,076 | -1.0 | -1.0 |
| 5 | CO$_2$ and CO, 104 bar | 1838 | 4,963 | 4,883 | -1.6 | -1.7 |
| 6 | CO$_2$, H$_2$O and CO, 123 bar | 1568 | 1,006 | 828 | -17.7 | -18.0 |
| 7 | state 4 at 1 bar | 2112 | 78,373 | 78,347 | -0.0 | -0.0 |
| 8 | 90 % steam, 270 bar | 2112 | 738 | 303 | -59.0 | -63.5 |
| 9 | CO, H$_2$, H$_2$O and N$_2$, 8,663 bar | 2162 | 79 | 68 | -14.7 | -8.4 |

The continuum lowers the flux at every state, and by very different amounts:

- **Steam (states 6 and 8).** The H$_2$O continuum closes the windows between the water bands, at 3.6 to 3.9 µm and 7.5 to 12 µm. With 270 bar of 90 % steam the planet loses less than half the heat.
- **CO$_2$ and CO (states 2 to 5 and 7).** The change stays below 2 %.
- **Hot and rich in O$_2$ (state 1).** The surface at 3400 K emits most of its heat near 1 µm. Almost the whole change lies between 0.5 and 1.2 µm, in the bands where pairs of O$_2$ absorb. Their data stop at 363 K or below, so this change is uncertain ([data behind the continuum](#data-behind-the-continuum)).
- **Very dense (state 9).** The continuum raises the flux in some bands and lowers it in others, and no single pair explains the change. The pressure is far above that of the data.

The states are stored solutions; the [band-count test](spectral_file.md#net-upward-flux-with-64-bands-against-2048-bands) solves them again with the continuum. The values without it come from the same solves with the switch off and are not part of a test.

## Change in a coupled run

How much does the continuum change the cooling of a whole planet? The table compares runs of `input/minimal.toml`, an Earth-mass planet with the hydrogen of half an Earth ocean, with and without the continuum. Every entry is the mean of 5 runs whose start values differ by about 1 part in 10$^{10}$, or of 4 runs for Proudspire without the continuum (see the limit below). The last column sets the old defaults (Honeyside with 48 bands, no continuum) against the new ones (Proudspire with 64 bands, with continuum).

The coupled runs used PALEOS record 22776069 for iron and unified MgSiO$_3$ and record 19680050 for two-phase MgSiO$_3$ (see the [current defaults](../../Reference/data.md#equations-of-state)). They had the [mixing flux](../../Explanations/model.md#how-eddies-move-heat-through-a-mush) on, which is off by default.

| Quantity | Proudspire 64, without | Proudspire 64, with | Change (%) | Honeyside 48, without | Honeyside 48, with | Change (%) | Old to new defaults (%) |
|---|---|---|---|---|---|---|---|
| Time to 50 % melt (yr) | 129,100 | 129,800 | +0.5 | 186,100 | 186,500 | +0.2 | -30 |
| Time to 5 % melt (yr) | 658,800 | 689,900 | +4.7 | 840,300 | 870,600 | +3.6 | -18 |
| Surface temperature at 10$^4$ yr (K) | 2686 | 2709 | +0.9 | 2867 | 2867 | 0.0 | -5.5 |
| Surface temperature at 4 x 10$^5$ yr (K) | 1707.6 | 1736.5 | +1.7 | 1816.9 | 1817.5 | 0.0 | -4.4 |

The continuum slows the cooling late, when the last melt releases its water: the atmosphere holds 3.5 bar of H$_2$O at 4 x 10$^5$ yr and 30 bar at the end. Before that it is mostly CO$_2$ and CO, where the continuum changes little. The choice of the spectral file changes the cooling time more than the continuum does.

**Known limit.** The runs are stored results, not part of a test. The 5 runs of a column agree within 0.2 % in every row, with 1 exception: with Proudspire and without the continuum, 1 run took other time steps after 3 x 10$^5$ yr and reached 20 % melt 1.6 % and 5 % melt 0.4 % later than the other 4. It is not in the means.

## Data behind the continuum

**Known limit.** The absorption data of each pair of gases cover only the temperatures at which the pair was measured or computed ([ranges for each pair](../../Reference/data.md#continuum-data-of-the-default-file)). Only H$_2$-H$_2$ has data above 800 K, so a magma-ocean atmosphere is hotter than most of them. Beyond its range a pair keeps the absorption cross-section of the nearest data temperature; only the H$_2$O self-continuum follows a temperature exponent instead. In a hot atmosphere rich in O$_2$, as in the first few hundred years of an oxidised magma ocean, the change by the continuum comes from the O$_2$ pairs, used at about 10 times their highest data temperature. No measurement checks the continuum there.

Last verified: 2026-12-18

[^cite-goldblatt2013]: C. Goldblatt, T. D. Robinson, K. J. Zahnle, D. Crisp, *[Low simulated radiation limit for runaway greenhouse climates](https://doi.org/10.1038/ngeo1892)*, Nature Geoscience, 6, 661-667, 2013.

[^cite-kopparapu2013]: R. K. Kopparapu, R. Ramirez, J. F. Kasting, V. Eymet, T. D. Robinson, S. Mahadevan, R. C. Terrien, S. Domagal-Goldman, V. Meadows, R. Deshpande, *[Habitable zones around main-sequence stars: new estimates](https://doi.org/10.1088/0004-637X/765/2/131)*, The Astrophysical Journal, 765, 131, 2013.

[^cite-hamano2015]: K. Hamano, H. Kawahara, Y. Abe, M. Onishi, G. L. Hashimoto, *[Lifetime and spectral evolution of a magma ocean with a steam atmosphere: its detectability by future direct imaging](https://doi.org/10.1088/0004-637X/806/2/216)*, The Astrophysical Journal, 806, 216, 2015.
