# Gas continuum in AGNI

## What this page checks

This page checks that AGNI includes the gas continuum in a PROTEUS run, and shows how much heat an atmosphere keeps because of it. A gas absorbs in spectral lines and, between the lines, in a smooth continuum. Two processes make the continuum: the self and foreign continuum of H$_2$O, and collision-induced absorption (CIA), the absorption of 2 molecules while they collide. Without it, a steam atmosphere has open windows between its water bands, and heat from the deep, hot layers escapes to space through them. The magma ocean below then cools too fast.

`atmos_clim.continua` controls the continuum in AGNI and is on by default. Off is only for tests and comparisons: a run with `continua = false` warns at its start and at its end. JANUS always includes the continuum. [The gas continuum](../../Explanations/model.md#the-gas-continuum) explains the mechanism.

## Source under test
`init_agni_atmos` in `src/proteus/atmos_clim/agni.py`, the default of `atmos_clim.continua` in `src/proteus/config/_atmos_clim.py`, and the continuum data of the default spectral file

## Tests

| Test | Reference | What it checks |
|---|---|---|
| `test_integration_agni_transparent_limit::test_the_continuum_switch_reaches_the_live_agni_atmosphere` | The control flag of SOCRATES, the radiation code inside AGNI | The continuum is on in the live atmosphere by default and off with `continua = false` |
| `test_integration_agni_runaway_limit::test_default_spectral_file_reproduces_the_runaway_radiation_limit` | Goldblatt et al. (2013)[^cite-goldblatt2013], Kopparapu et al. (2013)[^cite-kopparapu2013] and Hamano et al. (2015)[^cite-hamano2015] | With the continuum, the outgoing longwave radiation (OLR) of a steam atmosphere lies in the band of the published curves ([Spectral resolution](spectral_file.md#radiation-limit-of-a-steam-atmosphere)) |
| `test_integration_agni_runaway_limit::test_steam_without_the_continuum_radiates_above_every_published_curve` | The same 3 curves | Without the continuum, the OLR of the same column lies above the band at every temperature, by more than the width of the band |

## Steam atmosphere with and without the continuum

**Why this check exists.** The published models of a steam atmosphere all include an H$_2$O continuum, so their curves tell whether AGNI includes one. The test fails if the 2 settings give the same result, or if the result without the continuum comes close to the published band. Then the band of the [steam test](spectral_file.md#radiation-limit-of-a-steam-atmosphere) could no longer tell the 2 settings apart.

**What it tests.** The column is the pure-steam column of the steam test: 270 bar of water vapour, 45 surface temperatures from 400 to 1500 K, the default spectral file, and one radiation call per temperature. The only change is the switch.

**How we know the right answer.** The 3 published curves level off at 279 to 294 W m$^{-2}$. With the continuum AGNI gives 292.4 to 294.5 W m$^{-2}$, and without it 481.4 to 493.9 W m$^{-2}$, which is 64 to 69 % more. Kopparapu et al. (2013) ran the same experiment with their own model: 291 W m$^{-2}$ with the continuum and 440 W m$^{-2}$ without it (their Fig. 4). In our column, 59 % of the difference at 600 K lies between 763 and 1214 cm$^{-1}$, in the window between the water bands at 8 to 13 µm.

**Why it matters.** The OLR of a thick steam atmosphere sets how fast the planet loses heat while a steam atmosphere covers it. A value 65 % too high makes this phase too short.

![OLR of a pure-steam atmosphere with and without the gas continuum against surface temperature, with 3 published curves](../../assets/validation/atmos_clim_agni_continuum_steam.svg#only-light){ width="80%" }
![OLR of a pure-steam atmosphere with and without the gas continuum against surface temperature, with 3 published curves](../../assets/validation/atmos_clim_agni_continuum_steam_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the surface temperature in K and the y-axis the OLR in W m$^{-2}$. The dashed lines are the 3 published curves and the shaded area is the band of the test. The solid line, with the continuum, runs along the band; the dash-dotted line, without it, lies about 190 W m$^{-2}$ higher. The plot draws the stored values, so it is the same after every run.

**Known limit.**

- The 3 curves use different H$_2$O continua (MT_CKD 2.4, MT_CKD 2.5 and the BPS formalism). The case compares models, not measurements.
- The curves are read from 1 figure, Fig. 12a of Hamano et al. (2015), for a column of 260 bar. The reads differ from the lines of the figure by at most 1.1 W m$^{-2}$ between 400 and 1500 K. The 10 bar difference to our column changes the OLR with the continuum by at most 0.03 W m$^{-2}$ up to 1500 K.
- The case covers pure steam up to 1500 K. No published reference covers the other gases or a hotter atmosphere.

??? info "Test details"
    - Reference: the curves of `res/literature_data/runaway` of AGNI, and the stored OLR without the continuum (`olr_proudspire64_no_continuum` in `tests/data/agni_runaway/olr.json`).
    - Tolerance: at 400 to 1500 K the OLR lies above the upper edge of the band by more than the width of the band, and equals its stored value within relative 1e-4.
    - Needs: the Julia AGNI installation; the test skips unless `PROTEUS_CI_NIGHTLY=1` is set, as in the nightly workflow.
    - Test id: `tests/integration/test_integration_agni_runaway_limit.py::test_steam_without_the_continuum_radiates_above_every_published_curve`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest -m reference_pinned tests/integration/test_integration_agni_runaway_limit.py --validation-plots`

## Size of the effect in magma-ocean atmospheres

The table gives the net upward flux `F_atm` at the 9 atmosphere states of the [band-count test](spectral_file.md#net-upward-flux-with-64-bands-against-2048-bands), each solved twice with the default spectral file, once with the continuum and once without. The last column gives the change with 2048 bands, which shows how much of the change depends on the band count.

| State | Main gases and surface pressure | Magma [K] | `F_atm` without [W m$^{-2}$] | `F_atm` with [W m$^{-2}$] | Change, 64 bands [%] | Change, 2048 bands [%] |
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
- **Hot and rich in O$_2$ (state 1).** The surface at 3400 K emits most of its heat near 1 µm. Almost the whole change lies between 0.5 and 1.2 µm, in the bands where pairs of O$_2$ absorb. Their data stop at 353 K, as the next section shows, so this change is uncertain.
- **Very dense (state 9).** The continuum raises the flux in some bands and lowers it in others, and no single pair explains the change. The pressure is far above that of the data.

The states are stored solutions; the [band-count test](spectral_file.md#net-upward-flux-with-64-bands-against-2048-bands) solves them again with the continuum. The values without it come from the same solves with the switch off and are not part of a test.

## Data behind the continuum

Each pair of gases has data only over the temperatures at which it was measured or computed. Outside that range the default spectral file holds the absorption of the nearest data temperature, and at wavenumbers with no data it has no continuum. The H$_2$O-H$_2$O continuum follows MT_CKD (Mlawer et al. 2012[^cite-mlawer2012]), and the other pairs come from the HITRAN collection of CIA data (Terragni et al. 2025[^cite-terragni2025]).

| Pair | Data temperatures [K] | Data wavenumbers [cm$^{-1}$] |
|---|---|---|
| H$_2$O-H$_2$O | 296, with a temperature exponent | MT_CKD |
| H$_2$-H$_2$ | 200 to 3000 | 20 to 10,000 |
| CO$_2$-CO$_2$ | 192 to 800 (above 500 only below 750 cm$^{-1}$) | 1 to 4500, in 6 parts |
| CO$_2$-H$_2$ | 100 to 600 | 5 to 1500 |
| CO$_2$-CH$_4$ | 100 to 600 | 0 to 720 |
| N$_2$-CH$_4$ | 70 to 400 | 0 to 800 |
| N$_2$-N$_2$ | 70 to 400 | 0 to 5000, in 3 parts |
| N$_2$-H$_2$ | 40 to 400 | 0 to 1886; 3900 to 5100 |
| H$_2$-CH$_4$ | 40 to 400 | 0 to 1946 |
| CH$_4$-CH$_4$ | 40 to 400 | 0 to 990 |
| O$_2$-N$_2$ | 193 to 363 | 1300 to 13,840, in 3 parts |
| O$_2$-O$_2$ | 193 to 353 | 1150 to 33,670, in 9 parts |
| N$_2$-H$_2$O | 250 to 350 | 1930 to 2830 |
| O$_2$-CO$_2$ | 293 and 296 | 9105 to 9545; 12,600 to 13,840 |
| CO$_2$-H$_2$O | 296 | 5700 to 6300 |

A magma-ocean atmosphere is much hotter than most of these data: only H$_2$-H$_2$ has data above 800 K. In a hot atmosphere rich in O$_2$, as in the first few hundred years of an oxidised magma ocean, the change by the continuum comes from the O$_2$ pairs, used at about 10 times their highest data temperature. No measurement checks the continuum there.

Last verified: 2026-12-18

[^cite-goldblatt2013]: C. Goldblatt, T. D. Robinson, K. J. Zahnle, D. Crisp, *[Low simulated radiation limit for runaway greenhouse climates](https://doi.org/10.1038/ngeo1892)*, Nature Geoscience, 6, 661-667, 2013.

[^cite-kopparapu2013]: R. K. Kopparapu, R. Ramirez, J. F. Kasting, V. Eymet, T. D. Robinson, S. Mahadevan, R. C. Terrien, S. Domagal-Goldman, V. Meadows, R. Deshpande, *[Habitable zones around main-sequence stars: new estimates](https://doi.org/10.1088/0004-637X/765/2/131)*, The Astrophysical Journal, 765, 131, 2013.

[^cite-hamano2015]: K. Hamano, H. Kawahara, Y. Abe, M. Onishi, G. L. Hashimoto, *[Lifetime and spectral evolution of a magma ocean with a steam atmosphere: its detectability by future direct imaging](https://doi.org/10.1088/0004-637X/806/2/216)*, The Astrophysical Journal, 806, 216, 2015.

[^cite-mlawer2012]: E. J. Mlawer, V. H. Payne, J.-L. Moncet, J. S. Delamere, M. J. Alvarado, D. C. Tobin, *[Development and recent evaluation of the MT_CKD model of continuum absorption](https://doi.org/10.1098/rsta.2011.0295)*, Philosophical Transactions of the Royal Society A, 370, 2520-2556, 2012.

[^cite-terragni2025]: J. Terragni, I. Gordon, E. Adkins, C. Boulet, A. Campargue, D. Chistikov, A. Finenko, H. Finkenzeller, H. Fleurbaey, R. Hargreaves, R. Hanson, J.-M. Hartmann, A. Klingberg, E. Kohler, A. Koroleva, D. Mondelain, G. Piccioni, S. Stefani, C. Strand, H. Tran, M. Turbet, A. Vigasin, F. Vitali, R. Volkamer, C. Wei, *[Collision induced absorption in HITRAN2024: enhanced and improved data for atmospheric and planetary studies](https://doi.org/10.1016/j.jqsrt.2025.109631)*, Journal of Quantitative Spectroscopy and Radiative Transfer, 347, 109631, 2025.
