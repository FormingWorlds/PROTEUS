# Spectral resolution of the default spectral file

## What this page checks

This page checks the default spectral file of the atmosphere module AGNI, Proudspire with 64 bands, which covers 14 gases. A file with fewer bands is faster, but it merges absorption features of different strength into one band, so its flux can be wrong. Validation here means that a test runs AGNI on a case with a known right answer and checks the result within a stated tolerance. The first case compares the default file with Proudspire 2048, built from the same line data with 32 times more bands, so it measures the error that comes from the band count alone. The second compares the outgoing radiation of a pure-steam atmosphere with published models, which checks the water line data and the band integration. These checks matter because the net upward flux at the top of the atmosphere, `F_atm`, is the heat that the planet loses: a wrong `F_atm` makes the magma ocean cool at the wrong rate.

Each case says why the check exists, what it tests, how we know the right answer and why it matters, and ends with a "Test details" box. [The spectral file](../../Explanations/model.md#the-spectral-file) explains how to choose a file and its band count.

## Source under test
The default of `atmos_clim.spectral_group` and `atmos_clim.spectral_bands` in `src/proteus/config/_atmos_clim.py`, and the energy solve of `run_agni` in `src/proteus/atmos_clim/agni.py`

## Tests

At each temperature, the published range spans the lowest to the highest available curve. The test extends this range by half its width on each side.

| Test | Reference | What it checks |
|---|---|---|
| `test_slow_agni_band_count::test_proudspire_64_keeps_its_stored_band_count_error_at_9_states` | Stored Proudspire 2048 solves of the same 9 states at the same tolerance | `F_atm` with the default file differs from the 2048-band value by its stored amount within 1 percentage point, on converged solves; largest stored difference 13.2 % (8,663 bar) |
| `test_integration_agni_runaway_limit::test_default_spectral_file_reproduces_the_runaway_radiation_limit` | Goldblatt et al. (2013)[^cite-goldblatt2013], Kopparapu et al. (2013)[^cite-kopparapu2013] and Hamano et al. (2015)[^cite-hamano2015], digitised from Hamano et al. (2015) Fig. 12a | OLR of a pure-steam atmosphere with the default file lies in the extended published range at 425 to 1500 K, and its mean over 400 to 1500 K in the window of their means |

## Net upward flux with 64 bands against 2048 bands

**Why this check exists.** The test fails when the band-count error of the default file changes at any of 9 states by more than 1 percentage point. That happens when the default file changes, when the content of the file changes, or when the band integration in AGNI or the settings that PROTEUS passes to AGNI change. It also fails when a solve does not converge, or when the converged column does not carry the heat that crosses the conductive skin at the surface.

**What it tests.** The test solves the atmosphere at 9 states. States 1 to 6 are rows of a `minimal.toml` run of an Earth-mass planet, from 462 years to 8.0e5 years. State 7 changes only the surface pressure of state 4. State 8 changes both pressure and composition. State 9 is a dense atmosphere from a row of another run. $T_m$ is the magma temperature.

The PALEOS data directory for the source runs contains PALEOS record 22776069 for iron and unified MgSiO$_3$ and record 19680050 for two-phase MgSiO$_3$ (see the [current defaults](../../Reference/data.md#equations-of-state)).

| State | Source | $T_m$ (K) | Surface pressure (bar) | Gases above 10 % | $F_\mathrm{atm}$ with 2048 bands (W m$^{-2}$) | $\delta$ with 64 bands (%) |
|---|---|---|---|---|---|---|
| 1 | `minimal.toml` row | 4168 | 154 | O$_2$, CO$_2$, CO | 181,717 | -12.9 |
| 2 | `minimal.toml` row | 3148 | 91 | CO$_2$, CO | 97,091 | +1.4 |
| 3 | `minimal.toml` row | 2549 | 93 | CO$_2$, CO | 39,270 | +1.9 |
| 4 | `minimal.toml` row | 2112 | 97 | CO$_2$, CO | 13,849 | +1.6 |
| 5 | `minimal.toml` row | 1838 | 104 | CO$_2$, CO | 4,849 | +0.7 |
| 6 | `minimal.toml` row | 1568 | 123 | CO$_2$, H$_2$O, CO | 795 | +4.1 |
| 7 | state 4, at 1 bar | 2112 | 1 | CO$_2$, CO | 79,361 | -1.3 |
| 8 | state 4, 270 bar of 90 % steam | 2112 | 270 | H$_2$O | 325 | +5.6 |
| 9 | row of another run | 2162 | 8,663 | CO, H$_2$, H$_2$O, N$_2$ | 78 | -13.2 |

At each state AGNI solves with the default file at `solution_rtol` = 1e-3, tighter than the PROTEUS default of 3e-3, starting from the stored solution of that state, with the [gas continuum](continuum.md) included. The test compares the result with the stored Proudspire 2048 value through $\delta = F_\mathrm{atm}(64) / F_\mathrm{atm}(2048) - 1$, the band-count error. It asserts 3 things per state:

1. The solve converges.
2. `F_atm` equals the flux through the skin, $k (T_m - T_s)/d$, within 0.5 %, with $k$ the skin conductivity, $d$ its thickness and $T_s$ the surface temperature.
3. $\delta$ is within 1 percentage point of its stored value.

**How we know the right answer.** The reference is Proudspire 2048, the finest of the 5 Proudspire files (32, 64, 128, 256 and 2048 bands). Its solves of the 9 states converged at the same tolerance. Their values of `F_atm` are stored with the test, together with the band-count error $\delta$ of 64 bands from the same solves. The test asks whether $\delta$ of the default file stays at its stored value. The 10 % threshold, which [The spectral file](../../Explanations/model.md#the-spectral-file) uses to choose 64 bands, is drawn on the plot and is not asserted.

**Why it matters.** `F_atm` sets the cooling rate of the magma ocean in every PROTEUS run that uses AGNI and does not set its own spectral file.

![Band-count error of Proudspire 64, 128 and 256 against Proudspire 2048 at 9 atmosphere states](../../assets/validation/atmos_clim_agni_band_count.svg#only-light){ width="90%" }
![Band-count error of Proudspire 64, 128 and 256 against Proudspire 2048 at 9 atmosphere states](../../assets/validation/atmos_clim_agni_band_count_dark.svg#only-dark){ width="90%" }

**How to read the plot.** The x-axis is the state number of the table above. The y-axis is $\delta$ in percent, the difference of `F_atm` from the 2048-band value. The filled circles are the stored values for 64 bands; the bars show the 1-point tolerance of the test around them. The hollow squares and triangles are 128 and 256 bands, shown for context and not tested. The dashed lines mark the 10 % threshold. The plot draws the stored values, so it is the same after every run; a pass means that each new $\delta$ lies inside its bar.

**Known limit.**

- At 2 states 64 bands give a flux outside the 10 % threshold: 12.9 % too low in state 1, with 46 % O$_2$ above a magma ocean at 4168 K, and 13.2 % too low in state 9, at 8,663 bar. The largest error at the 9 states is 9.2 % with 128 bands and 4.8 % with 256 bands.
- In state 8, 270 bar of 90 % steam, 64 bands give 5.6 % too much flux, and 128 and 256 bands give 2.3 % and 1.4 % too little. The error changes its sign between 64 and 128 bands, so the size of the error at 1 band count does not give its direction at another.
- For 60 to 98 % steam at 270 bar, 64 bands give 3 to 8 % too much heat loss. These numbers come from calculations on fixed columns: AGNI solves the column with 64 bands, and the radiation of this column is then calculated again with 2048 bands. They are not stored in the test, which holds only the 90 % steam of state 8.
- The case checks convergence in the band count, not the line data: both files use the same opacities, so an error in those is not seen.
- The CH$_4$ and NH$_3$ opacities come from DACE, whose data stop at 10$^3$ bar, at 2500 K for CH$_4$ and at 1900 K for NH$_3$. Beyond these limits the files use the nearest point for these 2 gases ([SOCRATES spectral file reference, Caveats](https://github.com/FormingWorlds/SOCRATES/blob/4a7bfd9c/docs/Reference/proteus_spectral_file_reference.md#caveats)). State 9, at 8,663 bar, is beyond the pressure limit in both files, so the case does not see the error of that limit.
- The columns of all 9 states end at 10$^{-6}$ bar, below the top of a run with the default `p_top` of 10$^{-10}$ bar. The band-count error of the added, very thin layers is not tested.
- The stored solutions start each solve near its end. A solve from a guess, as at the start of a run, is not tested here.

??? info "Test details"
    - Reference: Proudspire 2048 (record 23838267) solves of the 9 states at `solution_rtol` 1e-3 and `solution_atol` 0.5 W m$^{-2}$, stored in `tests/data/agni_band_count/states.json`; state 8 is from AGNI ea8db30c, which mixes evaporating rain into the gas of a layer, and the other 8 states are from AGNI 861d7a33. Proudspire 64 is record 23838157.
    - Tolerance: $|\delta - \delta_\mathrm{stored}|$ at most 1 percentage point, about 5 times the largest change of $\delta$ between a solve from a guess and a solve from the stored solution (0.18 points, measured without the continuum); a repeat from the stored solution changes $\delta$ by at most 0.02 points; $|F_\mathrm{atm} / F_\mathrm{skin} - 1|$ at most 5e-3; every solve converged.
    - Needs: the Julia AGNI installation; the test skips unless `PROTEUS_CI_NIGHTLY=1` is set, as in the nightly workflow.
    - Test id: `tests/integration/test_slow_agni_band_count.py::test_proudspire_64_keeps_its_stored_band_count_error_at_9_states`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest -m reference_pinned tests/integration/test_slow_agni_band_count.py --validation-plots`

## Radiation limit of a steam atmosphere

**Why this check exists.** The outgoing longwave radiation (OLR) of a steam atmosphere depends on the water line data of the spectral file and on the band integration. The test fails when the default file gives an OLR outside the extended published range at any surface temperature from 425 to 1500 K, or when any of its 45 values changes by more than 1 part in 10$^4$. The test tells spectral files apart: Honeyside with 48 bands gives 266 to 269 W m$^{-2}$, below the published range at all 45 temperatures.

**What it tests.** The column is pure water vapour with an inventory of 270 bar, as in the canonical runaway notebook of AGNI:

- Below the critical point the surface pressure is the saturation vapour pressure, if that is smaller than 270 bar.
- The temperature follows a dry adiabat from the surface, replaced by the saturation curve of H$_2$O where the adiabat would be supersaturated.
- The column has 100 levels up to 10$^{-5}$ bar, an ideal gas and a gravity of 9.81 m s$^{-2}$.

The surface temperature runs from 400 K to 1500 K in steps of 25 K (45 values). At each value AGNI computes the radiation of the prescribed column once; there is no energy solve, so no solver tolerance enters.

**How we know the right answer.** Above about 400 K the emission of a steam atmosphere comes from its upper part, where the temperature follows the saturation curve, so the OLR stays near a limit as the surface warms. Goldblatt et al. (2013), Kopparapu et al. (2013) and Hamano et al. (2015) computed this limit with independent codes; their curves are digitised from Fig. 12a of Hamano et al. (2015). The Hamano et al. (2015) curve starts at 1319 K, so below 1325 K the published range comes from the other 2 curves. For this test we extend the published range by half the spread $s$ of the available curves on each side. The mean over 400 to 1500 K must lie between 264.7 and 308.3 W m$^{-2}$: 5 % below the lowest and 5 % above the highest curve mean, each curve mean taken over its own part of 400 to 1500 K. This extended range and the stored 400 K value lie inside this window, so a file that passes the first 2 checks also passes the mean check.

**Why it matters.** Water is a main gas of many PROTEUS runs, and the radiation limit sets how fast a steam atmosphere can lose heat while its surface is below about 1700 K.

![OLR of a pure-steam atmosphere with Proudspire 64 against surface temperature, with 3 published curves](../../assets/validation/atmos_clim_agni_runaway_limit.svg#only-light){ width="80%" }
![OLR of a pure-steam atmosphere with Proudspire 64 against surface temperature, with 3 published curves](../../assets/validation/atmos_clim_agni_runaway_limit_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the surface temperature in K and the y-axis the OLR in W m$^{-2}$. The dashed lines are the 3 published curves, drawn at the 25 K steps of the test. The shaded area is the published range extended by half the spread on each side, and the solid line is the stored OLR with the default file. The plot draws the stored values, so it is the same after every run; a pass means that the OLR of the run stays inside the shaded area from 425 K to 1500 K. The circle marks 400 K, the known miss below.

**Known limit.**

- At 400 K the 2 curves present differ by 7.6 W m$^{-2}$, so the extended published range is narrow at 279.0 to 294.2 W m$^{-2}$. The default file gives 294.5 W m$^{-2}$, 0.3 W m$^{-2}$ above it. Proudspire with 128, 256 and 2048 bands is 0.2 to 0.6 W m$^{-2}$ above, and with 32 bands inside, so the miss comes from the narrow extended range at this point. At 400 K the test checks only the stored value.
- Above about 1700 K the OLR depends strongly on the band count: at 2200 K Proudspire 64 gives 557 W m$^{-2}$ and Proudspire 2048 gives 1188 W m$^{-2}$. The test does not cover that range; the [SOCRATES validation page](https://github.com/FormingWorlds/SOCRATES/blob/4a7bfd9c/docs/Reference/spectral_file_validation.md#runaway-greenhouse) shows it for the Snowline files.
- This case checks pure steam. The first case tests gas mixtures. None of its 9 states contains HCN, O$_3$ or OCS.

??? info "Test details"
    - Reference: The AGNI files in `res/literature_data/runaway` contain a 2020 DataThief reading of the Goldblatt, Kopparapu and Hamano curves in Fig. 12a of Hamano et al. (2015). An independent reading of the PDF vector paths in `tests/validation/data/agni_runaway/hamano2015_fig12a.csv` includes the Hamano curve at 1300 K. The first shared grid point on that curve is at 1325 K. Stored OLR of the default file in `tests/data/agni_runaway/olr.json`.
    - Tolerance: at 425 to 1500 K, inside \[lowest curve $- s/2$, highest curve $+ s/2$\] of the curves present; mean over 400 to 1500 K in \[264.7, 308.3\] W m$^{-2}$; every temperature equal to its stored value within relative 1e-4. The extended published range alone would pass a change of 5 %.
    - Needs: the Julia AGNI installation; the test skips unless `PROTEUS_CI_NIGHTLY=1` is set, as in the nightly workflow.
    - Test id: `tests/integration/test_integration_agni_runaway_limit.py::test_default_spectral_file_reproduces_the_runaway_radiation_limit`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest -m reference_pinned tests/integration/test_integration_agni_runaway_limit.py --validation-plots`

Last verified: 2026-12-28

[^cite-goldblatt2013]: C. Goldblatt, T. D. Robinson, K. J. Zahnle, D. Crisp, *[Low simulated radiation limit for runaway greenhouse climates](https://doi.org/10.1038/ngeo1892)*, Nature Geoscience, 6, 661-667, 2013.

[^cite-kopparapu2013]: R. K. Kopparapu, R. Ramirez, J. F. Kasting, V. Eymet, T. D. Robinson, S. Mahadevan, R. C. Terrien, S. Domagal-Goldman, V. Meadows, R. Deshpande, *[Habitable zones around main-sequence stars: new estimates](https://doi.org/10.1088/0004-637X/765/2/131)*, The Astrophysical Journal, 765, 131, 2013.

[^cite-hamano2015]: K. Hamano, H. Kawahara, Y. Abe, M. Onishi, G. L. Hashimoto, *[Lifetime and spectral evolution of a magma ocean with a steam atmosphere: its detectability by future direct imaging](https://doi.org/10.1088/0004-637X/806/2/216)*, The Astrophysical Journal, 806, 216, 2015.
