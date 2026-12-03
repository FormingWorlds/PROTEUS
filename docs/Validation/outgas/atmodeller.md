# Validation: `src/proteus/outgas/atmodeller.py`

## What this page checks

This page checks the atmodeller wrapper, `proteus.outgas.atmodeller`: the part of PROTEUS that passes the element budgets and the oxygen fugacity to atmodeller and writes the result to the helpfile. Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. The page has 3 cases:

- the H, C, N and S budgets close on real atmodeller solves;
- atmodeller gets the same iron-wustite (IW) buffer as CALLIOPE;
- the result of atmodeller 2.1.1 differs from that of atmodeller 1.0.2 by a known amount, for a known cause.

If one of these is wrong, the element budgets, or the atmosphere that the climate module receives, are wrong. Each case below says why the check exists, what it tests, how we know the right answer and why it matters. A box "Test details" ends each case.

| Test id | Reference | Source page | Scope |
|---|---|---|---|
| `tests/outgas/test_atmodeller_validation.py::test_element_budgets_close_across_temperature_and_redox` | Mass conservation of each element (conservation law) | n/a (conservation law) | 15 real atmodeller 2.1.1 solves with the default settings, at 1500 to 3500 K and IW-2, IW and IW+2: each solve converges, and for H, C, N and S the gas, melt and condensed masses sum to the budget of the input row within relative 1e-6. |
| `tests/outgas/test_atmodeller_validation.py::test_o2_target_is_calliope_iw_from_500_to_12000_k` | Hirschmann (2021)[^cite-hirschmann2021], through CALLIOPE `OxygenFugacity('hirschmann')` | n/a (identity with the CALLIOPE buffer) | 27 real solves at 500 to 12000 K and IW-2, IW and IW+2: the O2 activity that the wrapper passes is CALLIOPE's IW at 1 bar plus the offset to 1e-12 dex, and each solve converges. atmodeller's own Hirschmann buffer equals CALLIOPE's at 1000 to 8148 K to 1e-12 dex, and differs from it by the documented amounts at 300 to 700 K and above 8148 K to 0.005 dex. |
| `tests/outgas/test_atmodeller_validation.py::test_change_from_atmodeller_1_0_2_is_the_documented_one` | atmodeller 1.0.2 results of the same states (stored); the atmodeller changelog for the cause of each change | n/a (documented change) | 8 standalone atmodeller 2.1.1 solves at 3000 K and IW+2: each partial pressure and dissolved mass of a species without S changes by less than 1 % from 1.0.2; with `S2_basalt_boulliung23` the S2 partial pressure falls by 1 to 10 % and the dissolved S2 rises; with the default S2 law every species changes by less than 1 %. |

## Element budgets close on real solves

**Why this check exists.** The wrapper gives atmodeller one mass constraint for each element and writes the solved masses of each reservoir to the helpfile. If a budget is lost between the helpfile row and the constraint, or if a reservoir column misses a phase, the element budgets drift from one step to the next without an error message.

**What it tests.** The test runs atmodeller 2.1.1 through `calc_surface_pressures_atmodeller` with the default `outgas.atmodeller` settings, which include condensates. The states are a grid of 5 magma temperatures, 1500 to 3500 K, and 3 oxygen fugacities, IW-2, IW and IW+2. The budgets are $1.6\times10^{20}$ kg of H, $10^{20}$ kg of C, $4\times10^{18}$ kg of N and $3\times10^{20}$ kg of S. For each solve and each element $e$, the test checks:

- that the solve converges and gives a surface pressure above 0;
- that $|m_{e,\rm atm} + m_{e,\rm liquid} + m_{e,\rm condensed} - M_e| / M_e < 10^{-6}$, with the reservoir masses from the helpfile columns `{e}_kg_atm`, `{e}_kg_liquid` and `{e}_kg_condensed`, and the budget $M_e$ from `{e}_kg_total` of the input row.

**How we know the right answer.** Mass is conserved for each element, so the sum over the reservoirs must equal the budget. A converged solve meets this to much better than the tolerance: the measured errors are between $10^{-15}$ and $10^{-14}$.

**Why it matters.** The escape step and the next outgassing step read these columns. The wrapper checks closure against the constraint it passes to atmodeller on every solve of a run, with the same tolerance 1e-6, and raises an error when it fails. This test compares with the budget of the input row instead, so it also fails when a budget is lost before the solve.

![Relative closure error of the H, C, N and S budgets against magma temperature](../../assets/validation/outgas_atmodeller_element_closure.svg#only-light){ width="80%" }
![Relative closure error of the H, C, N and S budgets against magma temperature](../../assets/validation/outgas_atmodeller_element_closure_dark.svg#only-dark){ width="80%" }

**How to read the plot.** Each line is one element. Each point is the largest relative closure error of the 3 oxygen fugacities at that temperature. The dashed line is the tolerance $10^{-6}$. A pass means that every point is below the dashed line.

??? info "Test details"
    - Reference: mass conservation of each element (conservation law).
    - Tolerance: relative 1e-6 on each element budget, at each of the 15 states.
    - Test id: `tests/outgas/test_atmodeller_validation.py::test_element_budgets_close_across_temperature_and_redox`
    - Command: `pytest -m reference_pinned tests/outgas/test_atmodeller_validation.py --validation-plots`

## One IW buffer for CALLIOPE and atmodeller

**Why this check exists.** The oxygen fugacity sets the speciation of H, C, N and S in the atmosphere. If atmodeller used a different iron-wustite (IW) buffer than CALLIOPE, the same `outgas.fO2_shift_IW` would give a different atmosphere with each module, and `fO2_shift_IW_derived` would not compare between them.

**What it tests.** The wrapper computes the O2 fugacity with CALLIOPE, `OxygenFugacity('hirschmann')` at 1 bar plus the offset, and passes it to atmodeller as a fixed O2 activity. The test runs atmodeller 2.1.1 through `calc_surface_pressures_atmodeller` with the default settings and an H budget of $1.6\times10^{20}$ kg, at 9 temperatures from 500 to 12000 K, among them 8148 and 8149 K, and at IW-2, IW and IW+2. A difference of 1 dex is a factor of 10 in the O2 fugacity. It checks:

- that the O2 activity passed to atmodeller differs from CALLIOPE's value by less than $10^{-12}$ dex;
- that each solve converges and gives a surface pressure above 0 (the wrapper then holds the solved O2 activity to the target to $10^{-6}$ dex);
- that atmodeller's own `IronWustiteBufferHirschmann` at 1 bar differs from CALLIOPE's buffer by less than $10^{-12}$ dex at 1000 to 8148 K;
- that atmodeller's own buffer is lower than CALLIOPE's by 1.50, 0.505 and 0.180 dex at 300, 500 and 700 K, and by 42.44 and 66.32 dex at 8149 and 12000 K, each to 0.005 dex.

**How we know the right answer.** Both codes take the buffer from Hirschmann (2021)[^cite-hirschmann2021]. The passed activity must be the CALLIOPE value itself.

**Why it matters.** The 2 buffers are not equal everywhere. Below 1000 K atmodeller's own buffer changes to another form, while CALLIOPE extrapolates the 2021 fit below its calibrated range of 1000 to 3000 K. atmodeller's buffer is then lower, and the difference grows as the temperature falls: 0.18 dex at 700 K, 0.51 dex at 500 K and 1.5 dex at 300 K. Above 8148 K atmodeller's own buffer changes to the branch of hexagonal close-packed iron: it falls by 42 dex at 8149 K and by 66 dex at 12000 K. Because the wrapper passes CALLIOPE's value, a coupled run gets the same buffer with either outgassing module at every temperature.

![log10 fO2 at IW against magma temperature from CALLIOPE and atmodeller, with the targets passed by the wrapper](../../assets/validation/outgas_atmodeller_iw_target.svg#only-light){ width="80%" }
![log10 fO2 at IW against magma temperature from CALLIOPE and atmodeller, with the targets passed by the wrapper](../../assets/validation/outgas_atmodeller_iw_target_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The solid line is CALLIOPE's IW buffer at 1 bar and the dashed line is atmodeller's own buffer. The circles are the O2 targets that the wrapper passed at IW (offset 0). A pass means that each circle sits on the solid line. The dashed line leaves the solid line above 8148 K; the difference below 1000 K (0.51 dex at 500 K) is too small to see at this scale.

??? info "Test details"
    - Reference: Hirschmann (2021)[^cite-hirschmann2021], through CALLIOPE `OxygenFugacity('hirschmann')`.
    - Tolerance: 1e-12 dex on each passed target and on the 2 buffers at 1000 to 8148 K; 0.005 dex on the 5 buffer differences at 300, 500, 700, 8149 and 12000 K.
    - Test id: `tests/outgas/test_atmodeller_validation.py::test_o2_target_is_calliope_iw_from_500_to_12000_k`
    - Command: `pytest -m reference_pinned tests/outgas/test_atmodeller_validation.py --validation-plots`

## Change from atmodeller 1.0.2

**Why this check exists.** atmodeller 2.1.1 gives a different atmosphere from atmodeller 1.0.2 for the same inputs, so a run made with 1.0.2 and one made with 2.1.1 differ. This case states how large the difference is and which change in atmodeller causes it, so a difference between 2 such runs has a known source.

**What it tests.** The test solves 8 states with atmodeller 2.1.1 directly, the way the stored 1.0.2 results were made: an Earth-mass planet at 3000 K and IW+2, melt fractions 0.2 and 1.0, and 4 networks (HO; HCO; HCNSO with N2, NH3, S2, SO2 and H2S; HCNSO_sulfide). The solubility laws are the defaults of the wrapper, except S2 in the HCNSO network: it uses `S2_basalt_boulliung23`, which has a sulfide and a sulfate part. HCNSO_sulfide is the HCNSO network with the default S2 law, `S2_sulfide_basalt_boulliung23`, which has no sulfate part. The budgets are $1.55\times10^{20}$ kg of H, $10^{20}$ kg of C, $3\times10^{18}$ kg of N and $5\times10^{19}$ kg of S. The 1.0.2 values are in `tests/outgas/fixtures/atmodeller_1.0.2_states.csv`, from atmodeller 1.0.2 at commit [77e81aac](https://github.com/FormingWorlds/atmodeller/commit/77e81aac5147bad7eec727fba5b299e055db2d4d). Values below $10^{-12}$ bar or 1 kg are not compared. The test checks:

- that each partial pressure and dissolved mass of a species without S changes by less than 1 %;
- that the S2 partial pressure of the HCNSO network falls by 1 to 10 %, and that the dissolved S2 rises;
- that each partial pressure and dissolved mass of the HCNSO_sulfide network, S species included, changes by less than 1 %.

**How we know the right answer.** The [atmodeller changelog](https://github.com/ExPlanetology/atmodeller/blob/v2.1.1/CHANGELOG.md) gives 2 changes that act on these states:

- 2.1.0, Fixed: the S2 solubility laws with a sulfate part, such as `S2_basalt_boulliung23`, gave a third of the dissolved sulfur. With the fix, the dissolved sulfur rises by up to 3 times above about FMQ+1 (1 dex above the fayalite-magnetite-quartz (FMQ) buffer), where sulfate dominates, so less S stays in the gas.
- 2.0.0, Added: explicit phases (gas, silicate melt, silicate solid, metal and pure condensates), with mole fractions, activities and optional activity models.

The S bound comes from the first change. The HCNSO_sulfide network has no sulfate part, so the first change does not act on it: its S species change by less than 1 %, as the other species do. The 1 % bound for the other species is the measured size of the remaining change; it fits the second change, but atmodeller 2 has no option to switch the new melt description off, so this attribution is by elimination. In the HCNSO states of the test, H2S and SO2 fall by 1.3 to 1.7 % at melt fraction 0.2 and by about 4 % at melt fraction 1.0; the test does not assert them.

A wider set of 54 states, which the test does not run, gives the size of the change outside the 8 test states. It is a one-off measurement with both versions: the 3 networks, each at 18 settings (1000, 1800 and 3000 K, melt fractions 0.2 and 1.0, and O by budget, IW-2 or IW+2). All converge in both versions, and the largest changes relative to the 1.0.2 value are:

| Network | Partial pressure | Dissolved mass |
|---|---|---|
| HO | 0.30 % (H2, 3000 K, IW+2) | 0.048 % (H2, 1800 K) |
| HCO | 0.60 % (CH4, 3000 K, IW+2) | 0.44 % (CH4, 1800 K) |
| HCNSO | 8.1 % (S2, 3000 K, IW+2) | 8.0 % (S2, 3000 K, IW+2) |

atmodeller 2.1.0 and 2.1.1 give the same result for all 54 states to a relative $6.4\times10^{-14}$. With the default S2 law (HCNSO_sulfide), the same 18 settings give a largest change of 0.62 % (CH4 partial pressure, 1800 K, melt fraction 0.2, IW+2); the largest S2 change is 0.36 %. The gas chemistry and the IW buffer are not part of the change: without solubility laws the HO network gives the same result in 1.0.2 and 2.1.0 to a relative $3.1\times10^{-14}$, over the same 18 settings. The settings stop at IW+2; above it the sulfate part holds more of the dissolved sulfur, so the change can be larger there, and it is not measured.

**Why it matters.** The partial pressures set the surface pressure and the composition that the climate module receives. With an S2 law that has a sulfate part, the S2 change of up to 8 % at IW+2 moves sulfur from the atmosphere into the melt in oxidised runs. With the default S2 law, every species changes by less than 1 %.

![Relative change of each partial pressure from atmodeller 1.0.2 to 2.1.1 at 3000 K and IW+2](../../assets/validation/outgas_atmodeller_change_from_1_0_2.svg#only-light){ width="80%" }
![Relative change of each partial pressure from atmodeller 1.0.2 to 2.1.1 at 3000 K and IW+2](../../assets/validation/outgas_atmodeller_change_from_1_0_2_dark.svg#only-dark){ width="80%" }

**How to read the plot.** Each marker is the relative change of one partial pressure in one of the 6 states of the HO, HCO and HCNSO networks; the HCNSO_sulfide states are not plotted. The marker shape gives the network; a filled marker is the melt fraction 0.2 and a hollow marker the melt fraction 1.0. The grey band is the bound of $\pm$1 % for species without S, and the green band at S2 is the S2 bound of -10 to -1 %. The H2S and SO2 markers are context: the test does not assert them, and some sit outside both bands. A pass means that each marker of a species without S is in the grey band and each S2 marker is in the green band.

??? info "Test details"
    - Reference: atmodeller 1.0.2 results of the same states, stored in `tests/outgas/fixtures/atmodeller_1.0.2_states.csv`; the [atmodeller changelog](https://github.com/ExPlanetology/atmodeller/blob/v2.1.1/CHANGELOG.md).
    - Tolerance: relative change below 1 % for species without S and for every species of HCNSO_sulfide; S2 partial pressure change of HCNSO from -10 % to -1 %, dissolved S2 change above 0.
    - Test id: `tests/outgas/test_atmodeller_validation.py::test_change_from_atmodeller_1_0_2_is_the_documented_one` (the file runs in the slow tier of the nightly CI).
    - Command: `pytest -m reference_pinned tests/outgas/test_atmodeller_validation.py --validation-plots`

[^cite-hirschmann2021]: M. M. Hirschmann, *[Iron-wüstite revisited: A revised calibration accounting for variable stoichiometry and the effects of pressure](https://doi.org/10.1016/j.gca.2021.08.039)*, Geochimica et Cosmochimica Acta, 313, 74-84, 2021.
