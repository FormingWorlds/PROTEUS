# Validation: `src/proteus/outgas/atmodeller.py`

## What this page checks

atmodeller is a chemistry code that computes which gases form above a magma ocean and how much of each gas dissolves in the melt. This page checks the atmodeller wrapper, `proteus.outgas.atmodeller`: the part of PROTEUS that passes the element budgets, the fO2 and the planet and core masses to atmodeller and writes the result to the helpfile. The terms are defined below the list. Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. The page has 7 cases:

- the H, C, N and S budgets close on real atmodeller solves;
- atmodeller gets the same IW buffer as CALLIOPE;
- the partial pressures of 5 C-H-O atmospheres agree with those of FactSage 8.2, a separate commercial thermochemistry code;
- the surface pressure is the weight of the atmosphere over the mass below the surface;
- the result of atmodeller 2.1.1 differs from that of atmodeller 1.0.2 by a known amount, for a known cause;
- the IW offset falls at a known rate when escape leaves only a trace of oxygen;
- in a full run on trace oxygen:
    - only escape removes oxygen;
    - the offset falls at the rate of the case before, once the loss of H$_2$ is taken into account;
    - runs resumed from a stored row with the oxygen budget changed by a relative $k$ 10$^{-12}$, $k$ = 1 to 5 (called starts), stay within the solver tolerance of the unchanged run (the control start).

If one of these is wrong, the element budgets, or the atmosphere that the climate module receives, are wrong. Each case below says why the check exists, what it tests, how we know the right answer and why it matters. A box "Test details" ends each case.

The terms used on this page:

- **Helpfile**: the table of results that PROTEUS writes at each step (`runtime_helpfile.csv`).
- **fO2**, the oxygen fugacity: a measure of how oxidising the melt is, as an effective O2 pressure.
- **IW buffer**, the iron-wüstite buffer: the fO2 at which iron metal and FeO are in equilibrium. PROTEUS gives the fO2 as an offset from it.
- **dex**: the unit of an offset in log10; 1 dex is a factor of 10. The trace-oxygen cases give a rate as IW units per factor of 10 in the oxygen budget; the plot labels a factor of 10 a "decade".
- **Trace oxygen**: an oxygen budget below `outgas.mass_thresh` that atmodeller still uses as a mass constraint, under `planet.fO2_source = "from_O_budget"` and while H, C, N or S is above `outgas.mass_thresh`.

| Test id | Reference | Source page | Scope | Last compared |
|---|---|---|---|---|
| `tests/outgas/test_atmodeller_validation.py::test_element_budgets_close_across_temperature_and_redox` | Mass conservation of each element (conservation law) | n/a (conservation law) | 18 real atmodeller 2.1.1 solves with the default settings, at 1000 to 3500 K and IW-2, IW and IW+2: each solve converges, for H, C, N and S the gas, melt and condensed masses sum to the budget of the input row within relative 1e-6, and in at least 1 state graphite holds more than half of the C budget. | 2026-12-06 |
| `tests/outgas/test_atmodeller_validation.py::test_o2_target_follows_the_buffer_rule_from_500_to_12000_k` | Hirschmann (2021)[^cite-hirschmann2021], through CALLIOPE `OxygenFugacity('hirschmann')` | n/a (identity with the CALLIOPE buffer) | 27 real solves at 500 to 12000 K and IW-2, IW and IW+2: the O2 activity that the wrapper passes is the 1 bar IW plus the offset to 1e-12 dex (atmodeller's own buffer below 1000 K, CALLIOPE's from 1000 K up), and each solve converges. atmodeller's own buffer equals CALLIOPE's at 1000 to 8148 K to 1e-12 dex, and differs from it by the documented amounts at 300 to 700 K and above 8148 K to 0.005 dex. | 2026-12-06 |
| `tests/outgas/test_atmodeller_validation.py::test_partial_pressures_match_factsage_table_c1` | FactSage 8.2 partial pressures in Bower et al. (2025)[^cite-bower2025] | Table C1, p. 34 | 5 real solves of ideal-gas C-H-O atmospheres of an Earth without melt: the 18 printed partial pressures at 1400 K within 0.05 dex of FactSage, and H2O at 873 K within 0.01 dex. | 2026-12-06 |
| `tests/outgas/test_atmodeller_validation.py::test_surface_pressure_is_the_weight_of_the_atmosphere_over_the_mass_below` | Bower et al. (2025)[^cite-bower2025], Eq. 8 | Eq. 8, p. 19 | 7 real atmodeller 2.1.1 solves at 2500 K and IW+2 with the default settings: 6 dry states (H budgets of $1.6\times10^{20}$, $10^{22}$ and $5\times10^{22}$ kg, melt fractions 1 and 0.4) and 1 wet mantle (dissolved target $3\times10^{21}$ kg, $10^{22}$ kg of H, melt fraction 1). The surface pressure equals the weight of the atmosphere under the gravity of the dry interior plus the dissolved mass within relative 1e-9; each dry state solved again with a run's `M_planet` misses it by more than 1e-6. | 2026-12-08 |
| `tests/outgas/test_atmodeller_validation.py::test_change_from_atmodeller_1_0_2_is_the_documented_one` | atmodeller 1.0.2 results of the same states (stored); the atmodeller changelog for the cause of each change | n/a (documented change) | 8 standalone atmodeller 2.1.1 solves at 3000 K and IW+2: each partial pressure and dissolved mass of a species without S changes by less than 1 % from 1.0.2; with `S2_basalt_boulliung23` the S2 partial pressure falls by 1 to 10 % and the dissolved S2 rises; with the default S2 law every species changes by less than 1 %. | 2026-12-06 |
| `tests/integration/test_integration_o_trace_atmodeller.py::test_trace_oxygen_in_the_melt_sets_the_fall_of_the_iw_offset` | Sossi et al. (2023)[^cite-sossi2023], Eqs. 6, 7 and 11; analytic slope from H2O = H2 + ½ O2 at fixed pH2 and C(graphite) + ½ O2 = CO at unit carbon activity | PDF p. 6 (printed p. 5) of the HAL copy | Pins the fall of the IW offset per factor of 10 in the O budget under `from_O_budget`: the local slope of the solve against 1/(0.5 f_gas + 0.25 f_melt) to relative 5e-3 at the 1.0165e16 kg row and at 1e14 kg, and the trace limit 4 to 1e-3 at 1e11 kg. | 2026-12-12 |
| `tests/outgas/test_trace_oxygen_run_validation.py::test_only_escape_removes_oxygen_in_the_run_and_in_each_start` | Mass balance of the escape step; Sossi et al. (2023)[^cite-sossi2023] H2O law for the corrected rate | n/a (conservation law and the case above) | A stored 1 Earth-mass run to 5000 yr and 6 resumed starts: the O budget drops by exactly the logged escape share on each row, the rate corrected for the H2 loss lies in 3.4 to 4 units per factor of 10, and kicked starts differ from the control by less than relative 1e-4. | 2026-12-13 |

## Element budgets close on real solves

**Why this check exists.** The wrapper gives atmodeller one mass constraint for each element and writes the solved masses of each reservoir to the helpfile. If a budget is lost between the helpfile row and the constraint, or if a reservoir column misses a phase, the element budgets drift from one step to the next without an error message.

**What it tests.** The test runs atmodeller 2.1.1 through `calc_surface_pressures_atmodeller` with the default `outgas.atmodeller` settings, which include condensates. The states are a grid of 6 magma temperatures, 1000 to 3500 K, and 3 fO2 values, IW-2, IW and IW+2. Every state has a melt fraction of 1, also at 1000 K, where a run has little or no melt; the 1000 K states are in the grid because graphite forms in 2 of them. The budgets are $1.6\times10^{20}$ kg of H, $10^{20}$ kg of C, $4\times10^{18}$ kg of N and $3\times10^{20}$ kg of S. For each solve and each element $e$, the test checks:

- that the solve converges and gives a surface pressure above 0;
- that $|m_{e,\rm atm} + m_{e,\rm liquid} + m_{e,\rm condensed} - M_e| / M_e < 10^{-6}$, with the reservoir masses from the helpfile columns `{e}_kg_atm`, `{e}_kg_liquid` and `{e}_kg_condensed`, and the budget $M_e$ from `{e}_kg_total` of the input row;
- that in at least 1 state graphite holds more than half of the C budget, so that the condensed column takes part in the sum. At 1000 K graphite holds 87 % of the C budget at IW-2 and 94 % at IW; in the other states the condensed masses are below $10^{-24}$ of each budget.

**How we know the right answer.** Mass is conserved for each element, so the sum over the reservoirs must equal the budget. A converged solve meets this to much better than the tolerance: the measured errors are between $1.3\times10^{-16}$ and $7.6\times10^{-15}$; the largest is about 34 times the double-precision machine epsilon $2.2\times10^{-16}$.

**Why it matters.** The escape step and the next outgassing step read these columns. The wrapper checks closure against the constraint it passes to atmodeller on every solve of a run, with the same tolerance 1e-6, and raises an error when it fails. This test compares with the budget of the input row instead, so it also fails when a budget is lost before the solve.

![Relative closure error of the H, C, N and S budgets against magma temperature](../../assets/validation/outgas_atmodeller_element_closure.svg#only-light){ width="80%" }
![Relative closure error of the H, C, N and S budgets against magma temperature](../../assets/validation/outgas_atmodeller_element_closure_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x axis is the magma temperature in K; the y axis is the relative closure error, on a log scale and without a unit. Each point is the largest relative closure error at that temperature, over the 4 elements and the 3 fO2 values. An error below $10^{-12}$ is drawn at $10^{-12}$, because its value is round-off and differs between machines. The dashed line is the tolerance $10^{-6}$. A pass means that every point is below the dashed line.

??? info "Test details"
    - Reference: mass conservation of each element (conservation law).
    - Tolerance: relative 1e-6 on each element budget, at each of the 18 states; C in graphite above half of the C budget in at least 1 state.
    - Test id: `tests/outgas/test_atmodeller_validation.py::test_element_budgets_close_across_temperature_and_redox`
    - Command: `pytest -m reference_pinned tests/outgas/test_atmodeller_validation.py --validation-plots`

## One IW buffer for CALLIOPE and atmodeller

**Why this check exists.** The fO2 sets the speciation of H, C, N and S in the atmosphere. If atmodeller used a different IW buffer than CALLIOPE, the same `outgas.fO2_shift_IW` would give a different atmosphere with each module, and `fO2_shift_IW_derived` would not compare between them.

**What it tests.** The wrapper computes the fO2 with CALLIOPE, `OxygenFugacity(IW_BUFFER)` at 1 bar plus the offset, and passes it to atmodeller as a fixed O2 activity. `IW_BUFFER` is `'sastre27'`, the name of a CALLIOPE buffer that gives the value of the Hirschmann (2021) fit at 1 bar. Under `planet.fO2_source = "user_constant"` below 1000 K it takes atmodeller's own buffer at 1 bar instead. The test runs atmodeller 2.1.1 through `calc_surface_pressures_atmodeller` with the default settings and an H budget of $1.6\times10^{20}$ kg, at 9 temperatures from 500 to 12000 K, among them 8148 and 8149 K, and at IW-2, IW and IW+2. It checks:

- that the O2 activity passed to atmodeller differs from the value of that buffer (atmodeller's own at 500 K, CALLIOPE's from 1000 K up) by less than $10^{-12}$ dex;
- that each solve converges and gives a surface pressure above 0 (the wrapper then holds the solved O2 activity to the target to $10^{-6}$ dex);
- that atmodeller's own `IronWustiteBufferHirschmann` at 1 bar differs from CALLIOPE's buffer by less than $10^{-12}$ dex at 1000 to 8148 K;
- that atmodeller's own buffer is lower than CALLIOPE's by 1.50, 0.505 and 0.180 dex at 300, 500 and 700 K, and by 42.44 and 66.32 dex at 8149 and 12000 K, each to 0.005 dex.

**How we know the right answer.** CALLIOPE takes the buffer from Hirschmann (2021)[^cite-hirschmann2021], and atmodeller's own buffer is the same fit from 1000 to 8148 K. The passed activity must be the value of the buffer itself. The test compares it with CALLIOPE `OxygenFugacity('hirschmann')`, the fit itself; at 1 bar `'sastre27'` gives the same value. atmodeller's own buffer differs from CALLIOPE's in 2 temperature ranges:

- below 1000 K it changes to another form (its class `IronWustiteBufferHirschmann08`), which rests on the Fe-FeO data of O'Neill & Pownceby (1993)[^cite-oneillpownceby1993] from 833 K to 1184 K, while CALLIOPE extrapolates the 2021 fit below its calibrated range of 1000 to 3000 K; atmodeller's buffer is then lower, and the difference grows as the temperature falls;
- above 8148 K it changes to the branch of hexagonal close-packed iron.

The 5 asserted differences are values of the 2 codes, computed once and pinned; no third source gives them.

**Why it matters.** Because the wrapper passes CALLIOPE's value, a coupled run gets the same buffer with either outgassing module at every temperature under `"from_mantle_redox"`, and from 1000 K up under `"user_constant"`. Under `"user_constant"` below 1000 K, the fO2 of an atmodeller run is lower than that of a CALLIOPE run with the same offset, by 0.18 dex at 700 K. With atmodeller's own buffer above 8148 K, it would be lower by 42 dex at 8149 K. The helpfile column `fO2_shift_IW_derived` is the offset from CALLIOPE's buffer, so under `"user_constant"` below 1000 K it differs from the configured offset: 1.949 at 900 K for an offset of 2. A unit test pins this value: `tests/outgas/test_atmodeller_solve.py::test_the_offset_column_is_rewritten_only_where_atmodeller_holds_its_own_buffer`.

![log10 fO2 at IW against magma temperature from CALLIOPE and atmodeller, with the targets passed by the wrapper](../../assets/validation/outgas_atmodeller_iw_target.svg#only-light){ width="80%" }
![log10 fO2 at IW against magma temperature from CALLIOPE and atmodeller, with the targets passed by the wrapper](../../assets/validation/outgas_atmodeller_iw_target_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x axis is the magma temperature in K; the y axis is $\log_{10}$ of the fO2 at IW, with fO2 in bar. The solid line is CALLIOPE's IW buffer at 1 bar and the dashed line is atmodeller's own buffer. The circles are the O2 targets that the wrapper passed at IW (offset 0). A pass means that each circle sits on the solid line from 1000 K up and on the dashed line at 500 K. The dashed line leaves the solid line above 8148 K; the difference below 1000 K (0.505 dex at 500 K) is too small to see at this scale.

??? info "Test details"
    - Reference: Hirschmann (2021)[^cite-hirschmann2021], through CALLIOPE `OxygenFugacity('hirschmann')`.
    - Tolerance: 1e-12 dex on each passed target against the buffer of its temperature and on the 2 buffers at 1000 to 8148 K; 0.005 dex on the 5 buffer differences at 300, 500, 700, 8149 and 12000 K.
    - Test id: `tests/outgas/test_atmodeller_validation.py::test_o2_target_follows_the_buffer_rule_from_500_to_12000_k`
    - Command: `pytest -m reference_pinned tests/outgas/test_atmodeller_validation.py --validation-plots`

## Partial pressures against FactSage

**Why this check exists.** The other cases on this page test what the wrapper passes to atmodeller and what it writes back. They do not compare the atmosphere with an independent code. If the planet, the element budgets or the fO2 that the wrapper sets up were wrong, the partial pressures would be wrong while the element budgets still close.

**What it tests.** Bower et al. (2025)[^cite-bower2025] compare atmodeller with FactSage 8.2 for 5 C-H-O atmospheres in their Table C1. The test runs the same 5 cases through `calc_surface_pressures_atmodeller` under `planet.fO2_source = "user_constant"`. The planet is an Earth, with a mass of $5.9722\times10^{24}$ kg and a radius of $6.371\times10^{6}$ m, without melt (`Phi_global` = 0, so nothing dissolves). The gases are H2O, H2, O2, CO, CO2 and CH4, all ideal, and graphite can form. The H budget is a number of Earth oceans of $1.55\times10^{20}$ kg of H each, and the C budget follows from the C/H mass ratio:

| Temperature (K) | Offset from IW (dex) | H (oceans) | C/H (kg/kg) |
|---|---|---|---|
| 1400 | -2.0 | 3 | 1 |
| 1400 | +0.5 | 3 | 1 |
| 1400 | +2.0 | 1 | 0.1 |
| 1400 | +4.0 | 1 | 5 |
| 873 | 0 | 1 | 1 |

The test checks:

- that each of the 18 partial pressures that Table C1 prints for the 4 cases at 1400 K differs from the FactSage value by less than 0.05 dex;
- that the H2O partial pressure at 873 K differs from the FactSage value by less than 0.01 dex.

The table does not print O2, and it prints some entries as 0; these are not compared.

**How we know the right answer.** FactSage finds the equilibrium by a minimisation of the Gibbs energy with its own thermodynamic data, so it is independent of atmodeller. The table note gives the offset relative to an IW buffer from 2 calibrations, which atmodeller implements as its class `IronWustiteBufferHirschmann08`. Below 1000 K atmodeller's own buffer takes this form, and the wrapper passes atmodeller's own buffer there under `"user_constant"`. The 2 tolerances come from the reference:

- At 1400 K the FactSage atmospheres do not hold O2 at one buffer value. The FactSage fO2 values minus the offset spread over 0.057 dex in the 4 cases; these O2 values are in the test suite of atmodeller, not in the paper. The 1400 K rows test the gas chemistry to 0.05 dex and not better. For the smallest values the printed rounding is larger than this: 0.2 bar of CO2 at IW-2 is fixed only to 0.10 to 0.12 dex.
- At 873 K the printed digits fix each value to 0.004 dex, which sets the tolerance of 0.01 dex.

The largest measured offset at 1400 K is 0.042 dex, for CO2 at IW+0.5. At 873 K the offsets are -0.0027 dex for H2O, +0.0003 dex for H2 and +0.0002 dex for CH4. With CALLIOPE's buffer at 873 K, H2O is 0.030 dex above FactSage and the test fails.

**Why it matters.** The partial pressures set the surface pressure and the composition that the climate module receives. This case compares them with an independent code at 2 temperatures, and the 873 K row checks the buffer below 1000 K against a published result.

![Offset of each partial pressure of Table C1 from FactSage against the FactSage partial pressure](../../assets/validation/outgas_atmodeller_factsage_table_c1.svg#only-light){ width="80%" }
![Offset of each partial pressure of Table C1 from FactSage against the FactSage partial pressure](../../assets/validation/outgas_atmodeller_factsage_table_c1_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x axis is the FactSage partial pressure in bar, on a log scale; the y axis is the offset in dex. Each marker is one partial pressure of Table C1: $\log_{10}$ of the PROTEUS value over the FactSage value, against the FactSage value. The circles are the 18 entries at 1400 K and the diamonds the 3 entries at 873 K. The grey band is the tolerance at 1400 K, 0.05 dex on each side. A pass means that every circle is in the band and that the H2O diamond (18.3 bar) is less than 0.01 dex from 0.

**Known limit.** The paper's own atmodeller values differ from FactSage by at most 0.031 dex. atmodeller 2.1.1, through PROTEUS, differs from them by up to 0.039 dex (CO2 at 1400 K and IW+0.5), more than the rounding of the printed value in 15 of 21 entries. The wrapper does not cause this difference: it gives the result of atmodeller alone to $8\times10^{-15}$ dex, and atmodeller 1.0.2 gives the same values to 4 digits. Part of it is the form of the buffer. `IronWustiteBufferHirschmann08`, the buffer of the table note, is 0.020 dex above atmodeller's default buffer at 1400 K. With it, the largest difference among the entries outside the rounding of the printed value falls from 0.039 to 0.025 dex. The cause of the rest is not known.

??? info "Test details"
    - Reference: FactSage 8.2 partial pressures in Bower et al. (2025)[^cite-bower2025], Table C1, p. 34.
    - Tolerance: 0.05 dex on each of the 18 partial pressures at 1400 K; 0.01 dex on H2O at 873 K.
    - Test id: `tests/outgas/test_atmodeller_validation.py::test_partial_pressures_match_factsage_table_c1` (the file runs in the slow tier of the nightly CI).
    - Command: `pytest -m reference_pinned tests/outgas/test_atmodeller_validation.py --validation-plots`

## Surface pressure is the weight of the atmosphere

**Why this check exists.** atmodeller computes the surface pressure as the weight of the atmosphere, so the pressure scales with the gravity. The gravity comes from the planet mass that the wrapper passes, to which atmodeller adds the volatiles that dissolve in its solve. If the wrapper passed `M_planet`, which holds every element total, the dissolved volatiles would count twice, and the mass of the atmosphere, which is above the surface, would add to the gravity.

**What it tests.** The wrapper passes `M_int - M_dissolved_target` and the core mass `M_core`. Here `M_dissolved_target` is the dissolved volatile mass that `M_int` holds from the last structure solve; it is 0 with a dry mantle, so `M_int - M_dissolved_target` is the interior mass without its dissolved volatiles. The test runs atmodeller 2.1.1 through `calc_surface_pressures_atmodeller` with the default settings at 2500 K and IW+2. The states have a dry interior of $5.97\times10^{24}$ kg with a core mass fraction of 0.325, an H budget of $1.6\times10^{20}$, $10^{22}$ or $5\times10^{22}$ kg, and a melt fraction of 1 or 0.4. One more state has a wet mantle: `M_int` holds a dissolved target of $3\times10^{21}$ kg, at $10^{22}$ kg of H and a melt fraction of 1. For each state the test checks:

$$\left| \frac{P_\mathrm{surf}}{P_\mathrm{weight}} - 1 \right| < 10^{-9}, \qquad P_\mathrm{weight} = \frac{M_\mathrm{atm}\, G M_\mathrm{below}}{4 \pi R_\mathrm{int}^4},$$

with $M_\mathrm{atm}$ the sum of the element masses in the gas, $M_\mathrm{below}$ the dry interior mass plus the element masses in the melt, $R_\mathrm{int}$ the radius of the surface and $G$ the gravitational constant of SciPy, which atmodeller uses. The test then solves each of the 6 dry states again with `M_planet` as the interior mass. `M_planet` is `M_int` plus every element total, as a run computes it. The test checks that each of these surface pressures misses $P_\mathrm{weight}$ by more than $10^{-6}$, so the test tells the 2 masses apart.

**How we know the right answer.** Bower et al. (2025)[^cite-bower2025] give the surface pressure as $P = M_a g / (4 \pi R_s^2)$ (Eq. 8, p. 19). With $g = G M_\mathrm{below} / R_\mathrm{int}^2$ this is $P_\mathrm{weight}$. The mass below the surface holds the dissolved volatiles once and holds neither the atmosphere nor the condensates. The measured errors are round-off, below $10^{-14}$. With `M_planet` the errors are $2.3\times10^{-4}$ to $6.7\times10^{-2}$, the largest at $5\times10^{22}$ kg of H. The extra mass in `M_planet` is mostly oxygen: in each of the 6 dry states, 88 % of the element mass is the O that the solve derives from the buffer.

**Why it matters.** The surface pressure sets the climate solution and the escape rate. The wrapper repeats a check of this mass on every solve of a run: the planet mass of atmodeller must be the dry interior plus the dissolved mass, to relative 1e-9.

![Relative error of the surface pressure against the weight of the atmosphere, against the H budget](../../assets/validation/outgas_atmodeller_surface_pressure_weight.svg#only-light){ width="80%" }
![Relative error of the surface pressure against the weight of the atmosphere, against the H budget](../../assets/validation/outgas_atmodeller_surface_pressure_weight_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x axis is the H budget in kg; the y axis is the relative error of the surface pressure against $P_\mathrm{weight}$, without a unit. Both axes are on a log scale. The filled circles, on a solid line, are the larger error of the 2 melt fractions at each budget. The square is the wet-mantle state; at $10^{22}$ kg it covers the filled circle. The hollow circles, on a dotted line, are the errors with `M_planet`, again the larger of the 2 melt fractions. An error below $10^{-12}$ is drawn at $10^{-12}$, because its value is round-off and differs between machines. The dashed line is the tolerance $10^{-9}$. A pass means that every filled marker is below the dashed line and every hollow circle above $10^{-6}$.

**Known limit.** The test checks the weight of the atmosphere over the mass below the surface. It does not cover 3 effects:

- **Trapping.** When trapping is on (`outgas.trap_mode` `'front'` or `'layers'`), the volatiles that the freezing front buries in the solid mantle are withheld from the solve and are not in `M_int - M_dissolved_target`. At a given radius, the gravity and the surface pressure are then too low by a relative amount of about the trapped mass divided by `M_int`. For 1 Earth ocean of trapped water, $1.39\times10^{21}$ kg of H$_2$O (the $1.55\times10^{20}$ kg of H that the FactSage case calls an ocean), this is about $2\times10^{-4}$. The default, `trap_mode = 'none'`, buries nothing.
- **The gravity of the other modules.** CALLIOPE, AGNI, VULCAN and LavAtmos, among others, read the column `gravity`, $G M_\mathrm{int}/R_\mathrm{int}^2$, and JANUS computes the same value. It does not hold the mass that dissolves in the solve. With a dry mantle the gravity of atmodeller is higher by the dissolved mass divided by `M_int`: by $2.3\times10^{-4}$, 1.3 % and 5.8 % at the 3 H budgets of this case with a melt fraction of 1. [The gravity that the other modules read](../../Explanations/model.md#the-gravity-that-the-other-modules-read) gives the dissolved masses.
- **A noble gas outside the solve.** A noble gas of at most 1000 mol stays out of the solve. Its partial pressure is its weight and adds to the surface pressure. Its mixing ratio, its partial pressure over the surface pressure, is its share of the mass, not of the moles. When no solve runs, it is in the atmosphere at 0 bar. [The mixing ratio of a noble gas outside the solve](../../Explanations/model.md#the-mixing-ratio-of-a-noble-gas-outside-the-solve) gives the measured size, which matters only for an atmosphere of the order of $10^4$ mol or less.

??? info "Test details"
    - Reference: Bower et al. (2025)[^cite-bower2025], Eq. 8, p. 19, with the gravity of the mass below the surface.
    - Tolerance: relative 1e-9 on the surface pressure of each of the 7 states; above 1e-6 for each of the 6 dry states solved with `M_planet`.
    - Test id: `tests/outgas/test_atmodeller_validation.py::test_surface_pressure_is_the_weight_of_the_atmosphere_over_the_mass_below` (the file runs in the slow tier of the nightly CI).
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

The S bound comes from the first change. The HCNSO_sulfide network has no sulfate part, so the first change does not act on it: its S species change by less than 1 %, as the other species do. The 1 % bound for the other species is the measured size of the remaining change.

**Why it matters.** The partial pressures set the surface pressure and the composition that the climate module receives. With an S2 law that has a sulfate part, the S2 change of up to 8 % in the test states moves sulfur from the atmosphere into the melt in oxidised runs. With the default S2 law, every species of the test states changes by less than 1 %.

![Relative change of each partial pressure from atmodeller 1.0.2 to 2.1.1 at 3000 K and IW+2](../../assets/validation/outgas_atmodeller_change_from_1_0_2.svg#only-light){ width="80%" }
![Relative change of each partial pressure from atmodeller 1.0.2 to 2.1.1 at 3000 K and IW+2](../../assets/validation/outgas_atmodeller_change_from_1_0_2_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x axis names the gas; the y axis is the change in %. Each marker is the relative change of one partial pressure in one of the 6 states of the HO, HCO and HCNSO networks; the HCNSO_sulfide states are not plotted. The marker shape gives the network; a filled marker is the melt fraction 0.2 and a hollow marker the melt fraction 1.0. The grey band is the bound of $\pm$1 % for species without S, and the green band at S2 is the S2 bound of -10 to -1 %. The H2S and SO2 markers are context: the test does not assert them, and some sit outside both bands. A pass means that each marker of a species without S is in the grey band and each S2 marker is in the green band.

**Known limit.** The remaining change of the species without S fits the explicit phases of atmodeller 2.0.0 (the second change above), but atmodeller 2 has no option to switch the explicit phases off, so this attribution is by elimination. In the HCNSO states of the test, H2S and SO2 fall by 1.3 to 1.7 % at melt fraction 0.2 and by about 4 % at melt fraction 1.0; the test does not assert them.

??? info "Test details"
    - Reference: atmodeller 1.0.2 results of the same states, stored in `tests/outgas/fixtures/atmodeller_1.0.2_states.csv`; the [atmodeller changelog](https://github.com/ExPlanetology/atmodeller/blob/v2.1.1/CHANGELOG.md).
    - Tolerance: relative change below 1 % for species without S and for every species of HCNSO_sulfide; S2 partial pressure change of HCNSO from -10 % to -1 %, dissolved S2 change above 0.
    - Test id: `tests/outgas/test_atmodeller_validation.py::test_change_from_atmodeller_1_0_2_is_the_documented_one` (the file runs in the slow tier of the nightly CI).
    - Command: `pytest -m reference_pinned tests/outgas/test_atmodeller_validation.py --validation-plots`

## How fast the oxygen fugacity falls with trace oxygen

**Why this check exists.** With `planet.fO2_source = "from_O_budget"`, the oxygen budget sets the oxygen fugacity (fO2), and escape can take that budget far below `outgas.mass_thresh` ([When escape drains the oxygen budget](../../Explanations/outgas.md#when-escape-drains-the-oxygen-budget)). The derived IW offset then falls fast. This case checks that the fall has a known physical cause and size. A solve that loses the dissolved oxygen fails the test, and so does one that loses the oxygen in the gas.

**What it tests.** The test takes the last row of a 1 Earth-mass run at 3703 K with an H$_2$ atmosphere of 0.113 bar. It sets the oxygen budget $M_\mathrm{O}$ to values from 1.0165 $\times$ 10$^{16}$ kg down to 10$^{8}$ kg and runs the atmodeller solve on each. The slope $s = \mathrm{d}\,\Delta\mathrm{IW} / \mathrm{d}\log_{10} M_\mathrm{O}$, with $\Delta$IW the offset in log$_{10}$ units, comes from 2 solves at $M_\mathrm{O}/1.01$ and $1.01\,M_\mathrm{O}$. The test checks:

- $s$ against $1 / (0.5 f_\mathrm{gas} + 0.25 f_\mathrm{melt})$ at the row and at 10$^{14}$ kg, to a relative 5 $\times$ 10$^{-3}$, with $f_\mathrm{gas}$ and $f_\mathrm{melt}$ the shares of the oxygen in the gas and in the melt, taken from the solve;
- $s$ against 4 at 10$^{11}$ kg, to an absolute 10$^{-3}$;
- that the formula gives less than 3.5 at the row, so the gas share counts there;
- that the carbon activity of graphite is 1 in each of the 6 solves.

**How we know the right answer.** Water in the gas follows H$_2$O = H$_2$ + ½ O$_2$. The H$_2$ pressure does not change with the oxygen, so the water fugacity $f_\mathrm{H_2O}$ scales as fO$_2^{1/2}$. Water dissolves in the melt as OH, and its concentration scales as $f_\mathrm{H_2O}^{1/2}$: this follows from Eqs. 6 and 7 of Sossi et al. (2023)[^cite-sossi2023]. The law that atmodeller uses here, `H2O_peridotite_sossi23`, is the H$_2$O term of their Eq. 11, with 647 ppmw bar$^{-1/2}$. So the oxygen in the melt scales as fO$_2^{1/4}$, apart from the dissolved CO: its law, `CO_basalt_yoshioka19`, scales as $f_\mathrm{CO}^{0.8}$, so as fO$_2^{0.4}$ over graphite. At the row the dissolved CO holds 0.36 % of the oxygen, and counting it at 0.4 lowers the slope of the formula by 0.18 %, within the tolerance. Nearly all the oxygen in the gas is in CO: at the row, CO is about 2.5 $\times$ 10$^6$ times more abundant than H$_2$O by partial pressure. Graphite is present in the 6 solves of the curve, with a carbon activity of 1, so C(graphite) + ½ O$_2$ = CO also gives a CO pressure that scales as fO$_2^{1/2}$. Summed over the 2 parts, $s = 1 / (0.5 f_\mathrm{gas} + 0.25 f_\mathrm{melt})$. When nearly all the oxygen is in the melt, $s$ is 4. In the solves, the melt holds 81 % of the oxygen at the row and more than 99.99 % below 10$^{12}$ kg.

**Why it matters.** This slope is how the IW offset of a run on trace oxygen falls with each escape step. A solve without dissolved oxygen would give 2, and a run would then reach a given offset after a much larger loss of oxygen.

**Known limit.** The trace limit 4 follows from the exponent ½ of the solubility law. The free fit of Sossi et al. (2023) Eq. 4 gives an exponent of 0.47 $\pm$ 0.02, which would give a limit of 4.26. Without graphite, the carbon budget fixes the CO pressure, and the formula does not hold where the gas holds a large share of the oxygen. The check uses one atmospheric state; it does not test other temperatures or H$_2$ pressures.

![Fall of the IW offset per factor of 10 in the oxygen budget against the oxygen budget](../../assets/validation/outgas_trace_oxygen_sieverts.svg#only-light){ width="80%" }
![Fall of the IW offset per factor of 10 in the oxygen budget against the oxygen budget](../../assets/validation/outgas_trace_oxygen_sieverts_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is log$_{10}$ of the oxygen budget in kg. The y-axis is the slope $s$, the fall of the IW offset per factor of 10 in the oxygen budget. The solid line with dots is the formula with $f_\mathrm{gas}$ from 6 solves. The dashed line is the trace limit 4. The hollow squares are the slopes of the solve at the 3 checked budgets. A pass means that each square sits on the solid line, and the square at 10$^{11}$ kg on the dashed line.

??? info "Test details"
    - Reference: Sossi et al. (2023), Eqs. 6, 7 and 11, read on PDF page 6 (printed page 5) of the HAL author copy (insu-03947011); analytic slope from H2O = H2 + ½ O2 at fixed pH2 and C(graphite) + ½ O2 = CO at unit carbon activity.
    - Tolerance: relative 5e-3 on the slope at the row and at 1e14 kg; absolute 1e-3 on the slope 4 at 1e11 kg.
    - Test id: `tests/integration/test_integration_o_trace_atmodeller.py::test_trace_oxygen_in_the_melt_sets_the_fall_of_the_iw_offset`
    - Command: `pytest -m reference_pinned tests/integration/test_integration_o_trace_atmodeller.py --validation-plots`

## Trace oxygen in a coupled run

**Why this check exists.** The check above holds the atmosphere fixed, but in a run escape removes H$_2$ with the oxygen, and the escape step, the outgassing solve and the interior solver act on each other. This case checks a full run that crosses `outgas.mass_thresh` and goes on with oxygen as a trace mass in the solve. A step other than escape that changes the oxygen budget fails the test, and so does a run whose starts differ from the control by more than the solver tolerance.

The terms of this case:

- **Escape share**: see [What escape does to the element totals](../../Explanations/outgas.md#what-escape-does-to-the-element-totals); the step writes it to the log.
- **Start**: a run resumed from a stored row of another run. The control start resumes the row unchanged; a kicked start first multiplies the oxygen budget by 1 + $k$ 10$^{-12}$.

**What it tests.** The test reads a stored 1 Earth-mass run with atmodeller, `planet.fO2_source = "from_O_budget"`, `outgas.mass_thresh` = 10$^{16}$ kg and energy-limited ZEPHYRUS escape at an efficiency of 0.1. The run starts at a magma temperature of 4066 K, a surface pressure of 7.10 bar and IW$-$9.70, and runs to 5000 yr. 6 starts resume it from the row at 2310.5 yr and run to 2641 yr: a control, and 5 starts with the oxygen budget of that row times 1 + $k$ 10$^{-12}$, $k$ = 1 to 5. The test checks:

- on each row with an oxygen escape share in the log, the oxygen budget drops by exactly that share, and no other row changes it, in the run (448 rows) and in each start;
- the budget crosses `outgas.mass_thresh` on the first row after 2310.5 yr (at 2327.7 yr, IW$-$20.12 and 0.107 bar), and the step of the surface pressure there ($-$4.51 %) lies inside the range of the 10 steps before it ($-$5.46 to $-$3.95 %);
- from the crossing to 3000 yr the offset falls by less than 3.4 units per factor of 10 in oxygen (2.62), and by 3.4 to 4 units (3.89) once 2 units per factor of 10 in H$_2$ pressure are added back; the H$_2$ pressure falls by a factor of 79.4;
- after 3000 yr the oxygen falls only on the rows whose atmosphere starts above `outgas.mass_thresh` (9 rows), and the escape step cap acts on more than 95 % of the rows from the crossing to 3000 yr (307 of 311);
- the control start matches the run on their common rows before the final step. Each kick changes the oxygen budget at the first resumed step. From that step up to but excluding the last row, the relative differences in oxygen budget and surface pressure and the absolute difference in IW offset stay below `outgas.solver_rtol` ($10^{-4}$).

**How we know the right answer.**

- Mass balance: trapping, rock vapour and accretion are off in this run, so only escape removes oxygen. The escape step logs the drop it writes, so a step other than escape that changes the oxygen budget breaks the equality.
- The H$_2$O law of the case above: the dissolved oxygen scales as $f_\mathrm{H_2O}^{1/2}$ and $f_\mathrm{H_2O}$ as $p_\mathrm{H_2}\,$fO$_2^{1/2}$, so at a fixed dissolved oxygen the offset rises by 2 units per factor of 10 that $p_\mathrm{H_2}$ falls. With that term added back the rate must lie in the 3.4 to 4 of the fixed atmosphere.
- The control reproduces the common rows before the final step, so a difference between a kicked start and the control comes from the kick. The starts stay within the solver tolerance of the control. The kicks grow to at most a relative 7.0 $\times$ 10$^{-7}$ in the oxygen budget, 2.5 $\times$ 10$^{-6}$ units in the offset and a relative 2.8 $\times$ 10$^{-5}$ in the surface pressure; the spread is not proportional to $k$. It appears at the first row whose step size differs from the control, and the rows are compared by index while their times differ by up to a relative 1.0 $\times$ 10$^{-7}$.

**Why it matters.** In the 672 yr from the crossing to 3000 yr the offset falls by 7.8 IW units. A step that lost oxygen outside escape would break the mass balance, and a solve that let a small change grow would break the bound on the starts.

**Known limit.**

- It is one run of one planet, and the starts cover 2310.5 to 2641 yr.
- The escape step cap (`escape.step_max_frac` = 0.5) limits escape on nearly every trace row, so the cap, not the escape rate, sets the times of the run. The rates per factor of 10 in oxygen do not depend on time.
- The run never reaches 10$^6$ kg of oxygen, so it does not test the status 19 stop. Unit tests in `tests/test_proteus.py` and `tests/utils/test_terminate.py` cover that stop.
- The test does not bound how much the run amplifies the kick of a start: a tolerance of 10$^{-4}$ on a kick of 10$^{-12}$ allows an amplification of up to about 10$^{8}$.
- The test reads stored rows, so it checks the code that wrote them (the commit in the field `run.commit` of the data file), not the code under test, until the run is stored again. The integration tests in `tests/integration/test_integration_o_trace_atmodeller.py` run the outgassing step of the code under test on the stored rows of the 1 and 10 Earth-mass cases. The unit tests in `tests/escape/test_o_trace_constraint.py` run its escape step on the 1 Earth-mass row.

![Oxygen budget and IW offset against time in a 1 Earth-mass run](../../assets/validation/outgas_trace_oxygen_run.svg#only-light){ width="80%" }
![Oxygen budget and IW offset against time in a 1 Earth-mass run](../../assets/validation/outgas_trace_oxygen_run_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the time in years. The upper panel gives the oxygen budget `O_kg_total` in kg on a log scale; the dashed line is `outgas.mass_thresh`, 10$^{16}$ kg. The lower panel gives $\Delta$IW, the derived IW offset in log$_{10}$ units. Near 2300 yr the budget falls steeply to the dashed line. From the crossing to 3000 yr oxygen is a trace mass in the solve: the budget falls by about 3 factors of 10 and $\Delta$IW by 7.8 units; after 3000 yr both lines are flat, because escape removes little oxygen. The plot gives the run for context only and draws none of the asserted quantities; a pass means that the mass balance, the corrected rate (3.4 to 4 units per factor of 10) and the bound on the starts hold.

??? info "Test details"
    - Reference: mass balance of the escape step; the H$_2$O law of Sossi et al. (2023)[^cite-sossi2023] (exponent ½) with the case above for the band 3.4 to 4; `outgas.solver_rtol` for the starts.
    - Tolerance: exact equality on the mass balance; 3.4 to 4 units per factor of 10 on the corrected rate; 10$^{-4}$ on the starts.
    - Test ids: `tests/outgas/test_trace_oxygen_run_validation.py::test_only_escape_removes_oxygen_in_the_run_and_in_each_start` (with the plot), `::test_the_offset_falls_at_the_fixed_atmosphere_rate_once_the_h2_term_is_taken_out`, `::test_escape_is_capped_on_the_trace_rows_and_stops_below_the_threshold`, `::test_the_resumed_starts_repeat_the_run_and_stay_within_the_solver_tolerance`
    - Data: `tests/data/trace_oxygen/earth_mass_run.npz`, written by `tools/verification/trace_oxygen/store_run.py`; the file names the commit of each run. To make the data again:
        1. Run `proteus start --offline -c tools/verification/trace_oxygen/earth_mass_run.toml`. The config runs AGNI with `chemistry = "eq"`, so FastChem and `FC_DIR` must be present.
        2. Copy the run through row 133 (count from 0) into each of the folders `s0` to `s5` under one directory. Include the restart files for that row. For each folder, let $k$ be the digit after `s`. In that folder, multiply `O_kg_total` on that row by $1 + k \times 10^{-12}$.
        3. Make a copy of the config for each start. Set `params.out.path` to its folder and `params.stop.time.maximum` to 2640 yr. For the control, save the config as `s0.toml` and run `proteus start --offline -r -c s0.toml`. Repeat with the corresponding config for each of the other starts.
        4. Run `python tools/verification/trace_oxygen/store_run.py RUN_DIR STARTS_DIR NPZ`.
    - Command: `pytest tests/outgas/test_trace_oxygen_run_validation.py --validation-plots`

[^cite-hirschmann2021]: M. M. Hirschmann, *[Iron-wüstite revisited: A revised calibration accounting for variable stoichiometry and the effects of pressure](https://doi.org/10.1016/j.gca.2021.08.039)*, Geochimica et Cosmochimica Acta, 313, 74-84, 2021. [SciX](https://scixplorer.org/abs/2021GeCoA.313...74H/abstract).

[^cite-oneillpownceby1993]: H. St. C. O'Neill, M. I. Pownceby, *[Thermodynamic data from redox reactions at high temperatures. I. An experimental and theoretical assessment of the electrochemical method using stabilized zirconia electrolytes, with revised values for the Fe-"FeO", Co-CoO, Ni-NiO and Cu-Cu$_2$O oxygen buffers, and new data for the W-WO$_2$ buffer](https://doi.org/10.1007/BF01046533)*, Contributions to Mineralogy and Petrology, 114, 296-314, 1993. [SciX](https://scixplorer.org/abs/1993CoMP..114..296O/abstract).
[^cite-bower2025]: D. J. Bower, M. A. Thompson, K. Hakim, M. Tian, P. A. Sossi, *[Diversity of low-mass planet atmospheres in the C-H-O-N-S-Cl system with interior dissolution, nonideality, and condensation: application to TRAPPIST-1e and sub-Neptunes](https://doi.org/10.3847/1538-4357/ae1479)*, The Astrophysical Journal, 995, 59, 2025. [SciX](https://scixplorer.org/abs/2025ApJ...995...59B/abstract).
[^cite-sossi2023]: P. A. Sossi, P. M. E. Tollan, J. Badro, D. J. Bower, *[Solubility of water in peridotite liquids and the prevalence of steam atmospheres on rocky planets](https://doi.org/10.1016/j.epsl.2022.117894)*, Earth and Planetary Science Letters, 601, 117894, 2023. [SciX](https://scixplorer.org/abs/2023E%26PSL.60117894S/abstract).
