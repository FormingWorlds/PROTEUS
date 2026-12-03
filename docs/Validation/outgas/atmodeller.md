# Validation: `src/proteus/outgas/atmodeller.py`

## What this page checks

This page checks how the atmodeller wrapper, `proteus.outgas.atmodeller`, splits the mass of each gas species into the masses of its elements. Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. If this split is wrong, the element budgets of H, C, N, S and O in each reservoir are wrong. Each case below says why the check exists, what it tests, how we know the right answer and why it matters. A box "Test details" ends each case. The `reference_pinned` marker is registered in `pyproject.toml`.

| Test id | Reference | Source page | Scope |
|---|---|---|---|
| `tests/outgas/test_atmodeller_validation.py::test_element_budgets_close_across_temperature_and_redox` | Mass conservation of each element (conservation law) | n/a (conservation law) | 15 real atmodeller 2.1.1 solves with the default settings, at 1500 to 3500 K and IW-2, IW and IW+2: each solve converges, and for H, C, N and S the gas, melt and condensed masses sum to the budget of the input row within relative 1e-6. |
| `tests/outgas/test_atmodeller_validation.py::test_o2_target_is_calliope_iw_from_500_to_12000_k` | Hirschmann (2021)[^cite-hirschmann2021], through CALLIOPE `OxygenFugacity('hirschmann')` | n/a (identity with the CALLIOPE buffer) | 27 real solves at 500 to 12000 K and IW-2, IW and IW+2: the O2 activity that the wrapper passes is CALLIOPE's IW at 1 bar plus the offset to 1e-12 dex, and each solve converges. atmodeller's own Hirschmann buffer equals CALLIOPE's at 1000 to 8148 K to 1e-12 dex. |
| `tests/outgas/test_atmodeller_validation.py::test_change_from_atmodeller_1_0_2_is_the_documented_one` | atmodeller 1.0.2 results of the same states (stored); the atmodeller changelog for the cause of each change | n/a (documented change) | 6 standalone atmodeller 2.1.1 solves at 3000 K and IW+2: each partial pressure and dissolved mass of a species without S changes by less than 1 % from 1.0.2; the S2 partial pressure falls by 1 to 10 % and the dissolved S2 rises. |
| `tests/outgas/test_atmodeller.py::test_water_split_matches_closed_form_mass_fractions` | IUPAC atomic masses (https://iupac.qmul.ac.uk/AtWt/); the per-element mass fraction of a molecule is an analytic identity | n/a (closed form) | Pins the species-to-element mass split for water: the oxygen mass fraction of H2O is `m_O / (2 m_H + m_O) = 0.88809` and the hydrogen fraction is the complement `0.11191`. A discrimination guard rules out a naive equal (0.5/0.5) split. Also pins mass conservation (the split sums back to the species mass) and that the helper writes the reservoir split (`{e}_kg_atm`) but not the escape-owned `{e}_kg_total`. |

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

**What it tests.** The wrapper computes the O2 fugacity with CALLIOPE, `OxygenFugacity('hirschmann')` at 1 bar plus the offset, and passes it to atmodeller as a fixed O2 activity. The test runs atmodeller 2.1.1 through `calc_surface_pressures_atmodeller` with the default settings and an H budget of $1.6\times10^{20}$ kg, at 9 temperatures from 500 to 12000 K, among them 8148 and 8149 K, and at IW-2, IW and IW+2. It checks:

- that the O2 activity passed to atmodeller differs from CALLIOPE's value by less than $10^{-12}$ dex;
- that each solve converges and gives a surface pressure above 0 (the wrapper then holds the solved O2 activity to the target to $10^{-6}$ dex);
- that atmodeller's own `IronWustiteBufferHirschmann` at 1 bar differs from CALLIOPE's buffer by less than $10^{-12}$ dex at 1000 to 8148 K.

**How we know the right answer.** Both codes take the buffer from Hirschmann (2021)[^cite-hirschmann2021]. The passed activity must be the CALLIOPE value itself.

**Why it matters.** The 2 buffers are not equal everywhere. Below 1000 K they differ by up to 0.51 dex (0.18 dex at 700 K). Above 8148 K atmodeller's own buffer falls by 42 dex at 8149 K and by 66 dex at 12000 K. Because the wrapper passes CALLIOPE's value, a coupled run gets the same buffer with either outgassing module at every temperature.

![log10 fO2 at IW against magma temperature from CALLIOPE and atmodeller, with the targets passed by the wrapper](../../assets/validation/outgas_atmodeller_iw_target.svg#only-light){ width="80%" }
![log10 fO2 at IW against magma temperature from CALLIOPE and atmodeller, with the targets passed by the wrapper](../../assets/validation/outgas_atmodeller_iw_target_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The solid line is CALLIOPE's IW buffer at 1 bar and the dashed line is atmodeller's own buffer. The circles are the O2 targets that the wrapper passed at IW (offset 0). A pass means that each circle sits on the solid line. The dashed line leaves the solid line above 8148 K; the 0.5 dex difference below 1000 K is too small to see at this scale.

??? info "Test details"
    - Reference: Hirschmann (2021)[^cite-hirschmann2021], through CALLIOPE `OxygenFugacity('hirschmann')`.
    - Tolerance: 1e-12 dex on each passed target and on the 2 buffers at 1000 to 8148 K.
    - Test id: `tests/outgas/test_atmodeller_validation.py::test_o2_target_is_calliope_iw_from_500_to_12000_k`
    - Command: `pytest -m reference_pinned tests/outgas/test_atmodeller_validation.py --validation-plots`

## Change from atmodeller 1.0.2

**Why this check exists.** The wrapper moves from atmodeller 1.0.2 to 2.1.1, so a run gives a different atmosphere from the same inputs. This case states how large the change is and which change in atmodeller causes it, so a difference between an old and a new run has a known source.

**What it tests.** The test solves 8 states with atmodeller 2.1.1 directly, the way the stored 1.0.2 results were made: an Earth-mass planet at 3000 K and IW+2, melt fractions 0.2 and 1.0, and 4 networks (HO; HCO; HCNSO with N2, NH3, S2, SO2 and H2S; HCNSO_sulfide). The solubility laws are the defaults of the wrapper, except S2 in the HCNSO network: it uses `S2_basalt_boulliung23`, which has a sulfide and a sulfate part. HCNSO_sulfide is the HCNSO network with the default S2 law, `S2_sulfide_basalt_boulliung23`, which has no sulfate part. The budgets are $1.55\times10^{20}$ kg of H, $10^{20}$ kg of C, $3\times10^{18}$ kg of N and $5\times10^{19}$ kg of S. The 1.0.2 values are in `tests/outgas/fixtures/atmodeller_1.0.2_states.csv`, from atmodeller 1.0.2 at https://github.com/FormingWorlds/atmodeller/commit/77e81aac5147bad7eec727fba5b299e055db2d4d . Values below $10^{-12}$ bar or 1 kg are not compared. The test checks:

- that each partial pressure and dissolved mass of a species without S changes by less than 1 %;
- that the S2 partial pressure of the HCNSO network falls by 1 to 10 %, and that the dissolved S2 rises;
- that each partial pressure and dissolved mass of the HCNSO_sulfide network, S species included, changes by less than 1 %.

**How we know the right answer.** The atmodeller changelog (https://github.com/ExPlanetology/atmodeller/blob/v2.1.1/CHANGELOG.md) gives 2 changes that act on these states:

- 2.1.0, Fixed: the sulfate solubility laws of Boulliung and Wood gave a third of the dissolved sulfur. With the fix, the dissolved sulfur rises by up to 3 times above about FMQ+1, where sulfate dominates, so less S stays in the gas.
- 2.0.0, Added: explicit phases (gas, silicate melt, silicate solid, metal and pure condensates), with mole fractions, activities and optional activity models.

The S bound comes from the first change. The HCNSO_sulfide network has no sulfate part, so the first change does not act on it: its S species change by less than 1 %, as the other species do. The 1 % bound for the other species is the measured size of the remaining change; it fits the second change, but atmodeller 2 has no option to switch the new melt description off, so this attribution is by elimination. The gas chemistry and the IW buffer are not part of the change: without solubility laws the HO network gives the same result in 1.0.2 and 2.1.0 to a relative $3.1\times10^{-14}$, over the same 18 temperature, melt and oxygen settings.

Over 54 states (the 3 networks at 1000, 1800 and 3000 K, melt fractions 0.2 and 1.0, and O by budget, IW-2 or IW+2), all converge in both versions, and the largest relative changes are:

| Network | Partial pressure | Dissolved mass |
|---|---|---|
| HO | 0.30 % (H2, 3000 K, IW+2) | 0.048 % (H2, 1800 K) |
| HCO | 0.60 % (CH4, 3000 K, IW+2) | 0.44 % (CH4, 1800 K) |
| HCNSO | 8.1 % (S2, 3000 K, IW+2) | 7.4 % (S2, 3000 K, IW+2) |

atmodeller 2.1.0 and 2.1.1 give the same result for all 54 states to a relative $6.4\times10^{-14}$. With the default S2 law (HCNSO_sulfide), the same 18 settings give a largest change of 0.62 % (CH4 partial pressure, 1800 K, melt fraction 0.2, IW+2); the largest S2 change is 0.36 %.

**Why it matters.** The partial pressures set the surface pressure and the composition that the climate module receives. With an S2 law that has a sulfate part, the S2 change of up to 8 % moves sulfur from the atmosphere into the melt in oxidised runs. With the default S2 law, every species changes by less than 1 %.

![Relative change of each partial pressure from atmodeller 1.0.2 to 2.1.1 at 3000 K and IW+2](../../assets/validation/outgas_atmodeller_change_from_1_0_2.svg#only-light){ width="80%" }
![Relative change of each partial pressure from atmodeller 1.0.2 to 2.1.1 at 3000 K and IW+2](../../assets/validation/outgas_atmodeller_change_from_1_0_2_dark.svg#only-dark){ width="80%" }

**How to read the plot.** Each marker is the relative change of one partial pressure in one of the 6 states of the HO, HCO and HCNSO networks; the HCNSO_sulfide states are not plotted. The marker shape gives the network; a filled marker is the melt fraction 0.2 and a hollow marker the melt fraction 1.0. The grey band is the bound of $\pm$1 % for species without S, and the green band at S2 is the S2 bound of -10 to -1 %. A pass means that each marker of a species without S is in the grey band and each S2 marker is in the green band.

??? info "Test details"
    - Reference: atmodeller 1.0.2 results of the same states, stored in `tests/outgas/fixtures/atmodeller_1.0.2_states.csv`; the atmodeller changelog, https://github.com/ExPlanetology/atmodeller/blob/v2.1.1/CHANGELOG.md .
    - Tolerance: relative change below 1 % for species without S and for every species of HCNSO_sulfide; S2 partial pressure change of HCNSO from -10 % to -1 %, dissolved S2 change above 0.
    - Test id: `tests/outgas/test_atmodeller_validation.py::test_change_from_atmodeller_1_0_2_is_the_documented_one` (marked `slow`; it runs in the nightly tier).
    - Command: `pytest -m reference_pinned tests/outgas/test_atmodeller_validation.py --validation-plots`

## Element mass fractions of water

**Why this check exists.** Each species mass must go to its elements by mass fraction. An equal split between the elements, or a split that loses mass, gives wrong element budgets without an error message.

**What it tests.** For a molecule, the mass fraction of element $e$ is $f_e = n_e m_e / \sum_i n_i m_i$, with $n_i$ the number of atoms and $m_i$ the atomic masses. For water the oxygen fraction is 0.88809 and the hydrogen fraction 0.11191. The test splits a mass of water with `_populate_volatile_element_reservoirs` and checks:

- the oxygen and hydrogen masses against these fractions;
- that the hydrogen mass is more than 0.3 of the water mass away from an equal 0.5 split;
- that the 2 element masses sum back to the water mass;
- that the helper writes `{e}_kg_atm` but not `{e}_kg_total`, which the escape step owns.

**How we know the right answer.** The mass fraction of an element in a molecule is a closed-form identity; with the IUPAC atomic masses it gives 0.88809 for oxygen in water.

**Why it matters.** The atmodeller wrapper calls `_populate_volatile_element_reservoirs` after each solve to fill the element reservoirs `{e}_kg_atm`, `_kg_liquid` and `_kg_solid`; the escape step reads `{e}_kg_atm`.

![Mass fractions of O and H after the split of a water inventory](../../assets/validation/outgas_atmodeller_water_split.svg#only-light){ width="80%" }
![Mass fractions of O and H after the split of a water inventory](../../assets/validation/outgas_atmodeller_water_split_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The bars are the asserted O and H masses that `_populate_volatile_element_reservoirs` gives, divided by the 4e21 kg of water. The hollow squares are the closed-form mass fractions 0.88809 and 0.11191, asserted to relative 1e-4. The dashed line is the equal split, which the test rejects. A pass means that each square sits on the top of its bar.

??? info "Test details"
    - Reference: IUPAC atomic masses (https://iupac.qmul.ac.uk/AtWt/); the per-element mass fraction of a molecule (closed form).
    - Tolerance: relative 1e-4 on the fractions 0.88809 and 0.11191; relative 1e-12 on the sum.
    - Test id: `tests/outgas/test_atmodeller.py::test_water_split_matches_closed_form_mass_fractions`
    - Command: `pytest -m reference_pinned tests/outgas/test_atmodeller.py --validation-plots`

## Re-derivation note

For a molecule with `n_e` atoms of element `e` and constituent atomic masses
`m_i`, the element's mass fraction is

```
f_e = n_e * m_e / sum_i (n_i * m_i)
```

For H2O (`m_H = 1.008e-3`, `m_O = 15.999e-3` kg/mol):

```
f_O = 15.999 / (2 * 1.008 + 15.999) = 15.999 / 18.015 = 0.88809
f_H = 1 - f_O = 0.11191
```

`_populate_volatile_element_reservoirs` applies this per species and per
reservoir, so the per-element reservoir masses conserve the total volatile mass
exactly (independent of the absolute accuracy of the atomic-mass table, because
the same table sets both numerator and denominator).

## Element-total ownership note

The helper writes only the per-element reservoir split (`{e}_kg_atm`, `_kg_liquid`, `_kg_solid`). It does not write `{e}_kg_total`: the escape step owns that budget, and for oxygen the separate `O_kg_total` write owns it, so a species reconstruction cannot overwrite the debited total. The case above asserts this for hydrogen (`'H_kg_total' not in hf_row`), and `tests/outgas/test_from_o_budget_atmodeller.py::test_atmodeller_restores_escape_owned_noble_total` checks that a noble-gas total keeps its value through a solve.

## Atmospheric mass note

For each gas species, the atmodeller output gives the conserved constraint `total_mass`, the melt share `dissolved_mass` and the gas-phase mass `gas_mass`. The wrapper writes `gas_mass` to `{sp}_kg_atm` and `dissolved_mass`, limited to 0 to `total_mass`, to `{sp}_kg_liquid` (`tests/outgas/test_atmodeller.py::test_element_split_closes_against_budget_across_redox`).

`total_mass - dissolved_mass` equals `gas_mass` only while no gas species holds a solid-phase reservoir. When the 2 differ by more than 1 kg and a relative 1e-6, the wrapper keeps `gas_mass` and logs a warning (`tests/outgas/test_from_o_budget_atmodeller.py::test_solver_gas_mass_is_authoritative_over_total_minus_dissolved`).

When the output omits `gas_mass`, the wrapper takes `total_mass - dissolved_mass` (`tests/outgas/test_from_o_budget_atmodeller.py::test_noble_gas_passed_as_mass_constraint_and_uses_total_mass_output`). Without `total_mass` too, it takes the column mass $p A / g$ from the partial pressure $p$, the surface area $A$ and the gravity $g$, and logs a warning (`tests/outgas/test_atmodeller.py::test_atm_mass_falls_back_to_thin_atm_recon_when_gas_mass_absent`). This column mass misweights a species whose molar mass differs from the mean molar mass.

[^cite-hirschmann2021]: M. M. Hirschmann, *[Iron-wüstite revisited: A revised calibration accounting for variable stoichiometry and the effects of pressure](https://doi.org/10.1016/j.gca.2021.08.039)*, Geochimica et Cosmochimica Acta, 313, 74-84, 2021.
