# Validation: `src/proteus/outgas/atmodeller.py`

## What this page checks

This page checks 2 parts of the atmodeller wrapper, `proteus.outgas.atmodeller`. The first is how it splits the mass of each gas species into the masses of its elements. The second is how fast the oxygen fugacity that it derives falls when escape leaves only a trace of oxygen. Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. If the split is wrong, the element budgets of H, C, N, S and O in each reservoir are wrong. If the fall is wrong, a run under `planet.fO2_source = "from_O_budget"` reaches a given offset from the iron-wüstite (IW) buffer after the wrong loss of oxygen. Each case below says why the check exists, what it tests, how we know the right answer and why it matters. A box "Test details" ends the case. The `reference_pinned` marker is registered in `pyproject.toml`.

| Test id | Reference | Source page | Scope |
|---|---|---|---|
| `tests/outgas/test_atmodeller.py::test_water_split_matches_closed_form_mass_fractions` | IUPAC atomic masses (https://iupac.qmul.ac.uk/AtWt/); the per-element mass fraction of a molecule is an analytic identity | n/a (closed form) | Pins the species-to-element mass split for water: the oxygen mass fraction of H2O is `m_O / (2 m_H + m_O) = 0.88809` and the hydrogen fraction is the complement `0.11191`. A discrimination guard rules out a naive equal (0.5/0.5) split. Also pins mass conservation (the split sums back to the species mass) and that the helper writes the reservoir split (`{e}_kg_atm`) but not the escape-owned `{e}_kg_total`. |
| `tests/integration/test_integration_o_trace_atmodeller.py::test_trace_oxygen_in_the_melt_sets_the_fall_of_the_iw_offset` | Sossi et al. (2023)[^cite-sossi2023], Eqs. 6, 7 and 11; analytic slope from H2O = H2 + ½ O2 at fixed pH2 and C(graphite) + ½ O2 = CO at unit carbon activity | PDF p. 6 (printed p. 5) of the HAL copy | Pins the fall of the IW offset per decade of the O budget under `from_O_budget`: the local slope of the solve against 1/(0.5 f_gas + 0.25 f_melt) to relative 5e-3 at the 1.0165e16 kg row and at 1e14 kg, and the trace limit 4 to 1e-3 at 1e11 kg. |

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

## How fast the oxygen fugacity falls with trace oxygen

**Why this check exists.** With `planet.fO2_source = "from_O_budget"`, the oxygen budget sets the oxygen fugacity (fO$_2$), and escape can take that budget far below `outgas.mass_thresh` ([When escape drains the oxygen budget](../../Explanations/outgas.md#when-escape-drains-the-oxygen-budget)). The derived IW offset then falls fast. This case checks that the fall has a known physical cause and size. A solve that loses the dissolved oxygen fails the test, and so does one that loses the oxygen in the gas.

**What it tests.** The test takes the last row of a 1 Earth-mass run at 3703 K with an H$_2$ atmosphere of 0.113 bar. It sets the oxygen budget $M_\mathrm{O}$ to values from 1.0165 $\times$ 10$^{16}$ kg down to 10$^{8}$ kg and runs the atmodeller solve on each. The slope $s = \mathrm{d}\,\Delta\mathrm{IW} / \mathrm{d}\log_{10} M_\mathrm{O}$, with $\Delta$IW the offset in log$_{10}$ units, comes from 2 solves at $M_\mathrm{O}/1.01$ and $1.01\,M_\mathrm{O}$. The test checks:

- $s$ against $1 / (0.5 f_\mathrm{gas} + 0.25 f_\mathrm{melt})$ at the row and at 10$^{14}$ kg, to a relative 5 $\times$ 10$^{-3}$, with $f_\mathrm{gas}$ and $f_\mathrm{melt}$ the shares of the oxygen in the gas and in the melt, taken from the solve;
- $s$ against 4 at 10$^{11}$ kg, to an absolute 10$^{-3}$;
- that the formula gives less than 3.5 at the row, so the gas share counts there;
- that the carbon activity of graphite is 1 in each of the 6 solves.

**How we know the right answer.** Water in the gas follows H$_2$O = H$_2$ + ½ O$_2$. The H$_2$ pressure does not change with the oxygen, so the water fugacity $f_\mathrm{H_2O}$ scales as fO$_2^{1/2}$. Water dissolves in the melt as OH, and its concentration scales as $f_\mathrm{H_2O}^{1/2}$: this follows from Eqs. 6 and 7 of Sossi et al. (2023)[^cite-sossi2023]. The law that atmodeller uses here, `H2O_peridotite_sossi23`, is the H$_2$O term of their Eq. 11, with 647 ppmw bar$^{-1/2}$. So the oxygen in the melt scales as fO$_2^{1/4}$. Nearly all the oxygen in the gas is in CO: at the row, CO is about 2.5 $\times$ 10$^6$ times more abundant than H$_2$O by partial pressure. Graphite is present in the 6 solves of the curve, with a carbon activity of 1, so C(graphite) + ½ O$_2$ = CO also gives a CO pressure that scales as fO$_2^{1/2}$. Summed over the 2 parts, $s = 1 / (0.5 f_\mathrm{gas} + 0.25 f_\mathrm{melt})$. When nearly all the oxygen is in the melt, $s$ is 4. In the solves, the melt holds 81 % of the oxygen at the row and more than 99.99 % below 10$^{12}$ kg.

**Why it matters.** This slope is how the IW offset of a run on trace oxygen falls with each escape step. A solve without dissolved oxygen would give 2, and a run would then reach a given offset after a much larger loss of oxygen.

**Known limit.** The trace limit 4 follows from the exponent ½ of the solubility law. The free fit of Sossi et al. (2023) Eq. 4 gives an exponent of 0.47 $\pm$ 0.02, which would give a limit of 4.26. Without graphite, the carbon budget fixes the CO pressure, and the formula does not hold where the gas holds a large share of the oxygen. The check uses one atmospheric state; it does not test other temperatures or H$_2$ pressures.

![Fall of the IW offset per decade of the oxygen budget against the oxygen budget](../../assets/validation/outgas_trace_oxygen_sieverts.svg#only-light){ width="80%" }
![Fall of the IW offset per decade of the oxygen budget against the oxygen budget](../../assets/validation/outgas_trace_oxygen_sieverts_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is log$_{10}$ of the oxygen budget in kg. The y-axis is the slope $s$, the fall of the IW offset per factor of 10 in the oxygen budget. The solid line with dots is the formula with $f_\mathrm{gas}$ from 6 solves. The dashed line is the trace limit 4. The hollow squares are the slopes of the solve at the 3 checked budgets. A pass means that each square sits on the solid line, and the square at 10$^{11}$ kg on the dashed line.

??? info "Test details"
    - Reference: Sossi et al. (2023), Eqs. 6, 7 and 11, read on PDF page 6 (printed page 5) of the HAL author copy (insu-03947011); analytic slope from H2O = H2 + ½ O2 at fixed pH2 and C(graphite) + ½ O2 = CO at unit carbon activity.
    - Tolerance: relative 5e-3 on the slope at the row and at 1e14 kg; absolute 1e-3 on the slope 4 at 1e11 kg.
    - Test id: `tests/integration/test_integration_o_trace_atmodeller.py::test_trace_oxygen_in_the_melt_sets_the_fall_of_the_iw_offset`
    - Command: `pytest -m reference_pinned tests/integration/test_integration_o_trace_atmodeller.py --validation-plots`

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

[^cite-sossi2023]: P. A. Sossi, P. M. E. Tollan, J. Badro, D. J. Bower, *[Solubility of water in peridotite liquids and the prevalence of steam atmospheres on rocky planets](https://doi.org/10.1016/j.epsl.2022.117894)*, Earth and Planetary Science Letters, 601, 117894, 2023. [SciX](https://scixplorer.org/abs/2023E%26PSL.60117894S/abstract).
