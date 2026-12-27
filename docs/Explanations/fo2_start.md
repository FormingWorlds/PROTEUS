# Start at a buffer offset and keep the oxygen

This page answers one question: how does a run start at a set oxygen fugacity and then let the fugacity follow the oxygen that the planet keeps?

A chemistry solve at the start sets the oxygen budget, by default for a fully molten mantle at 2173 K. It holds the oxygen fugacity (fO$_2$) at the offset from the iron-wüstite (IW) buffer set by `outgas.fO2_shift_IW`. The first output row can have a different offset if the temperature or melt fraction differs from the reference state, or if atmodeller forms condensates.

Later solves find the fO$_2$ that matches the available mass of free oxygen. Escape, the escape floor and desiccation can remove oxygen. A giant impact can both strip oxygen from the atmosphere and deliver oxygen to the planet.

The defaults are `planet.fO2_source = "from_O_budget"` and `planet.elements.O_mode = "ic_chemistry"`. To set the budget at the start state instead, use `planet.elements.O_seed_at = "start"`.

## Terms used on this page

- **fO$_2$**: the oxygen fugacity, the effective partial pressure of O$_2$, of the atmosphere at the surface \[bar\].
- **IW buffer**: the fO$_2$ at which iron metal and wüstite (FeO) coexist, at the same temperature.
- **IW offset**: $\log_{10}$ fO$_2$ minus $\log_{10}$ fO$_2$ of the IW buffer at the same temperature, in dex ($\log_{10}$ units). A positive offset is more oxidised than IW.
- **Melt fraction** $\Phi$: the mass fraction of the mantle that is liquid \[1\], `Phi_global` in the output.
- **Free O**: the oxygen that the chemistry solver counts. It is the O in the atmosphere and in the dissolved volatiles (H$_2$O, CO$_2$, CO). With atmodeller it also includes the O in condensates, for example a water ocean. The O of the silicate rock is not part of it.
- **Oxygen from the silicate**: the free O that sulfur and nitrogen in the melt set free from the rock, `O_kg_from_silicate` \[kg\]. The rock takes it back when they leave the melt ([Oxygen from sulfur and nitrogen in the melt](melt_oxygen.md)).
- **O budget**: the free O less the oxygen from the silicate \[kg\]. A run keeps this mass. Without S and N in the melt it is the free O.
- **Seed**: the free O of the solve that sets the budget, written to the output column `O_kg_seed` \[kg\]. `O_kg_seed_from_silicate` holds its part from the silicate.
- **Start offset**: the IW offset set in `outgas.fO2_shift_IW` \[dex\]. The offset that a later solve derives is `fO2_shift_IW_derived`.
- **Reference seed**: the seed made with `O_seed_at = "reference"`, at $T_\mathrm{ref}$.
- **Start-state seed**: the seed made with `O_seed_at = "start"`, or after a failed reference seed, at the start state.
- **Reference temperature** $T_\mathrm{ref}$: the temperature at which the start offset holds, `planet.elements.O_seed_T` \[K\].
- **Start temperature** $T_0$: the magma temperature of the first output row, row 0 \[K\].

## How to set up the start mode

This example states the two defaults explicitly and sets the offset to IW$-$2.

```toml
[planet]
    fO2_source = "from_O_budget"
    [planet.elements]
        O_mode = "ic_chemistry"

[outgas]
    fO2_shift_IW = -2     # [dex]; the start offset
```

With `O_mode = "ic_chemistry"`, you give no O budget. A chemistry solve at the start makes it. With `O_mode` set to `"kg"`, `"ppmw"` or `"FeO_mantle_wt_pct"`, you give the budget yourself, and `fO2_shift_IW` is only the first guess of the solver ([Outgassing](outgas.md#the-order-of-the-volatile-steps)).

Two more settings say where the start offset holds ([Where the start offset holds](#where-the-start-offset-holds)). Both are optional:

- `planet.elements.O_seed_at = "reference"` (default): the seed is made at `planet.elements.O_seed_T` \[K\], by default 2173 K, fully molten.
- `planet.elements.O_seed_at = "start"`: the seed is made at the start state.

The configuration check stops an `O_seed_T` outside 1000 to 3000 K, the range of the IW fit. With `O_seed_at = "reference"`, it also stops an `O_seed_T` below `outgas.T_floor`.

The mode needs CALLIOPE or atmodeller as `outgas.module`. The dummy outgassing module has no chemistry to solve for fO$_2$, so the configuration check stops a run that combines it with this mode. The check also stops `volatile_mode = "gas_prs"` with this mode.

## What the run does at each solve

1. **Seed call.** The first call makes the seed. While the start loop changes the mantle mass, later calls make it again, the last one in row 0 ([The seed follows the mantle mass](#the-seed-follows-the-mantle-mass)). What a seed call does depends on `O_seed_at`.
    - With `"start"`, it is one fixed-offset solve at the start state. Its result is that of the fixed-offset mode, value for value.
    - With `"reference"` (default), it makes 3 solves:
        1. The seed solve runs on a copy of the start state with $T = T_\mathrm{ref}$, melt fraction 1 and no condensates. It holds fO$_2$ at `outgas.fO2_shift_IW`, as with `fO2_source = "user_constant"`. Its free O is the seed, and the seed less its part from the silicate is the O budget.
        2. The check solve takes this O budget on the same copy. It must give the start offset back, to $10^{-3}$ dex or $10\,u$ (below), whichever is larger.
        3. The last solve takes this O budget at the start state and writes `fO2_shift_IW_derived`.
    - If one of the 3 solves fails, or the check solve misses the start offset, the code makes the seed at the start state instead and logs a WARNING.
    - The output column `T_O_seed` \[K\] gives the temperature of the seed: $T_\mathrm{ref}$ with `"reference"`, and $T_0$, not below `outgas.T_floor`, with `"start"` or after this fallback.
2. **Later solves of the initialisation stage.** The code sets every element budget again at each initialisation step. When the outgassing takes a new [mass factor](gas_mass.md#how-the-outgassing-uses-the-mass-factor), the surface pressure changes, and the code makes the seed again too. Each later call uses the seed less its part from the silicate.
3. **Solves of the evolution.** The O budget, `O_kg_total` less `O_kg_from_silicate`, is the input. Each solve writes both columns again. Escape takes O from `O_kg_total` ([Escape](../Reference/config/escape_outgas.md)), and a giant impact can strip or deliver O. The escape floor also removes O when its reachable mass falls below the [mass threshold](outgas.md#terms-used-on-this-page); with atmodeller, only when H, C, N and S are all at or below it too ([Mass that the escape floor removes](outgas.md#mass-that-the-escape-floor-removes)). A desiccated planet loses the O of its atmosphere, and of its melt unless trapping is on. The solver finds the IW offset that gives this O budget and writes it to `fO2_shift_IW_derived`. With CALLIOPE the result must lie between IW$-$12 and the offset at which O$_2$ reaches $10^7$ bar ([Limits](#limits)).

A resumed run keeps the `O_kg_seed` of the last row of the output file and continues with the `O_kg_total` of that row. A resume outside this mode sets `O_kg_seed`, `O_kg_seed_from_silicate` and `T_O_seed` to 0, because the O of that run follows another rule; a later resume in this mode then stops ([Warnings and errors](#warnings-and-errors)). The [Reference page](../Reference/api/outgas_fo2_start.md#details-of-the-solves) gives the first guess of the solver and the rule for the dummy structure.

## The seed follows the mantle mass

Why does the O budget change while PROTEUS builds the start structure? Because the mantle becomes lighter, and a lighter mantle needs less O.

`planet.mass_tot` is the mass of the whole planet, with its atmosphere. The first chemistry solve finds a mantle with no atmosphere above it yet, so this mantle is too heavy. With the Zalmoxis structure, a start loop then repeats 2 steps: a chemistry solve, and a structure solve of the planet without the gas. With `interior_struct.zalmoxis.dry_mantle = true` (the default), the structure solve leaves out the dissolved volatiles too. The mantle becomes lighter, and with it each budget in ppmw (parts per million by weight) of the mantle.

Once a structure solve has changed the mantle mass, the code drops the seed after each pass. The next chemistry solve makes it again: the next pass of the loop, or row 0 after the last pass. A mantle that keeps its mass through the whole loop keeps its seed. The [Reference page](../Reference/api/outgas_fo2_start.md#details-of-the-solves) gives the rule for the dummy structure.

**Size of the effect.** The more gas a planet has, the more O the seed of the first mantle holds in excess. Take a planet of 0.8 M$_\oplus$ with 3.5 % H by mass of the mantle and a start offset of IW+5.5. The seed of its first mantle holds 29 % more O than its final mantle needs. Near IW+5.5 almost all O is in H$_2$O, CO$_2$ and SO$_2$, so this excess goes into O$_2$: on the final mantle at $T_\mathrm{ref}$, the first seed gives IW+10.6, and not IW+5.5. A planet with 10 ppmw each of H, C, N and S has an excess of about 0.01 %.

**Where this is checked.** [Validation: a started planet holds the oxygen of its start offset](../Validation/outgas/fo2_start.md#a-started-planet-holds-the-oxygen-of-its-start-offset).

## The seed follows the mantle mass

Why does the O budget change while PROTEUS builds the start structure? Because the mantle becomes lighter, and a lighter mantle needs less O.

`planet.mass_tot` is the mass of the whole planet, with its atmosphere. The first chemistry solve finds a mantle with no atmosphere above it yet, so this mantle is too heavy. With the Zalmoxis structure, a start loop then repeats 2 steps: a chemistry solve, and a structure solve of the planet without the gas. With `interior_struct.zalmoxis.dry_mantle = true` (the default), the structure solve leaves out the dissolved volatiles too. The mantle becomes lighter, and with it each budget in ppmw (parts per million by weight) of the mantle.

Once a structure solve has changed the mantle mass, the code drops the seed after each pass. The next chemistry solve makes it again: the next pass of the loop, or row 0 after the last pass. A mantle that keeps its mass through the whole loop keeps its seed. The [Reference page](../Reference/api/outgas_fo2_start.md#details-of-the-solves) gives the rule for the dummy structure.

**Size of the effect.** The more gas a planet has, the more O the seed of the first mantle holds in excess. Take a planet of 0.7 M$_\oplus$ with 4 % H by mass of the mantle and a start offset of IW+6. The seed of its first mantle holds 35 % more O than its final mantle needs. Near IW+6 almost all O is in H$_2$O, CO$_2$ and SO$_2$, so this excess goes into O$_2$: on the final mantle at $T_\mathrm{ref}$, the first seed gives IW+10.7, and not IW+6. A planet with 10 ppmw each of H, C, N and S has an excess of about 0.01 %.

**Where this is checked.** [Validation: a started planet holds the oxygen of its start offset](../Validation/outgas/fo2_start.md#a-started-planet-holds-the-oxygen-of-its-start-offset).

## Where the start offset holds

Which state does "start at IW+x" describe? By default the start state at $T_\mathrm{ref}$ = 2173 K, fully molten and without condensates. Sossi et al. (2020)[^cite-sossi2020], Fig. 3, fix fO$_2$ at IW+0.5 at 2173 K, the temperature of their 1 bar experiments on silicate liquid, and cool the resulting atmosphere as a closed system.

Row 0 holds this O at $T_0$, so its offset can differ. How much depends on where the O is:

- **Regime A: O$_2$ is a negligible part of the O.** The O sits in CO and H$_2$O. Where the C stays as CO and the H$_2$/H$_2$O ratio stays fixed, the offset moves by $2[\log_{10} K(T_0) - \log_{10} K(T_\mathrm{ref})] - [\mathrm{IW}(T_0) - \mathrm{IW}(T_\mathrm{ref})]$. Here $K$ is the equilibrium constant of H$_2$O = H$_2$ + ½ O$_2$. The move is small, because the IW buffer runs nearly parallel to this equilibrium.
- **Regime B: O$_2$ gas holds O that the reduced gases cannot take up.** This O$_2$ keeps fO$_2$ nearly fixed, so the offset moves with the buffer.

**Worked example.** An Earth-mass planet with CALLIOPE starts at 4227 K ([Validation case](../Validation/outgas/fo2_start.md#the-seed-is-the-o-of-the-molten-start-state-at-the-reference-temperature)):

| Start offset | Row-0 offset \[dex\] | Reference seed divided by start-state seed \[1\] | $P_\mathrm{surf}$ at row 0 \[bar\] |
|---|---|---|---|
| IW$-$4 | -4.02 | 0.993 | 10.6 |
| IW+0 | -0.58 | 0.992 | 1.8 |
| IW+2 | -0.31 | 0.636 | 1.9 |

The offset moves by $-$0.02, $-$0.58 and $-$2.31 dex. At IW+2, a start-state seed would hold 1.57 times this O, with a surface pressure of 86.2 bar.

A cooler or part-frozen start also gets the molten O budget at $T_\mathrm{ref}$.

**Where this is checked.** [Validation: the reference seed](../Validation/outgas/fo2_start.md#the-seed-is-the-o-of-the-molten-start-state-at-the-reference-temperature) and [one O budget across temperature](../Validation/outgas/fo2_start.md#one-o-budget-across-temperature-keeps-the-bounds-of-its-seed).

## Why the fO$_2$ changes as the melt freezes

At full melt, most of the free O sits in the dissolved volatiles. As the melt freezes, the dissolved fraction falls, and the volatiles leave the melt. The O budget does not change, so the O that leaves the melt goes into the atmosphere, less the part that the silicate takes back when sulfur and nitrogen leave the melt. At a fixed temperature, more O in the atmosphere at the same amounts of H and C in the atmosphere means a higher fO$_2$.

The fixed-offset mode does the opposite. It keeps fO$_2$ at the set offset, and the solver adds or removes O at each solve to do that. The O it adds or removes is not taken from any reservoir.

**Worked example.** Take an Earth-like mantle (4.03 $\times 10^{24}$ kg) at 1800 K, seeded at that state, with budgets of 1.5 $\times 10^{20}$ kg H, 1.5 $\times 10^{19}$ kg C, 8 $\times 10^{18}$ kg N and 8 $\times 10^{20}$ kg S, and a start offset of IW$-$4. The seed is 7.84 $\times 10^{20}$ kg O. The silicate gave 4.09 $\times 10^{20}$ kg of it for the sulfide in the melt, so the O budget is 3.74 $\times 10^{20}$ kg. The solves at the same temperature give:

| Melt fraction $\Phi$ | IW offset | Atmospheric O divided by the O budget | Surface pressure |
|---|---|---|---|
| 1 (the seed call) | $-$4 | 0.06 | 18 bar |
| 0.1 | $-$1.04 | 0.40 | 51 bar |
| 0 | $-$0.17 | 1 | 259 bar, of which 75 bar H$_2$O and 95 bar H$_2$ |

Without the oxygen from the silicate (`melt_oxygen = "none"`) the frozen planet would end at IW+1.66, because the whole seed would go into the gas.

The [Validation case](../Validation/outgas/fo2_start.md#freezing-at-a-fixed-o-budget-puts-all-o-in-the-atmosphere) shows the full curve.

## Why the 2 modules move differently on cooling

The runs of this section use a start-state seed (`O_seed_at = "start"`), the PALEOS v1 tables, no oxygen from the silicate (`melt_oxygen = "none"`), and a CALLIOPE whose melt held 2.3 times less CO at the same pressure. The Earth-mass planet has no S and N, so it is free of the first of these 2 effects. On an Earth-mass planet that starts at IW+0, the start-mode offset rises to IW+2.24 with CALLIOPE, but only to IW+0.05 with atmodeller. The [tutorial](../Tutorials/fo2_start.md) runs the same planets in Step 7 with the reference seed and the PALEOS v2 tables, which start the planet at 3712 K, so its offsets differ from these. Over 10$^4$ yr the magma cools from 4227 K to 3039 K, and the melt fraction falls to 0.94. At IW$-$4 both offsets move by less than 0.1 dex, in opposite directions (CALLIOPE +0.05, atmodeller $-$0.02); at IW+2 both rise by about 2.4 dex.

As the planet cools, the fixed-offset mode removes or adds O to hold the set offset; here it removes O. The start mode keeps that O. The kept O is the start-mode O minus the fixed-offset O at 10$^4$ yr. At a fixed temperature, the equilibrium H$_2$O = H$_2$ + ½ O$_2$ ties the offset to the H$_2$/H$_2$O mole ratio of the gas. The offset rises by 2 dex when this ratio falls by a factor of 10.

| Module | Kept O | H$_2$/H$_2$O by mole, fixed offset | H$_2$/H$_2$O by mole, start mode | Offset at 10$^4$ yr |
|---|---|---|---|---|
| CALLIOPE | 1.05 $\times 10^{19}$ kg | 0.86 | 0.065 | IW$+$2.24 |
| atmodeller | 4.0 $\times 10^{18}$ kg | 0.85 | 0.81 | IW$+$0.05 |

CALLIOPE keeps all H$_2$ in the gas here, its default ([`solubility_H2`](h2_melt.md) can change that). Its start-mode atmosphere holds 4 % of the H$_2$ and 36 % of the CO of the fixed-offset run. Of the kept O, 30 % turns H$_2$ into H$_2$O, 19 % turns CO into CO$_2$, and 51 % (5.4 $\times 10^{18}$ kg) stays in the atmosphere as O$_2$ gas. atmodeller dissolves H$_2$ in the melt, here 130 times the atmospheric H$_2$. The H of about 2 % of this dissolved H$_2$ ends in dissolved H$_2$O, which holds 99 % of the kept O. The H$_2$/H$_2$O ratio of the gas falls by only 5 %.

### A 5 M$_\oplus$ planet

A 5 M$_\oplus$ planet with CALLIOPE and a start-state seed at IW+0 cools by 153 K over 10$^4$ yr. There the fixed-offset mode adds O, so the start-mode run ends with 6.3 $\times 10^{18}$ kg less O, 96 % of this difference in CO and CO$_2$. The equilibrium CO$_2$ = CO + ½ O$_2$ ties the offset to the CO$_2$/CO mole ratio, which rises by a factor of 10 when the offset rises by 2 dex. The atmosphere holds 2.6 $\times 10^{21}$ kg of CO and 5.0 $\times 10^{20}$ kg of CO$_2$. With the melt, the CO$_2$ holds about 96 times the O difference and the CO about 280 times. Each O removed turns CO$_2$ into CO, so CO$_2$/CO falls by 2 %, H$_2$/H$_2$O rises by 2 %, and the offset falls by 0.02 dex. This move is about 2 times the `fO2_shift_uncertainty` of the start-mode run (0.0095 dex), so the O budget fixes it only loosely.

## The seed depends on the module

CALLIOPE and atmodeller give different seeds for the same planet and start offset. Their solubility laws differ, and atmodeller counts the O of condensates as free O. Each module keeps its own seed through the run. Compare runs of the 2 modules by their start offset, not by their O budget.

## How firmly the O budget fixes the fO$_2$

The output column `fO2_shift_uncertainty` \[dex\], called $u$ below, says how far the derived offset can move while every element budget stays inside the solver tolerance. CALLIOPE computes it as $r\,(1 + c) / |s|$. Here $r$ is `outgas.solver_rtol`, the relative tolerance of the solver, $s = (\mathrm{d} O / \mathrm{d} \log_{10} f\mathrm{O_2}) / O_\mathrm{s}$ is the change of the O budget with the offset, divided by the scale $O_\mathrm{s}$ of the O balance ([below](#warnings-and-errors)), and $c$ is the sum of $|\mathrm{d} O / \mathrm{d} \ln M_e| / O_\mathrm{s}$ over the other element budgets $M_e$. $u$ is a local linear estimate: it uses the 2 derivatives at the solved state, and it ignores the 10 kg floor of the closure test (below). When nearly all O sits in H$_2$O, CO$_2$ and SO$_2$, $s$ is small and $u$ is large: the O budget then says little about fO$_2$. The value is infinite when $s$ is 0 or when the 2 derivatives cannot be computed.

With atmodeller the code does not compute $u$: the 2 derivatives would need 2 more solves at each step. The column then holds 0, as in the fixed-offset modes, and the start offset check uses $10^{-3}$ dex alone.

## Warnings and errors

The code checks each solve after the seed. A warning does not stop the run.

- **O closure.** The solve must match its O budget $O$ \[kg\]: `O_kg_total` less the oxygen from the silicate, the trapped O and the condensed O that the run holds back. The scale $O_\mathrm{s}$ \[kg\] of its test is $O$ (0 where $O$ is below 0) plus the oxygen from the silicate. One of the tests by which CALLIOPE accepts a solve: its O residual $|O_\mathrm{res}|$ \[kg\] is at most $r\,O_\mathrm{s}$ or 10 kg, whichever is larger (the other element budgets have the same test). The code warns when $|O_\mathrm{res}|$ is above $10\,r\,O_\mathrm{s}$. atmodeller rejects a solve with a closure error above $10^{-6}\,O$: a reference seed then falls back to the start state, and any other solve stops the run. So this warning does not fire with atmodeller while $r$ is at least $10^{-7}$ (default $10^{-4}$).
- **Reference seed.** The code warns when the seed at $T_\mathrm{ref}$ fails and the seed is made at the start state (seed call, above).
- **Start offset.** With `O_seed_at = "start"`, or after a reference seed falls back: in the initialisation stage the state hardly changes, so the derived offset must stay at the start offset. The code warns when they differ by more than $10^{-3}$ dex or $10\,u$, whichever is larger. Here $u$ is `fO2_shift_uncertainty` (section above). With atmodeller and a seed below 1000 K this warning can fire on a correct start ([why](../Reference/api/outgas_fo2_start.md#the-start-offset-warning)).
- **Weak O constraint.** The code warns when $u$ goes above 0.1 dex, and again when it falls below 0.1 dex. Each warning gives the value and the time.
- **Small seed.** The code warns when the seed is at or below `outgas.mass_thresh` \[kg\]. Lower the threshold below the seed mass to keep the oxygen budget as the constraint, or set `planet.fO2_source = "user_constant"` to fix the IW offset without conserving free oxygen ([why](../Reference/api/outgas_fo2_start.md#the-small-seed-warning)).
- **Extrapolated seed.** The code warns once, at the first output row, when the seed was made outside the data range of its IW buffer: 1000 to 3000 K, or 833 to 3000 K with atmodeller, which uses its own buffer below 1000 K (data from 833 to 1184 K).
- **Errors.** The run stops when the seed at the start state is not a finite mass above 0 (a reference seed that is not falls back to the start state first), or when a later `O_kg_total` is not finite or is below 0. It also stops when `O_kg_seed` is not finite and above 0 at a resume in this mode, or at a chemistry solve after the initialisation stage, as a seed made then would hold the O of a later state. Start a new run; with `O_mode = "kg"`, a resumed run keeps the O of its last row.

## Limits

- The seed is the free O of one solve. Of the O of the rock it includes only the part that dissolved sulfur and nitrogen set free, so a change of the iron in the mantle does not enter the budget. For a melt redox model, use `fO2_source = "from_mantle_redox"` ([Mantle redox evolution](redox.md)).
- The seed stays after row 0, unless the outgassing takes a new gas mass factor in a later row of the initialisation stage. If a row after the last seed has another mantle mass, melt mass or temperature, the derived offset moves; with a start-state seed, the start offset warning reports a move above its limit.
- The IW buffer of both modules is a fit over 1000 to 3000 K.
- The CALLIOPE fits of the H$_2$O and CO$_2$ equilibrium constants cover 1500 to 3000 K (`janaf_H2`, `janaf_CO`). Every CALLIOPE solve outside this range, the seed included, uses extrapolated constants.
- A start-state seed above 3000 K is made at an extrapolated buffer, and the O budget of the whole run depends on that extrapolation. Row 0 and the offsets of a hot run are read against the extrapolated buffer.
- CALLIOPE searches the derived offset from IW$-$12 up to the offset at which O$_2$ reaches $10^7$ bar. At a fixed O$_2$ pressure this offset rises as the gas cools: the 1 M$_\oplus$ planet seeded at IW+2 at 4227 K holds 85 bar of O$_2$, which is IW+13.55 at 1500 K. The setting `outgas.fO2_shift_IW` has a range of its own, IW$-$12 to IW+12.
- When no offset in that search range holds the O budget, the run stops; if this happens during a reference seed, the code makes the seed at the start state instead. The error names the budget and the nearest offset only if every solve of the search succeeded; otherwise it gives the number of attempts (`max attempts`).
- CALLIOPE has no condensed phase. When water condenses, its O stays in the atmosphere in CALLIOPE, and goes to the condensate in atmodeller.
- With almost no volatiles, the 2 modules seed at different states. An example is the Earth-mass IW+0 start state with $10^{12}$ kg H, far below `outgas.mass_thresh`, and no C, N or S. CALLIOPE makes the reference seed, 1.68 $\times 10^{13}$ kg O, and row 0 lies at IW$-$5.90. atmodeller skips the check solve, because every budget is below `outgas.mass_thresh`. The code then makes the seed at the start state: 7.07 $\times 10^{18}$ kg O at IW+0.

### Limits of the module comparison

- atmodeller takes its H$_2$ solubility from `H2_basalt_hirschmann12` (the default of `outgas.atmodeller.solubility_H2`), a fit to experiments at 0.7 to 3 GPa and 1400 °C. The law has no temperature term; the Earth-mass runs at IW+0 use its fugacity exponent of 0.52 at about 0.2 bar of H$_2$, more than 4 orders of magnitude below the total pressures of the experiments. The small offset move of atmodeller rests on this extrapolation.
- On the Earth-mass planet at IW+0, the fixed-offset runs also differ in the melt O: on cooling, the atmodeller melt takes up O as H$_2$O, and the CALLIOPE melt gives some off. The cause is not identified.

**Where this is checked.** [Validation: fO$_2$ start mode](../Validation/outgas/fo2_start.md).

The tutorial [Start at a buffer offset and keep the oxygen](../Tutorials/fo2_start.md) runs the mode on an Earth-mass planet. The code is in [`proteus.outgas.fo2_start`](../Reference/api/outgas_fo2_start.md).

[^cite-sossi2020]: P. A. Sossi, A. D. Burnham, J. Badro, A. Lanzirotti, M. Newville, H. St. C. O'Neill, *[Redox state of Earth's magma ocean and its Venus-like early atmosphere](https://doi.org/10.1126/sciadv.abd1387)*, Science Advances, 6, eabd1387, 2020. [SciX](https://scixplorer.org/abs/2020SciA....6.1387S/abstract).
