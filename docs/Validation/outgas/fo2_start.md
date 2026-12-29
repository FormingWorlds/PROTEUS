# Validation: `src/proteus/outgas/fo2_start.py`

## What this page checks

This page checks the fO$_2$ start mode (`proteus.outgas.fo2_start`). In this mode one chemistry solve holds the oxygen fugacity at a set offset from the iron-wüstite (IW) buffer, by default at a reference temperature, and its oxygen becomes a fixed budget for the rest of the run. [Start at a buffer offset and keep the oxygen](../../Explanations/fo2_start.md) explains the model.

Validation here means that a test runs the code on a case with a known right answer and checks that the result is inside a stated tolerance. If this part of the code is wrong, the run starts from a different oxygen budget than the set offset gives, or it gains or loses oxygen that no process moved, and the fO$_2$ of the whole evolution is wrong.

Each case explains why the check exists, what it tests, how we know the right answer and why it matters. A plot and a guide to its symbols precede the "Test details" box. Every case runs the real solvers. An offset is in dex ($\log_{10}$ units). Symbols used on this page:

- $\Delta\mathrm{IW}_\mathrm{start}$: the start offset, `outgas.fO2_shift_IW` \[dex\];
- $\Delta\mathrm{IW}$: the offset that a solve derives from the O budget, `fO2_shift_IW_derived` \[dex\];
- $O_\mathrm{seed}$: the oxygen of the volatiles in the solve that makes the seed, `O_kg_seed` \[kg\];
- $B$: the O budget of the run, $O_\mathrm{seed}$ less the oxygen that sulfur and nitrogen in the melt set free from the silicate, `O_kg_seed_from_silicate` \[kg\] ([why](../../Explanations/melt_oxygen.md));
- $u$: `fO2_shift_uncertainty`, how far the derived offset can move while the budgets stay inside the solver tolerance \[dex\];
- $\Phi$: the global melt fraction of the mantle \[1\];
- $T_\mathrm{ref}$: the reference temperature of the seed, `planet.elements.O_seed_T` \[K\], 2173 K by default;
- $T_0$: the magma temperature of the start state \[K\].

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/outgas/test_fo2_start_smoke.py::test_the_conserving_solve_gives_back_the_start_offset` | One O budget at one state has one fO$_2$ | The derived offset after the seed, at the state of the seed, for start offsets from IW$-$4 to IW$+$4. | 2026-12-27 |
| `tests/outgas/test_fo2_start_smoke.py::test_freezing_at_a_fixed_o_budget_puts_all_o_in_the_atmosphere` | Mass balance: no melt holds no dissolved O | The atmospheric O at melt fractions from 1 to 0, at IW$-$4 and IW$+$2. | 2026-12-27 |
| `tests/outgas/test_fo2_start_validation.py::test_one_o_budget_across_temperature_keeps_the_bounds_of_its_seed` | Slope limits of the gas equilibria; O$_2$ uptake of the reduced species | One O budget from 1500 to 4500 K for 12 stored start states, both modules. | 2026-12-27 |
| `tests/outgas/test_fo2_start_validation.py::test_the_reference_seed_is_the_o_of_the_molten_start_state_at_t_ref` | An independent fixed-offset solve at $T_\mathrm{ref}$ | The seed, its check at $T_\mathrm{ref}$ and row 0 for 13 start states, both modules. | 2026-12-27 |
| `tests/integration/test_slow_start_oxygen.py::test_a_started_planet_holds_the_oxygen_of_its_start_offset` | An independent fixed-offset solve on the mantle of row 0 | The O of row 0 after a real start of 5 planets, with Zalmoxis and CALLIOPE. | 2026-12-27 |

The first 2 cases run CALLIOPE only, on one state, so they check the seed solve at that state whatever `O_seed_at` is. The next 2 cases run both CALLIOPE and atmodeller on stored states. The last case starts the planets itself, with CALLIOPE.

## The conserving solve gives back the start offset

**Why this check exists.** The mode switches from a solve at a fixed offset to a solve at a fixed O mass. If the 2 solves count the O in different ways, or the seed is stored from the wrong value, the first conserving solve lands at a different offset. The run then jumps in fO$_2$ at its start, with no change of the planet. The test fails then, because the offset moves by more than its limit.

**What it tests.** For 5 start offsets from IW$-$4 to IW$+$4, an Earth-like mantle at 1800 K and full melt is solved twice. The first solve makes the seed at this state, as the seed solve does. It must equal the fixed-offset solve value for value. The second solve takes $B$ as the O budget at the same state. Its sulfur is mostly sulfide in the melt, so 21 to 46 % of $O_\mathrm{seed}$ comes from the silicate. Its uncertainty $u$ must be finite and above 0. Its offset must differ from $\Delta\mathrm{IW}_\mathrm{start}$ by at most $\max(10^{-3}, 10\,u)$ dex, and its O residual must be below the closure limit of the run ([Warnings and errors](../../Explanations/fo2_start.md#warnings-and-errors)). The solver tolerances are the defaults of a run.

**How we know the right answer.** At one temperature, pressure and set of H, C, N and S budgets, the O budget rises with fO$_2$. So one O budget has one fO$_2$: the one that made it.

**Why it matters.** A jump in fO$_2$ at the start of a run would change the fO$_2$ of the whole evolution with no change of the planet. The run warns with the same limit in its initialisation stage. This case shows that the limit holds on real solves at these 5 start offsets, so the warning does not fire on them.

<figure markdown>
![Offset error of the conserving solve and its warning limit against the start offset](../../assets/validation/outgas_fo2_start_round_trip.svg#only-light)
![Offset error of the conserving solve and its warning limit against the start offset](../../assets/validation/outgas_fo2_start_round_trip_dark.svg#only-dark)
<figcaption>Offset error of the first conserving solve, with the warning limit.</figcaption>
</figure>

**How to read the plot.** The x axis is the start offset. The y axis is the offset error in dex, on a log scale. The squares are the warning limit $\max(10^{-3}, 10\,u)$, and the dots are $|\Delta\mathrm{IW} - \Delta\mathrm{IW}_\mathrm{start}|$. A dot below $10^{-6}$ dex is drawn at $10^{-6}$ dex, because its value is round-off and changes from one computer to the next. The test asserts each dot below its square. A pass shows all dots far below the squares.

??? info "Test details"
    - Reference: uniqueness of fO$_2$ at a fixed O budget and state; the seed call against the `user_constant` solve, exact.
    - Tolerance: $\max(10^{-3}, 10\,u)$ dex on the offset; $|O_\mathrm{res}| \le 10\,r\,O_\mathrm{tot}$, with $r$ = `outgas.solver_rtol` and $O_\mathrm{tot}$ the oxygen of the volatiles. This is the closure warning bound of the code, because $B$ is above 0 and no oxygen is trapped here.
    - Test id: `tests/outgas/test_fo2_start_smoke.py::test_the_conserving_solve_gives_back_the_start_offset`
    - Command: `pytest tests/outgas/test_fo2_start_smoke.py -m reference_pinned`

## Freezing at a fixed O budget puts all O in the atmosphere

**Why this check exists.** As the melt freezes, the dissolved volatiles leave it. With a fixed O budget, their O must go to the atmosphere. If the solve lost or gained O, the atmosphere would hold more or less O than the budget. The test fails then, because the atmospheric O at a melt fraction of 0 differs from $B$.

**What it tests.** The seed is made at full melt and 1800 K. Then the same O budget is solved at melt fractions 1, 0.8, 0.6, 0.4, 0.2, 0.1 and 0, at the same temperature. Each solve must close O. At $\Phi = 1$ the derived offset must equal $\Delta\mathrm{IW}_\mathrm{start}$ within $10^{-3}$ dex, and at $\Phi = 0$ the atmospheric O must equal $B$, with no O from the silicate left in it. The atmospheric O must not fall as $\Phi$ falls. For contrast, the fixed-offset mode solves the same states; at $\Phi = 0$ its atmospheric O must differ from $B$ by more than 0.1 %.

**How we know the right answer.** CALLIOPE dissolves volatiles in proportion to the melt mass. At $\Phi = 0$ there is no melt, so no O is dissolved, and the silicate has the O back that sulfur and nitrogen had set free. Mass balance then puts the whole budget in the atmosphere.

**Why it matters.** This is the effect the mode exists for. Without it, the oxygen that leaves the freezing melt is not counted, as in the fixed-offset mode.

<figure markdown>
![IW offset and atmospheric O share against the melt fraction at a start offset of IW-4](../../assets/validation/outgas_fo2_start_freezing_iw_m4.svg#only-light)
![IW offset and atmospheric O share against the melt fraction at a start offset of IW-4](../../assets/validation/outgas_fo2_start_freezing_iw_m4_dark.svg#only-dark)
<figcaption>Freezing at a fixed O budget, start offset IW−4.</figcaption>
</figure>

<figure markdown>
![IW offset and atmospheric O share against the melt fraction at a start offset of IW+2](../../assets/validation/outgas_fo2_start_freezing_iw_p2.svg#only-light)
![IW offset and atmospheric O share against the melt fraction at a start offset of IW+2](../../assets/validation/outgas_fo2_start_freezing_iw_p2_dark.svg#only-dark)
<figcaption>Freezing at a fixed O budget, start offset IW+2.</figcaption>
</figure>

**How to read the plot.** The x axis is the melt fraction, from full melt on the left to none on the right. The top panel is the IW offset in dex; the bottom panel is the atmospheric O over $B$. The solid line with dots is the start mode, and the dashed line is the fixed-offset mode. The test asserts the first dot of the top panel at the start offset. In the bottom panel it asserts that the solid line does not fall, that it ends at 1, and that the dashed line ends more than 0.1 % away from 1. At IW$-$4 the offset rises by 4.3 dex as the melt freezes. Read the IW$+$2 figure the same way: there the offset ends 0.2 dex below the start offset, because the silicate takes back a third of $O_\mathrm{seed}$ when the sulfur leaves the melt.

??? info "Test details"
    - Reference: mass balance at $\Phi = 0$; the dissolved mass of CALLIOPE is proportional to $\Phi$.
    - Tolerance: derived offset at $\Phi = 1$ within $10^{-3}$ dex of the start offset; atmospheric O at $\Phi = 0$ equal to $B$ within a relative $|O_\mathrm{res}| / B + 10^{-12}$ of that solve; $|O_\mathrm{res}| \le 10\,r\,O_\mathrm{tot}$ for each solve; atmospheric O over $B$ may fall by at most $10^{-12}$ between 2 melt fractions; fixed-offset contrast above 0.1 %.
    - Test id: `tests/outgas/test_fo2_start_smoke.py::test_freezing_at_a_fixed_o_budget_puts_all_o_in_the_atmosphere`
    - Command: `pytest tests/outgas/test_fo2_start_smoke.py -m reference_pinned`

## One O budget across temperature keeps the bounds of its seed

**Why this check exists.** After the seed, the run solves one O budget at the temperature of each step. If a solve lost O, or moved fO$_2$ in the wrong direction as the planet cools, the fO$_2$ of the whole evolution would be wrong. The test fails then, because the O residual, the slope between neighbouring temperatures, or the move of the offset leaves its bound.

**What it tests.** The test takes 12 stored start states: the first output row of 12 runs at a fixed offset, for 1 and 5 Earth masses (M$_\oplus$), IW$-$4, IW+0 and IW+2, with CALLIOPE and with atmodeller. For each state, the start mode with `O_seed_at = "start"` makes the seed at the start temperature $T_0$ (4227 K for 1 M$_\oplus$, 3936 or 3937 K for 5 M$_\oplus$). Then the same O budget is solved from 1500 to 4500 K in steps of 250 K, with all else fixed. Two regimes give bounds ([Where the start offset holds](../../Explanations/fo2_start.md#where-the-start-offset-holds)): in regime A, O$_2$ is a negligible part of the O; in regime B, O$_2$ gas holds O that the reduced gases cannot take up. The test asserts 6 things:

1. Each solve holds the budget of the seed: $|O_\mathrm{res}| \le 10\,r\,O_\mathrm{tot}$, the O budget stays equal to $B$ within $10^{-13}$, and the O of the gas, the melt and the condensates, less the oxygen from the silicate, adds up to $B$ within $10^{-5}$.
2. Between neighbouring temperatures, the slope $\mathrm{d}\log_{10} f\mathrm{O_2} / \mathrm{d}(1/T)$ lies between 0 and the steep limit $2\,\mathrm{d}\log_{10} K / \mathrm{d}(1/T)$, a negative number, with a margin of 10 %. The steep limit comes from the steeper of the 2 gas equilibria H$_2$O = H$_2$ + ½ O$_2$ and CO$_2$ = CO + ½ O$_2$, in which the oxidised gas splits. Here $K$ is the equilibrium constant of the module.
3. In regime B, $\log_{10} f\mathrm{O_2}$ below $T_0$ drops by at most a bound that comes from the seed state alone.
4. In regime A, at IW$-$4 and from 2500 K, the offset lies within one gap of the H$_2$O line, plus $10^{-3}$ dex. The gap is the distance between the H$_2$O line and the CO$_2$ line (below).
5. In each solve, $\log_{10}$ of the O$_2$ pressure in bar equals the IW buffer plus the derived offset, within $10^{-6}$ dex.
6. The 1 M$_\oplus$ CALLIOPE state seeded at IW+2 lies above IW+12 at 1500 K, and a fixed-offset solve of this state at IW+12 holds less than 90 % of $O_\mathrm{seed}$ (this state has no S and no N, so $B = O_\mathrm{seed}$).

**How we know the right answer.** 3 limits give the bounds. All use the constants of the module itself.

- **Slope range.** A gas pair at a fixed mole ratio gives $\log_{10} f\mathrm{O_2} = 2 \log_{10} K(T)$ + a constant; the steeper of the H$_2$O and CO$_2$ pairs gives the steep end of the slope range. A fixed amount of O$_2$ gas at a fixed mean molar mass and gravity gives a fixed fO$_2$, slope 0. The 2 limits are approximate: the pressure, the solubility and the share of each gas pair also change with temperature. So a state can lie just outside them, and the test allows a margin of 10 % (results below).
- **Regime A band.** The O sits in CO and H$_2$O. Where the C stays as CO and the H$_2$/H$_2$O ratio stays fixed, the offset follows the H$_2$O line, $2[\log_{10} K(T) - \log_{10} K(T_0)] - [\mathrm{IW}(T) - \mathrm{IW}(T_0)]$ with the $K$ of H$_2$O = H$_2$ + ½ O$_2$. The CO$_2$ line is the same expression for CO$_2$ = CO + ½ O$_2$, and the gap is the distance between the 2 lines at one temperature. O that shifts between these species moves the offset off the H$_2$O line. The offset need not lie between the 2 lines: the 5 M$_\oplus$ CALLIOPE state lies 0.054 dex outside them at 2500 K, on the side away from the CO$_2$ line. So the band is centred on the H$_2$O line.
- **Regime B drop.** The O$_2$ that the reduced gases (H$_2$, CO, CH$_4$, S$_2$, H$_2$S, NH$_3$) and graphite can take up at most sets the largest drop, together with the change of the mean molar mass of the gas and, with atmodeller, of the gravity. The H$_2$O solubility laws of both modules have no temperature term, so water that is already in the melt does not leave it while more H$_2$O forms.

**Why it matters.** Every solve after the seed is a solve of this kind. These bounds tie the fO$_2$ path of a run to the chemistry of its seed.

<figure markdown>
![Offset change against magma temperature for a fixed O budget, 1 Earth mass](../../assets/validation/outgas_fo2_start_offset_change_m1.svg#only-light)
![Offset change against magma temperature for a fixed O budget, 1 Earth mass](../../assets/validation/outgas_fo2_start_offset_change_m1_dark.svg#only-dark)
<figcaption>Change of the IW offset from the start offset at a fixed O budget, 1 M$_\oplus$.</figcaption>
</figure>

<figure markdown>
![log10 fO2 against magma temperature for a fixed O budget, 1 Earth mass](../../assets/validation/outgas_fo2_start_log_fo2_m1.svg#only-light)
![log10 fO2 against magma temperature for a fixed O budget, 1 Earth mass](../../assets/validation/outgas_fo2_start_log_fo2_m1_dark.svg#only-dark)
<figcaption>$\log_{10}$ fO$_2$ at a fixed O budget, 1 M$_\oplus$, with the IW buffer at each start offset.</figcaption>
</figure>


<figure markdown>
![Offset change against magma temperature for a fixed O budget, 5 Earth masses](../../assets/validation/outgas_fo2_start_offset_change_m5.svg#only-light)
![Offset change against magma temperature for a fixed O budget, 5 Earth masses](../../assets/validation/outgas_fo2_start_offset_change_m5_dark.svg#only-dark)
<figcaption>Change of the IW offset from the start offset at a fixed O budget, 5 M$_\oplus$.</figcaption>
</figure>

<figure markdown>
![log10 fO2 against magma temperature for a fixed O budget, 5 Earth masses](../../assets/validation/outgas_fo2_start_log_fo2_m5.svg#only-light)
![log10 fO2 against magma temperature for a fixed O budget, 5 Earth masses](../../assets/validation/outgas_fo2_start_log_fo2_m5_dark.svg#only-dark)
<figcaption>$\log_{10}$ fO$_2$ at a fixed O budget, 5 M$_\oplus$, with the IW buffer at each start offset.</figcaption>
</figure>

**How to read the plot.** The x axis is the magma temperature in K. In the first plot, the y axis is the IW offset minus the start offset, in dex. In the second, it is $\log_{10}$ fO$_2$ in bar. The colour gives the start offset; solid lines are CALLIOPE, dashed lines atmodeller. The dotted lines are the IW buffer plus each start offset, and the dash-dot line marks 3000 K, the upper end of the IW fit. A line near 0 in the first plot follows the buffer (regime A); a flat line in the second plot is pinned by O$_2$ (regime B). The 5 M$_\oplus$ figures read the same way.

**Measured values.** The table gives the measured values against their bounds, from the same solves. The regime A bound is one H$_2$O to CO$_2$ gap plus $10^{-3}$ dex, at each temperature.

| State | Regime | Bound | Measured |
|---|---|---|---|
| 1 M$_\oplus$, CALLIOPE, IW+0 | B | drop 0.34 dex | 0.171 dex |
| 1 M$_\oplus$, CALLIOPE, IW+2 | B | drop 0.0016 dex | 0.000131 dex |
| 1 M$_\oplus$, atmodeller, IW+2 | B | drop 0.0668 dex | 0.0362 dex |
| 1 M$_\oplus$, CALLIOPE, IW$-$4 | A | gap + $10^{-3}$ dex | largest distance from the H$_2$O line 0.000178 dex; at most 0.46 % of its bound |
| 1 M$_\oplus$, atmodeller, IW$-$4 | A | gap + $10^{-3}$ dex | largest distance from the H$_2$O line 0.000169 dex; at most 0.79 % of its bound |
| 5 M$_\oplus$, CALLIOPE, IW$-$4 | A | gap + $10^{-3}$ dex | largest distance from the H$_2$O line 0.0544 dex; at most 38 % of its bound |
| 5 M$_\oplus$, atmodeller, IW$-$4 | A | gap + $10^{-3}$ dex | largest distance from the H$_2$O line 0.000897 dex; at most 0.29 % of its bound |

Over all 12 sweeps the slope lies between 3.8e-09 and 0.997 times the steep limit of the same pair of temperatures; the test allows $-0.1$ to 1.1. The largest O residual is 0.0030 $r\,O_\mathrm{seed}$. The 1 M$_\oplus$ CALLIOPE state seeded at IW+2 reaches IW+13.55 at 1500 K, where it holds 85 bar of O$_2$. A fixed-offset solve at IW+12 and 1500 K holds 64.7 % of the seed.

**Known limit.**

- The 5 M$_\oplus$ IW+0 and IW+2 states and the 1 M$_\oplus$ IW+0 state with atmodeller are in neither regime at some temperatures; there the test asserts only the O checks (items 1 and 5) and the slope range.
- Below 2500 K the test does not assert the regime A band. The 1 M$_\oplus$ IW$-$4 states stay within 0.0017 dex of the H$_2$O line down to 1500 K.
- The 5 M$_\oplus$ IW$-$4 states move away from the H$_2$O line below 2500 K. With atmodeller the state leaves the band; with CALLIOPE it stays inside. They lie above the line by 0.072 dex (CALLIOPE) and 0.229 dex (atmodeller) at 2250 K, by 0.084 and 0.337 dex at 2173 K (one solve outside the test) and by 0.76 and 1.09 dex at 1500 K. On cooling, the C leaves CO: CALLIOPE forms CH$_4$ (1.8 bar at 2250 K, 47 bar at 1500 K) and atmodeller forms graphite ($2.9 \times 10^{20}$ kg at 2250 K). Both take up H$_2$, so H$_2$/H$_2$O falls and fO$_2$ rises. Twice the change of $\log_{10}$(H$_2$/H$_2$O) from the seed gives the distance from the line to $10^{-4}$ dex.

??? info "Test details"
    - Setup: the CALLIOPE solves run with `solver_rtol` and `solver_atol` at $10^{-10}$, so here $r = 10^{-10}$ for CALLIOPE.
    - Reference: slope limits of a fixed gas ratio and a fixed O$_2$ amount; regime A from the equilibrium constants of the module (CALLIOPE: JANAF fits; atmodeller: its Gibbs energies) and the IW buffer; regime B from the O$_2$ that the reduced species of the seed can take up.
    - Tolerance: $|O_\mathrm{res}| \le 10\,r\,O_\mathrm{tot}$; O budget of each solve equal to $B$ within $10^{-13}$; O of gas, melt and condensates less the oxygen from the silicate equal to $B$ within $10^{-5}$; slope between $1.1$ and $-0.1$ times $2\,\Delta\log_{10} K / \Delta(1/T)$ of the steeper pair; regime B drop at most the bound; regime A distance from the H$_2$O line at most the H$_2$O to CO$_2$ gap plus $10^{-3}$ dex; O$_2$ pressure to $10^{-6}$ dex.
    - Test id: `tests/outgas/test_fo2_start_validation.py::test_one_o_budget_across_temperature_keeps_the_bounds_of_its_seed`
    - Command: `pytest tests/outgas/test_fo2_start_validation.py -m reference_pinned`

## The seed is the O of the molten start state at the reference temperature

**Why this check exists.** By default the start mode makes the seed on a copy of the start state at the reference temperature $T_\mathrm{ref}$ (2173 K), fully molten and without condensates. If the copy kept the melt fraction or the condensates of the start state, or if row 0 did not solve the budget of the seed, the run would start from another O budget than the start offset defines. The test fails then, because the seed or row 0 differs from an independent solve.

**What it tests.** The test takes the 12 stored start states of the case above and 1 part-frozen state: the last row of a 1 M$_\oplus$ CALLIOPE run at IW+2, at 1823 K and a melt fraction of 0.23. For each state it asserts 4 things:

1. The seed equals a fixed-offset solve of the start state with $T$ set to 2173 K, $\Phi$ to 1 and the condensates off.
2. Its O budget $B$, solved at 2173 K, gives the start offset back: to $10^{-5}$ dex with CALLIOPE and $10^{-9}$ dex with atmodeller.
3. Row 0 equals an O-budget solve of $B$ at the start state: the derived offset and the surface pressure each to $10^{-5}$ (CALLIOPE) or $10^{-9}$ (atmodeller) as a relative or an absolute tolerance, whichever is larger (dex for the offset, bar for the pressure). Row 0 holds this budget ($|O_\mathrm{res}| \le 10\,r\,O_\mathrm{tot}$).
4. In the part-frozen state, a seed at its own melt fraction differs from $O_\mathrm{seed}$ by more than 0.1 %, and its budget from $B$ by more than $10^{-4}$. So the setting $\Phi = 1$ changes the result.

**How we know the right answer.** No outside reference exists for this case. The seed rule defines the answer: one fixed-offset solve on a fully molten copy at $T_\mathrm{ref}$ without condensates. The test makes that copy itself and calls the same solver once, apart from the run, then compares the run with this call. At one state, one O budget has one fO$_2$ (first case on this page), so the solve at 2173 K must give the start offset back.

**Why it matters.** The start offset is defined at $T_\mathrm{ref}$, not at the start temperature. Row 0 can lie far from the start offset, and the table below shows by how much for these states.

| State | Start temperature | Row-0 offset \[dex\] | Reference seed divided by start-state seed \[1\] | $P_\mathrm{surf}$ at row 0, reference seed \[bar\] | $P_\mathrm{surf}$ at row 0, start-state seed \[bar\] |
|---|---|---|---|---|---|
| 1 M$_\oplus$, CALLIOPE, IW$-$4 | 4227 K | -4.02 | 0.994 | 8.98 | 8.91 |
| 1 M$_\oplus$, CALLIOPE, IW+0 | 4227 K | -0.66 | 0.993 | 1.38 | 1.95 |
| 1 M$_\oplus$, CALLIOPE, IW+2 | 4227 K | -0.38 | 0.636 | 1.49 | 86.0 |
| 1 M$_\oplus$, atmodeller, IW$-$4 | 4227 K | -4.01 | 0.994 | 2.93 | 2.92 |
| 1 M$_\oplus$, atmodeller, IW+0 | 4227 K | -0.09 | 0.991 | 1.79 | 1.95 |
| 1 M$_\oplus$, atmodeller, IW+2 | 4227 K | +0.86 | 0.625 | 7.23 | 86 |
| 5 M$_\oplus$, CALLIOPE, IW$-$4 | 3936 K | -4.13 | 0.992 | 328 | 327 |
| 5 M$_\oplus$, CALLIOPE, IW+0 | 3936 K | +0.46 | 1.010 | 371 | 366 |
| 5 M$_\oplus$, CALLIOPE, IW+2 | 3937 K | +1.83 | 0.988 | 431 | 458 |
| 5 M$_\oplus$, atmodeller, IW$-$4 | 3936 K | -4.04 | 0.990 | 404 | 405 |
| 5 M$_\oplus$, atmodeller, IW+0 | 3937 K | +0.09 | 1.009 | 469 | 468 |
| 5 M$_\oplus$, atmodeller, IW+2 | 3937 K | +1.47 | 0.925 | 587 | 717 |
| 1 M$_\oplus$, CALLIOPE, IW+2, $\Phi$ = 0.23 | 1823 K | +1.99 | 1.000 | 453 | 454 |

At 5 M$_\oplus$ and IW$-$4, CALLIOPE holds 3.8 bar of CH$_4$ at $T_\mathrm{ref}$. Its H returns as H$_2$ at $T_0$, and row 0 lies 0.09 dex below the H$_2$O line of the case above, taken from $T_\mathrm{ref}$ to $T_0$ (atmodeller: 0.001 dex above it). With condensates, atmodeller would form graphite at 2173 K on this planet and seed 17 % less O. The test does not assert these values.

<figure markdown>
![Change in IW offset at the start temperature and absolute error in dex at 2173 K](../../assets/validation/outgas_fo2_start_reference.svg#only-light)
![Change in IW offset at the start temperature and absolute error in dex at 2173 K](../../assets/validation/outgas_fo2_start_reference_dark.svg#only-dark)
<figcaption>IW offsets for the 13 states in the table. Colour gives the start offset. Circles show CALLIOPE and crosses show atmodeller. All 13 marks in (b) are upper bounds.</figcaption>
</figure>

**How to read the plot.** Panel (a) shows the row-0 offset minus the start offset, rounded to 0.001 dex, against the start temperature in K. The inverse hyperbolic sine scale expands the vertical axis near zero to separate small changes. The vertical dashed line marks 2173 K, where the fully molten state without condensates should recover the start offset. None of the 13 states starts at 2173 K, so panel (a) has no point on this line.

Panel (b) shows the absolute offset error at 2173 K in dex, in table order. Each point must lie on or below the dashed line for its module's tolerance. The logarithmic axis shows errors below 1% of that tolerance at 1%, but the test checks the full values. Over the 13 states, the largest absolute errors at 2173 K were $3.7 \times 10^{-8}$ dex for CALLIOPE (the part-frozen state) and $9.50 \times 10^{-14}$ dex for atmodeller.

**Known limit.** The 2 sides of each comparison use the same chemistry solver, so an error in the chemistry itself shows in neither. This case checks how the seed is set up and used. A fresh run holds back no condensed, trapped or layered mass at the seed call, so no state with held-back mass can be tested.

??? info "Test details"
    - Reference: an independent fixed-offset solve of the copy at $T_\mathrm{ref}$, $\Phi = 1$, condensates off; uniqueness of fO$_2$ at a fixed O budget and state.
    - Tolerance: seed and budget equal to the independent solve to a relative $10^{-12}$; offset at $T_\mathrm{ref}$ to $10^{-5}$ (CALLIOPE) or $10^{-9}$ (atmodeller) dex; row-0 offset and $P_\mathrm{surf}$ to the same number as a relative or absolute tolerance, whichever is larger; $|O_\mathrm{res}| \le 10\,r\,O_\mathrm{tot}$; seed at the own melt fraction more than 0.1 % away, and its budget more than $10^{-4}$ away.
    - Test id: `tests/outgas/test_fo2_start_validation.py::test_the_reference_seed_is_the_o_of_the_molten_start_state_at_t_ref`
    - Command: `pytest tests/outgas/test_fo2_start_validation.py -m reference_pinned`
    - To regenerate this figure, run all 13 states in one process with `pytest tests/outgas/test_fo2_start_validation.py -k test_the_reference_seed --validation-plots`. A run with fewer than 13 states neither draws nor checks this figure.

## A started planet holds the oxygen of its start offset

**Why this check exists.** The first chemistry solve finds a mantle with the mass of the whole planet, less its core. The start loop then takes the volatile mass out of the structure, and the mantle becomes lighter ([The seed follows the mantle mass](../../Explanations/fo2_start.md#the-seed-follows-the-mantle-mass)). If the run kept the seed of the first mantle, its O budget would be too large, and the run would start more oxidised than the start offset.

**What it tests.** The test starts 5 planets, from the first structure solve through the start loop to row 0, the first output row. Zalmoxis solves the structure and CALLIOPE the chemistry. The interior, the atmosphere and the escape are dummy modules. The start loop must converge, and the mass of each planet in row 0 must be the configured mass to 0.3 %. For each planet the test then asserts 4 things. O here is the O budget: the oxygen of the volatiles less the oxygen from the silicate.

1. The O per H of row 0 equals that of a fixed-offset solve at 2173 K and $\Phi = 1$ on the mantle of row 0, to a relative $10^{-4}$.
2. The O of row 0, solved at 2173 K, gives the start offset back within $\max(10^{-3}, u)$ dex. Here $u$ is the offset range that the O tolerance of the solver leaves open. It is 0.18 dex for planet A and 0.37 dex for planet D, where O$_2$ holds only $3 \times 10^{-6}$ and $3 \times 10^{-7}$ of the O. For planet E it is 0.02 dex, because the nitride in its melt takes up or gives back O when the offset moves.
3. The seed of the first mantle holds more than 1 % too much O, and its offset misses the start offset by more than 5 times that limit. So the test can tell the 2 seeds apart. The test makes this seed again from the planet mass less its core, with the radius and gravity of row 0, which moves its O by less than a relative $10^{-4}$.
4. This miss agrees with an estimate by hand to 0.1 dex.

**How we know the right answer.** The start offset defines it: the O of one fixed-offset solve at $T_\mathrm{ref}$ on the planet that the run has. The test makes this solve itself, apart from the run.

The miss of the first seed also follows by hand. At a fixed temperature and melt mass, the extra O first oxidises the sulfide and nitride of the melt, and the silicate takes back the O that they had set free. Nearly all of the rest goes into O$_2$. With the relative excess $\epsilon$ of the O, the O from the silicate $g$ and the O$_2$ $x$ at the start offset, both divided by the O budget, the O$_2$ mass grows by the factor $1 + (\epsilon - g) / x$. The offset rises by $\log_{10}$ of this factor. Planet A has $\epsilon = 0.29$, $x = 2.6 \times 10^{-6}$ and $g = 1.0 \times 10^{-5}$, which gives 5.0 dex. On planet E, 8,000 ppmw of N under 319,000 bar make so much nitride that $g$ is 5 % of $\epsilon$. The nitrogen law has data only up to 82,000 bar ([limits](../../Explanations/melt_oxygen.md#limits)), so this share is an extrapolation.

**Why it matters.** The O budget of the start sets the fO$_2$ of the whole evolution. O$_2$ also absorbs infrared light and adds to the surface pressure, so an excess of O changes how fast a planet cools. The dummy atmosphere of this test does not show that part.

| Planet | Mass \[M$_\oplus$\] | Core mass fraction | H, C, N, S \[ppmw\] | Start offset | First seed: excess of O | First seed: offset at $T_\mathrm{ref}$ | Offset by hand |
|---|---|---|---|---|---|---|---|
| A | 0.8 | 0.15 | 35,000, 20, 8,000, 8,000 | IW+5.50 | 28.7 % | IW+10.61 | IW+10.54 |
| B | 0.8 | 0.60 | 35,000, 1,200, 400, 2,000 | IW+3.80 | 12.8 % | IW+10.03 | IW+10.02 |
| C | 4.5 | 0.55 | 25,000, 50, 3,500, 300 | IW+4.00 | 10.2 % | IW+10.51 | IW+10.44 |
| D | 9 | 0.15 | 35,000, 8,000, 20, 20 | IW+5.50 | 29.1 % | IW+11.61 | IW+11.56 |
| E | 9 | 0.65 | 35,000, 8,000, 8,000, 8,000 | IW+5.50 | 12.3 % | IW+11.10 | IW+11.09 |

The run itself misses the O per H of the independent solve by less than a relative $10^{-6}$ for each planet.

<figure markdown>
![Offset error at 2173 K and relative error of O per H for 5 started planets](../../assets/validation/outgas_fo2_start_planets.svg#only-light)
![Offset error at 2173 K and relative error of O per H for 5 started planets](../../assets/validation/outgas_fo2_start_planets_dark.svg#only-dark)
<figcaption>Errors of the seed of the run and of the seed of the first mantle, for 5 started planets.</figcaption>
</figure>

**How to read the plot.** The x axis gives the planets of the table. Panel (a) shows the offset at 2173 K minus the start offset, in dex. The dots are the seed of the run, the squares the seed of the first mantle, and the crosses the estimate by hand. A pass shows the dots on the line at 0, and each cross inside its square, away from that line. Panel (b) shows the relative error of O per H in row 0 on a log scale. The dots are the error of the run. The squares are the error that row 0 would have with the seed of the first mantle and its own H. The dashed line is the limit of $10^{-4}$ for the dots, and an error below $10^{-6}$ is drawn at $10^{-6}$. A pass shows all dots below the dashed line and all squares above $10^{-2}$.

**Known limit.** Both sides of the comparison use CALLIOPE and the same mantle mass, so an error in the chemistry or in the structure shows in neither. The structure uses the analytic equation of state of Zalmoxis, because the mantle mass follows from the mass budget and a start with the tables takes much longer. The test does not start a planet with atmodeller, Aragog or SPIDER.

??? info "Test details"
    - Reference: an independent fixed-offset solve of row 0 at $T_\mathrm{ref}$, $\Phi = 1$; uniqueness of fO$_2$ at a fixed O budget and state; the share of the O that O$_2$ takes up.
    - Tolerance: the start loop converges; planet mass to a relative $3 \times 10^{-3}$; O per H to a relative $10^{-4}$; offset at $T_\mathrm{ref}$ to $\max(10^{-3}, u)$ dex; O of the seed of the first mantle more than 1 % above, its offset more than 5 times that limit away, and equal to the estimate by hand to 0.1 dex.
    - Test id: `tests/integration/test_slow_start_oxygen.py::test_a_started_planet_holds_the_oxygen_of_its_start_offset`
    - Command: `pytest tests/integration/test_slow_start_oxygen.py -m reference_pinned`
    - To make the figure again, run all 5 planets in one process with `--validation-plots`. A run with fewer planets does not draw it. The figure shows the values of the first seed and the estimate by hand rounded to 0.01.
