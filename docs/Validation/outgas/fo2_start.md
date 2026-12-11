# Validation: `src/proteus/outgas/fo2_start.py`

## What this page checks

This page checks the fO$_2$ start mode (`proteus.outgas.fo2_start`). In this mode the first chemistry solve holds the oxygen fugacity at a set offset from the iron-wüstite (IW) buffer, and its oxygen becomes a fixed budget for the rest of the run. [Start at a buffer offset and keep the oxygen](../../Explanations/fo2_start.md) explains the model.

Validation here means that a test runs the code on a case with a known right answer and checks that the result is inside a stated tolerance. If this part of the code is wrong, the run starts from a different oxygen budget than the set offset gives, or it gains or loses oxygen that no process moved, and the fO$_2$ of the whole evolution is wrong.

Each case below has the same layout: why the check exists, what it tests, how we know the right answer, why it matters, a plot with a note on how to read it, and a box "Test details". Both cases run the real CALLIOPE solver. An offset is in dex ($\log_{10}$ units). Symbols used on this page:

- $\Delta\mathrm{IW}_\mathrm{start}$: the start offset, `outgas.fO2_shift_IW` \[dex\];
- $\Delta\mathrm{IW}$: the offset that a solve derives from the O budget, `fO2_shift_IW_derived` \[dex\];
- $O_\mathrm{seed}$: the O budget that the first solve sets, `O_kg_seed` \[kg\];
- $u$: `fO2_shift_uncertainty`, how far the derived offset can move while the budgets stay inside the solver tolerance \[dex\];
- $\Phi$: the global melt fraction of the mantle \[1\].

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/outgas/test_fo2_start_smoke.py::test_the_conserving_solve_gives_back_the_start_offset` | One O budget at one state has one fO$_2$ | The derived offset after the seed, at the state of the seed, for start offsets from IW$-$4 to IW$+$4. | 2026-12-11 |
| `tests/outgas/test_fo2_start_smoke.py::test_freezing_at_a_fixed_o_budget_puts_all_o_in_the_atmosphere` | Mass balance: no melt holds no dissolved O | The atmospheric O at melt fractions from 1 to 0, at IW$-$4 and IW$+$2. | 2026-12-11 |

**Known limit.** Both cases run CALLIOPE only. No case on this page checks the atmodeller path of the start mode.

## The conserving solve gives back the start offset

**Why this check exists.** The mode switches from a solve at a fixed offset to a solve at a fixed O mass. If the 2 solves count the O in different ways, or the seed is stored from the wrong value, the first conserving solve lands at a different offset. The run then jumps in fO$_2$ at its start, with no change of the planet. The test fails then, because the offset moves by more than its limit.

**What it tests.** For 5 start offsets from IW$-$4 to IW$+$4, an Earth-like mantle at 1800 K and full melt is solved twice. The first solve is the seed call. It must equal the fixed-offset solve value for value. The second solve takes $O_\mathrm{seed}$ as the O budget at the same state. Its uncertainty $u$ must be finite and above 0. Its offset must differ from $\Delta\mathrm{IW}_\mathrm{start}$ by at most $\max(10^{-3}, 10\,u)$ dex, and its O residual must be below the closure limit of the run ([Warnings and errors](../../Explanations/fo2_start.md#warnings-and-errors)). The solver tolerances are the defaults of a run.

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
    - Tolerance: $\max(10^{-3}, 10\,u)$ dex on the offset; $|O_\mathrm{res}| \le 10\,r\,O_\mathrm{seed}$, with $r$ = `outgas.solver_rtol`, the closure warning bound of the code.
    - Test id: `tests/outgas/test_fo2_start_smoke.py::test_the_conserving_solve_gives_back_the_start_offset`
    - Command: `pytest tests/outgas/test_fo2_start_smoke.py -m reference_pinned`

## Freezing at a fixed O budget puts all O in the atmosphere

**Why this check exists.** As the melt freezes, the dissolved volatiles leave it. With a fixed O budget, their O must go to the atmosphere. If the solve lost or gained O, the atmosphere would hold more or less O than the budget. The test fails then, because the atmospheric O at a melt fraction of 0 differs from $O_\mathrm{seed}$.

**What it tests.** The seed is made at full melt and 1800 K. Then the same O budget is solved at melt fractions 1, 0.8, 0.6, 0.4, 0.2, 0.1 and 0, at the same temperature. Each solve must close O. At $\Phi = 1$ the derived offset must equal $\Delta\mathrm{IW}_\mathrm{start}$ within $10^{-3}$ dex, and at $\Phi = 0$ the atmospheric O must equal $O_\mathrm{seed}$. The atmospheric O must not fall as $\Phi$ falls. For contrast, the fixed-offset mode solves the same states; at $\Phi = 0$ its atmospheric O must differ from $O_\mathrm{seed}$ by more than 0.1 %.

**How we know the right answer.** CALLIOPE dissolves volatiles in proportion to the melt mass. At $\Phi = 0$ there is no melt, so no O is dissolved, and mass balance puts the whole budget in the atmosphere.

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

**How to read the plot.** The x axis is the melt fraction, from full melt on the left to none on the right. The top panel is the IW offset in dex; the bottom panel is the atmospheric O over $O_\mathrm{seed}$. The solid line with dots is the start mode, and the dashed line is the fixed-offset mode. The test asserts the last dot of the bottom panel at 1. At IW$-$4 the offset rises by 5.7 dex as the melt freezes. Read the IW$+$2 figure the same way.

??? info "Test details"
    - Reference: mass balance at $\Phi = 0$; the dissolved mass of CALLIOPE is proportional to $\Phi$.
    - Tolerance: derived offset at $\Phi = 1$ within $10^{-3}$ dex of the start offset; atmospheric O at $\Phi = 0$ equal to $O_\mathrm{seed}$ within $|O_\mathrm{res}| / O_\mathrm{seed} + 10^{-12}$ of that solve; $|O_\mathrm{res}| \le 10\,r\,O_\mathrm{seed}$ for each solve; fixed-offset contrast above 0.1 %.
    - Test id: `tests/outgas/test_fo2_start_smoke.py::test_freezing_at_a_fixed_o_budget_puts_all_o_in_the_atmosphere`
    - Command: `pytest tests/outgas/test_fo2_start_smoke.py -m reference_pinned`
