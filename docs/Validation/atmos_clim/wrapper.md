# Validation: a column that cannot set the energy balance

## What this page checks

This page checks what PROTEUS does when the atmosphere returns fluxes that cannot set the energy balance of the planet. The atmosphere model AGNI computes the fluxes of one column of atmosphere, from the surface to the top, with the radiative transfer code SOCRATES, band by band across the spectrum. Where SOCRATES returns a flux that is not a number, AGNI stores 1 W m$^{-2}$ in its place (the fill value). Without a check, the interior then takes a heat flux that no radiation produced. We call such a column an unusable column; a column at the fill value is one kind.

Validation means that we run the code on a case where we know the right answer and check that the code gives it. Case 1 gives the real AGNI a failed steam column and checks the fluxes of the row. Case 2 is a coupled run that shows the effect on the planet. Both are tests in the slow tier of the test suite. Each case below says why the check exists, what it tests, how we know the right answer and why it matters. A box "Test details" ends each case.

The mechanism is explained in [The coupling loop](../../Explanations/coupling_loop.md#fluxes-from-a-column-that-cannot-set-the-energy-balance).

## Source under test
`src/proteus/atmos_clim/agni.py` (`nonphysical_column`), `src/proteus/atmos_clim/wrapper.py` (`carry_converged_fluxes`) and `src/proteus/interior_energetics/timestep.py` (`next_step`, the hold of case 2)

## A failed steam column at the fill value takes the last converged fluxes

**Why this check exists.** At pure steam and 270 bar, an AGNI solve with the Proudspire 64-band file fails in its first 3 attempts, and every band at the top of the atmosphere holds the fill value. A check that misses the fill value, or a row that keeps the fluxes of this column, gives the interior a net flux of $-130$ W m$^{-2}$. $F_\mathrm{atm}$ is the net upward flux, so this negative value heats the planet instead of cooling it.

**What it tests.** The test runs `run_atmosphere` with the real AGNI, SOCRATES and the Proudspire 64 file. A full solve at this state takes from 2 to over 30 minutes, so the test sets the temperatures and mixing ratios that a failed solve left and runs 1 radiative-transfer call in place of the solver iteration. It asserts that all 64 longwave bands at the top hold the fill value, read from AGNI. It asserts that the row then holds $F_\mathrm{atm}$, $F_\mathrm{olr}$, the outgoing shortwave flux $F_\mathrm{sct}$ and the Bond albedo of the last converged solve, and the flag `atm_converged` = -1. It also asserts that the count of unusable columns is 1, and that the surface temperature $T_\mathrm{surf}$ keeps the difference $T_\mathrm{magma} - T_\mathrm{surf}$ of the recorded skin solve at this step's magma temperature $T_\mathrm{magma}$. The test sets $T_\mathrm{magma}$ 3 K below the recorded state, so the carried and the input surface temperatures differ. A control column with the same temperatures and the mixing ratios the call started from must have no band at the fill value.

**How we know the right answer.** The fill value is a constant of AGNI, and the carried fluxes are the recorded values of the last converged solve, so both are known exactly.

**Why it matters.** The interior takes $F_\mathrm{atm}$ as the heat it loses in the next step. With the check, a column at the fill value cannot set that heat loss.

![Upward longwave flux at the top per band for the failed steam column and the control column](../../assets/validation/atmos_clim_steam_fill_column.svg#only-light){ width="80%" }
![Upward longwave flux at the top per band for the failed steam column and the control column](../../assets/validation/atmos_clim_steam_fill_column_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the band of the Proudspire 64-band file and the y-axis the upward longwave flux at the top of the atmosphere, on a log scale. The thick flat line is the failed column: every band holds the fill value, 1 W m$^{-2}$. The thin line is the control column, with fluxes from about $10^{-7}$ to about $10^3$ W m$^{-2}$. A pass means that the failed column lies on the fill value in all 64 bands and that the control column has no band on it.

??? info "Test details"
    - Reference: AGNI constant `FILL_FINITE_FLUX` and the recorded converged fluxes (exact).
    - Tolerance: exact for the fill value; relative 1e-12 for the carried fluxes.
    - Test id: `tests/atmos_clim/test_slow_steam_fill_column.py::test_a_filled_steam_column_takes_the_last_converged_fluxes`
    - Command: `pytest -m slow tests/atmos_clim/test_slow_steam_fill_column.py --validation-plots`

## A coupled run keeps cooling over filled columns

**Why this check exists.** The first case checks one call. In a coupled run, the interior takes the flux of the row in the next step. If the carried flux does not reach the interior, the planet takes $F_\mathrm{atm} = -130$ W m$^{-2}$ on each filled row: a negative net upward flux, which heats the planet instead of cooling it. If the time step grows on a carried row, the interior runs further on a flux that no new solve has confirmed.

**What it tests.** The run uses `input/minimal.toml` with the Proudspire 64 file, the real AGNI and the real Aragog interior. A row is one iteration of the coupling loop and one line of the output table. After the real AGNI solve of loops 8, 9, 11, 12 and 13, the test replaces the output with the filled steam column of case 1: $F_\mathrm{atm} = -130$ W m$^{-2}$, $F_\mathrm{olr}$ = 64 W m$^{-2}$, and every longwave band at the top at the fill value. On the computer of the stored plot, the filled loops form 2 episodes: loops 8 and 9 follow the converged solve of loop 7, and loops 11 to 13 follow the converged solve of loop 10, where the count of unusable columns starts again from 0. The test asserts that each filled row holds the $F_\mathrm{atm}$ of the last converged row before it, carries `atm_fluxes_carried` = 1 and the count of unusable columns since that row, and that the controller holds the time step after it. The test reads the step decisions from the run log: after a carried row the step is held or slowed down, never grown, and a hold occurs only after a carried row. No step after a carried row is longer than the step before it or the time-step floor, whichever is larger. It asserts that $T_\mathrm{magma}$ falls from each row to the next, from row 7 to the last row written, and that no interior step keeps the state of the row before: when an Aragog call fails, PROTEUS keeps the interior state of the previous step, and that row does not cool. For each Aragog call, the test logs the result of the heat budget check at the core-mantle boundary (CMB): the miss divided by the bound of the check (see [The CMB closure check of Aragog fails](../../How-to/troubleshooting.md#the-cmb-closure-check-of-aragog-fails)). For each call that the check covers, the test asserts that the miss is at most the bound of the check. It asserts that the run stops with [status 22](../../Reference/output.md#status-codes) at the third unusable column since the last converged solve, before that loop writes its row. The test finds the converged rows in the run, so a computer on which the real AGNI converges on other rows moves the expected stop with it. On the computer of the stored plot, the run stops in loop 13, and the last converged solve is row 10.

**How we know the right answer.** A planet that loses heat at the rate of the last converged solve keeps cooling, so its magma temperature keeps falling. The carried flux is the recorded value of that solve, so it is known exactly.

**Why it matters.** With the check, the filled rows cool the planet at the rate of the last converged solve, as the rows around them do. The run stops at the third unusable column, before the interior takes many steps on an old flux.

![Net flux of each row relative to the last converged solve, and the count of unusable columns, per row of the coupled run](../../assets/validation/atmos_clim_carried_flux_coupled.svg#only-light){ width="80%" }
![Net flux of each row relative to the last converged solve, and the count of unusable columns, per row of the coupled run](../../assets/validation/atmos_clim_carried_flux_coupled_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the row of the run; the grey bands mark the loops with the filled column. The top panel is $F_\mathrm{atm}$ of each row divided by $F_\mathrm{atm}$ of the last converged row up to it. A converged row is 1 by construction, and the test asserts 1 on each carried row; a rejected row with its own flux can lie off 1. The bottom panel is the count of unusable columns since the last converged solve; the dashed line is the stop at 3, and the cross marks the loop where the run stops before it writes a row. $T_\mathrm{magma}$ is not plotted, because it differs between computers by more than the plot comparison allows; the test asserts its fall.

??? info "Test details"
    - Reference: the recorded $F_\mathrm{atm}$ of the last converged row (exact); $T_\mathrm{magma}$ falls from row 7 to the last row; no Aragog call fails, so no interior step keeps its previous state; the miss of each checked call is at most the bound of the check; the stop at the third unusable column since the last converged row.
    - Tolerance: relative 1e-12 for the carried flux. The Aragog calls at $t = 0$ span no time, so the closure check does not cover them.
    - Test id: `tests/atmos_clim/test_slow_carried_flux_coupled.py::test_a_coupled_run_carries_the_last_converged_flux_over_filled_columns`
    - Command: `pytest -m slow tests/atmos_clim/test_slow_carried_flux_coupled.py --validation-plots`
