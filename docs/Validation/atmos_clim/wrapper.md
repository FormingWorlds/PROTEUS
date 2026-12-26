# Validation: a column that cannot set the energy balance

## What this page checks

This page checks what PROTEUS does when the atmosphere returns fluxes that cannot set the energy balance of the planet. The atmosphere model AGNI computes the fluxes of one column of atmosphere, from the surface to the top, with the radiative transfer code SOCRATES, band by band across the spectrum. Where SOCRATES returns a flux that is not a number, AGNI stores 1 W m$^{-2}$ in its place (the fill value). Without a check, the interior then takes a heat flux that no radiation produced. We call such a column an unusable column; a column at the fill value is one kind.

Case 1 gives the real AGNI a failed steam column and checks the fluxes of the row. Case 2 is a coupled run that shows the effect on the planet. In both, the right answer is known exactly. Cases 3 and 4 take stored solves that did not converge and compare the flux that PROTEUS writes for them with an estimate from converged rows: single solves and short gaps in case 3, and 13 solves in a row on a planet that hardly cools in case 4. We call the flux that a rejected solve returns its own flux.

The mechanism is explained in [The coupling loop](../../Explanations/coupling_loop.md#fluxes-from-a-column-that-cannot-set-the-energy-balance).

## Source under test
`src/proteus/atmos_clim/agni.py` (`nonphysical_column`), `src/proteus/atmos_clim/wrapper.py` (`carry_converged_fluxes`, `rejected_row_carries`) and `src/proteus/interior_energetics/timestep.py` (`next_step`, the hold of case 2)

## A failed steam column at the fill value takes the last converged fluxes

**Why this check exists.** At pure steam and 270 bar, an AGNI solve with the Proudspire 64-band file fails in all 3 attempts, and every band at the top of the atmosphere holds the fill value. A check that misses the fill value, or a row that keeps the fluxes of this column, gives the interior a net flux of $-130$ W m$^{-2}$. $F_\mathrm{atm}$ is the net upward flux, so this negative value heats the planet instead of cooling it.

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

**How to read the plot.** The x-axis is the row of the run; the grey bands mark the loops with the filled column. The top panel is $F_\mathrm{atm}$ of each row divided by $F_\mathrm{atm}$ of the last converged row up to it. A converged row is 1 by construction, and the test asserts 1 on each carried row; a rejected row that keeps its own flux can lie off 1. The bottom panel is the count of unusable columns since the last converged solve; the dashed line is the stop at 3, and the cross marks the loop where the run stops before it writes a row. $T_\mathrm{magma}$ is not plotted, because it differs between computers by more than the plot comparison allows; the test asserts its fall.

??? info "Test details"
    - Reference: the recorded $F_\mathrm{atm}$ of the last converged row (exact); $T_\mathrm{magma}$ falls from row 7 to the last row; no Aragog call fails, so no interior step keeps its previous state; the miss of each checked call is at most the bound of the check; the stop at the third unusable column since the last converged row.
    - Tolerance: relative 1e-12 for the carried flux. The Aragog calls at $t = 0$ span no time, so the closure check does not cover them.
    - Test id: `tests/atmos_clim/test_slow_carried_flux_coupled.py::test_a_coupled_run_carries_the_last_converged_flux_over_filled_columns`
    - Command: `pytest -m slow tests/atmos_clim/test_slow_carried_flux_coupled.py --validation-plots`

## A solve that did not converge writes a flux close to its converged neighbours

**Why this check exists.** AGNI finds the temperature profile by iteration. When it reaches the iteration limit in all 3 attempts, PROTEUS rejects the solve. The column can still look usable, with a net flux at the top that is far from balance. In 1 stored run of a planet that cools at 16 W m$^{-2}$, 3 rejected solves gave about 7 W m$^{-2}$, and in the next step the interior lost heat at less than half of the rate that the converged rows on both sides give.

**What it tests.** The data are the rows around 90 rejected solves of 26 stored runs: the last converged row, the rejected rows, and the next converged row. These runs kept the own flux of each rejected solve, so the file holds that flux. The test gives the rows to `run_atmosphere` in their order, with the stored output in place of the AGNI call, and reads the $F_\mathrm{atm}$ that PROTEUS writes. That is the flux of the last converged solve for the first 3 rejected solves in a row. After that it is the own flux, since $T_\mathrm{magma}$ has moved by more than 1 K in the only gap with more than 3 rows.

**How we know the right answer.** The converged rows on both sides give the reference: $F_\mathrm{atm}$ between them, linear in time. The error is the relative difference from this reference. It is an estimate, because the planet of the stored run cooled with the own fluxes between these rows.

**Why it matters.** $F_\mathrm{atm}$ is the heat that the interior loses in the next step.

![Error of the written flux against the error of the own flux for 90 rejected solves](../../assets/validation/atmos_clim_rejected_solve_flux.svg#only-light){ width="80%" }
![Error of the written flux against the error of the own flux for 90 rejected solves](../../assets/validation/atmos_clim_rejected_solve_flux_dark.svg#only-dark){ width="80%" }

**How to read the plot.** Each circle is 1 rejected solve. The x-axis is the error of its own flux and the y-axis the error of the flux that PROTEUS writes, both on a log scale. A pass means that every circle lies below the dashed line at 0.15. Circles below the dotted line are solves where the carried flux is closer than the own one. The circles on the right are the reason for the rule: 25 own fluxes are off by more than 0.25, the largest by 5.9. Circles above the dotted line are the cost: there the own flux was closer, and the carried flux is off by up to 0.12. Circles on the line kept their own flux, as the fourth or a later rejected solve in a row, or have 2 equal errors.

**Known limit.** Only 3 of the 90 solves are the third in a row, so these data do not set the limit of 3 sharply: the largest error is 10 % when only 2 solves in a row take the carried flux, 12 % with 3, and 18 % with 4.

??? info "Test details"
    - Reference: linear interpolation in time between the converged rows on both sides (`tests/data/atmos_clim/rejected_solves.csv`).
    - Tolerance: relative 0.15 for each of the 90 rows. The largest error of a carried flux in the data is 0.122.
    - Test id: `tests/atmos_clim/test_nonphysical_column.py::test_a_rejected_solve_writes_a_flux_near_its_converged_neighbours`
    - Command: `pytest tests/atmos_clim/test_nonphysical_column.py -k neighbours --validation-plots`

## A long gap on a slowly cooling planet keeps the last converged flux

**Why this check exists.** In a stored run of a planet of about 2 Earth masses, AGNI rejected 13 solves in a row at 15.6 Myr. The last converged net flux at the top was 13.7 W m$^{-2}$, and the rejected solves gave between 205 and 216 W m$^{-2}$ or between $-133$ and $-136$ W m$^{-2}$. This run kept these own fluxes. The magma temperature $T_\mathrm{magma}$ then moved up and down by 1 to 7 K per step, although the planet cools by 0.02 K per step at the converged flux. A limit of 3 carried rows ends inside such a gap.

**What it tests.** The test gives the 13 stored solves to `run_atmosphere` in their order, with the stored output in place of the AGNI call, and reads the $F_\mathrm{atm}$ that PROTEUS writes. The stored $T_\mathrm{magma}$ contains the swings, so the test cannot use it. It lowers $T_\mathrm{magma}$ by 0.019 K per row, which is the stored change in the first step after the converged solve, the only step that ran at the converged flux. After 13 rows, $T_\mathrm{magma}$ has moved by 0.24 K, so each row must take the flux of the last converged solve.

**How we know the right answer.** The same planet also ran from a start whose temperature above the liquidus was larger by a factor of 1 + 10$^{-6}$. That run had 2 gaps, of 9 and 7 rejected solves, and converged again after each of them. The 4 converged rows next to these gaps lie between 1672 and 1680 K, on both sides of the swings. All 4 follow 1 straight line $F_\mathrm{atm}(T_\mathrm{magma})$ to better than 1 %. The value of this line at the $T_\mathrm{magma}$ of each row is the reference. It is an estimate: the 13 rows are up to 0.24 K cooler than the coolest of the 4 rows, so the line is extended by 3 % of its length.

**Why it matters.** The interior loses $F_\mathrm{atm}$ in the next step. A wrong flux of 214 W m$^{-2}$ removes in 1 step about 16 times the heat that the planet loses, and a negative one heats it.

![Own flux, written flux and reference for 13 rejected solves in a row, and their errors](../../assets/validation/atmos_clim_long_rejected_gap.svg#only-light){ width="80%" }
![Own flux, written flux and reference for 13 rejected solves in a row, and their errors](../../assets/validation/atmos_clim_long_rejected_gap_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis counts the solves since the last converged one, which is 0. The top panel shows $F_\mathrm{atm}$: the squares are the own fluxes of the rejected solves, the filled circles the flux that PROTEUS writes, and the line the reference. The bottom panel shows the relative error of both fluxes, on a log scale. A pass means that each filled circle lies below the dashed line at 5 %. The error of the written flux grows with each row, because the planet cools away from the last converged state. The errors of the own fluxes must be above 1000 %. These fluxes come from the stored run, whose $T_\mathrm{magma}$ was up to 3.8 K away; on the line, 3.8 K change the flux by 3.4 W m$^{-2}$, far less than these errors.

**How the limits of 1 K and 30 solves do in other runs.** These limits are choices. To see their effect, we took the converged rows of 140 stored runs, which are not part of this repository. From each of 18,596 rows, we followed the converged flux for up to 30 rows, until $T_\mathrm{magma}$ had moved by more than 1 K. The largest change on the way, relative to the flux at the start, was 1.0 % in the median, and at most 23 % for 99 % of the rows. The flux more than doubled in 35 cases, all with less than 13 W m$^{-2}$ at the start: near the energy balance, $F_\mathrm{atm}$ is a small difference between 2 large fluxes.

**Known limit.** The test does not run the interior, so it does not show that a coupled run stays calm over the gap.

??? info "Test details"
    - Reference: the least-squares line $F_\mathrm{atm}(T_\mathrm{magma})$ through the 4 converged rows next to the 2 gaps of the perturbed run (`tests/data/atmos_clim/rejected_solves.csv`, gaps `long_gap_9` and `long_gap_7`).
    - Tolerance: relative 0.05 for each of the 13 rows; the largest error is 0.026. The 4 converged rows must lie on the line to 0.01.
    - Test id: `tests/atmos_clim/test_nonphysical_column.py::test_a_long_gap_writes_the_flux_of_the_converged_rows_at_the_same_t_magma`
    - Command: `pytest tests/atmos_clim/test_nonphysical_column.py -k long_gap_writes --validation-plots`
