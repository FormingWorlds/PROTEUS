# wrapper.py Validation

## What this page checks

This page checks what PROTEUS does when the atmosphere returns fluxes that cannot set the energy balance of the planet. The atmosphere model AGNI computes the fluxes of one column of atmosphere, from the surface to the top, with the radiative transfer code SOCRATES, band by band across the spectrum. Where SOCRATES returns a flux that is not a number, AGNI stores 1 W m$^{-2}$ in its place (the fill value). Without a check, the interior then cools by a flux that no radiation produced.

Validation means that we run the code on a case where we know the right answer and check that the code gives it. Case 1 is a test in the test suite: it gives the real AGNI a failed steam column and checks the fluxes of the row. Case 2 is a coupled run, not a test, that shows the effect on the planet. Each case below says why the check exists, what it tests, how we know the right answer and why it matters. A box "Test details" ends each case.

The mechanism is explained in [The coupling loop](../../Explanations/coupling_loop.md#fluxes-from-a-column-that-cannot-set-the-energy-balance).

## Source under test
`src/proteus/atmos_clim/agni.py` (`nonphysical_column`) and `src/proteus/atmos_clim/wrapper.py` (`carry_converged_fluxes`)

## A failed steam column at the fill value takes the last converged fluxes

**Why this check exists.** At pure steam and 270 bar, an AGNI solve with the Proudspire 64-band file fails in every attempt, and every band at the top of the atmosphere holds the fill value. A check that misses the fill value, or a row that keeps the fluxes of this column, gives the interior a cooling flux of $-130$ W m$^{-2}$.

**What it tests.** The test runs `run_atmosphere` with the real AGNI, SOCRATES and the Proudspire 64 file. A full solve at this state takes from 2 to over 30 minutes, so the test sets the temperatures and mixing ratios that a failed solve left and runs 1 radiative-transfer call in place of the solver iteration. It asserts that all 64 longwave bands at the top hold the fill value, read from AGNI. It asserts that the row then holds $F_\mathrm{atm}$, $F_\mathrm{olr}$, the outgoing shortwave flux $F_\mathrm{sct}$ and the Bond albedo of the last converged solve, and the flag `atm_converged` = -1. A control column with the same temperatures and the mixing ratios the call started from must have no band at the fill value.

**How we know the right answer.** The fill value is a constant of AGNI, and the carried fluxes are the recorded values of the last converged solve, so both are known exactly.

**Why it matters.** The interior takes $F_\mathrm{atm}$ as the heat it loses in the next step. With the check, a column at the fill value cannot set that heat loss.

![Upward longwave flux at the top per band for the failed steam column and the control column](../../assets/validation/atmos_clim_steam_fill_column.svg#only-light){ width="80%" }
![Upward longwave flux at the top per band for the failed steam column and the control column](../../assets/validation/atmos_clim_steam_fill_column_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the band of the Proudspire 64-band file and the y-axis the upward longwave flux at the top of the atmosphere, on a log scale. The thick flat line is the failed column: every band holds the fill value, 1 W m$^{-2}$. The thin line is the control column, with fluxes from about $10^{-7}$ to about 200 W m$^{-2}$. A pass means that the failed column lies on the fill value in all 64 bands and that the control column has no band on it.

??? info "Test details"
    - Reference: AGNI constant `FILL_FINITE_FLUX` and the recorded converged fluxes (exact).
    - Tolerance: exact for the fill value; relative 1e-12 for the carried fluxes.
    - Test id: `tests/atmos_clim/test_slow_steam_fill_column.py::test_a_filled_steam_column_takes_the_last_converged_fluxes`
    - Command: `pytest -m slow tests/atmos_clim/test_slow_steam_fill_column.py --validation-plots`

## A coupled run keeps cooling over filled columns

**Why this check exists.** The first case checks one call. This case checks that the interior of a coupled run keeps cooling when the atmosphere returns filled columns.

**What it tests.** The run uses `input/minimal.toml` with the Proudspire 64 file, the real AGNI and the real Aragog interior. At rows 8, 9, 14, 15 and 16 the output of the real AGNI solve is replaced by the filled steam column: $F_\mathrm{atm} = -130$ W m$^{-2}$ and $F_\mathrm{olr}$ = 64 W m$^{-2}$. Without the check, these rows keep $F_\mathrm{atm} = -130$ W m$^{-2}$. With the check, the rows take the flux of the last converged solve, and the run stops with status 22 at row 16, the third such column since the last converged solve (row 13).

**How we know the right answer.** Rows 0 to 7 are equal in both runs. A planet that loses heat at the rate of the last converged solve keeps cooling, and its magma temperature $T_\mathrm{magma}$ keeps falling.

**Why it matters.** Without the check, $T_\mathrm{magma}$ rises on these rows, from 4147.7 K to 4149.8 K between rows 14 and 17, while the converged rows cool by 13 to 20 K per row.

![Net flux at the top and magma temperature per row of the coupled run, with and without the check](../../assets/validation/atmos_clim_carried_flux_coupled.svg#only-light){ width="80%" }
![Net flux at the top and magma temperature per row of the coupled run, with and without the check](../../assets/validation/atmos_clim_carried_flux_coupled_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the row of the run. The top panel is the net flux at the top $F_\mathrm{atm}$, in MW m$^{-2}$, and the bottom panel $T_\mathrm{magma}$. The grey bands mark the rows with the filled column. The dashed line is the run without the check, the solid line the run with it. A pass means that the solid line keeps the flux of the last converged row in the grey bands and that its $T_\mathrm{magma}$ keeps falling.

**Known limit.** This case is a run, not a test in the test suite: a coupled run of this length does not fit the CI time limits.

??? info "Test details"
    - Reference: rows 0 to 7 of both runs, equal; the recorded converged flux on the carried rows.
    - Tolerance: none (run evidence).
    - Test id: none. A run script replaces the AGNI output at the listed rows after the real solve; it is not kept in the repository.
    - Command: `proteus start -c input/minimal.toml` with `atmos_clim.spectral_group = "Proudspire"` and `atmos_clim.spectral_bands = "64"`, and the AGNI output replaced at rows 8, 9, 14, 15 and 16.
