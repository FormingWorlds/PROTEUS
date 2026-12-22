# Compare planetary regimes

Use this check to see whether a change to PROTEUS alters a planet's
evolution or the time it takes to compute it. Choose from 27 cases in
`input/regimes/` and submit them with `tools/regime_set.py`.
Compare the results with a reference and the previous batch. Agreement
measures reproducibility. It cannot establish physical accuracy.

## Select a case

| Cases | What to check | Required end |
|---|---|---|
| 0 | Earth with the target checkout's `input/all_options.toml` | 12 steps |
| 1 | CHILI Earth | Radiative balance for the weekly check |
| 2 | CHILI Venus | 5% melt |
| 3, 4 | Half an Earth mass and a 3 Earth mass planet with a live core | 1% melt or 24 h of run time |
| 5, 6 | Deep mantle and a small core | 12 steps, with a restart after 8 steps in 6 |
| 7, 8 | TRAPPIST-1 b and a planet without escape | Radiative balance |
| 9 | Energy-limited escape at 0.1 au | Pressure at or below 0.001 bar |
| 10, 11 | TOI-561 b and a long-lived magma ocean | 12 steps around stellar ages of 10 and 1 Gyr |
| 12 | Low stellar flux | 1% melt or 24 h of run time |
| 13, 14 | Reducing and oxidising atmospheres | Radiative balance |
| 15, 16 | Steam overtakes nitrogen, or a wet mantle | 12 steps |
| 17 | GJ 9827 d | 1% melt or 24 h of run time |
| 18 | TOI-500 b analogue at 0.01 au | 12 steps around a radius minimum |
| 19 | Tidal heat on an eccentric orbit | 1% melt |
| 20, 21 | A satellite near evection and an impact after partial solidification | 12 steps around the event |
| 22, 23 | Extreme oxygen fugacity and a nitrogen-rich mantle | 12 steps |
| 24, 25 | Inner orbits around stars of 0.2 and 1.2 solar masses | 12 steps |
| 26 | A thin atmosphere with the ZEPHYRUS dispatcher | Pressure at or below 0.001 bar |

## Choose the stop and spectrum

The CHILI cases use static structures and 48 Dayspring bands. The other
cases use 64 Proudspire bands. Case 0 reads the target options at run time
with the prescribed spectrum and short stop rules. Cases 5 and 22 use
atmodeller. The other cases use CALLIOPE. Add `--positive` to both commands
for the IW+6 variant of case 22. Its usual value is IW-6.

CHILI cases 1, 2 and 7 keep oxygen fugacity fixed. The other numbered
cases use the initial chemistry at the specified oxygen fugacity to set
the oxygen budget. The fugacity can then change. Case 0 takes its oxygen
settings from the target checkout.

### When a case ends

Only cases 1, 7, 8, 13 and 14 use the radiative balance stop. Use
balance for the weekly Earth check. The CHILI Earth endpoint of 5% melt
requires a separate run without the balance stop. In case 7, a stop at
5% melt before radiative balance fails the check.

For the weekly balance cases PROTEUS must return status 14 in strict mode. Each of the final 2 rows must
have a converged atmosphere with fresh fluxes. The tool subtracts the tidal and
radiogenic fluxes from the atmospheric flux. The absolute residual must
not exceed 1 W m⁻² plus 0.1% of the absolute atmospheric flux.
Compare the final melt fraction with the reference at this stop.

For cases 3, 4, 12 and 17 without `--short`, the submitted copy sets
`params.stop.clock.maximum` to 86400 s. PROTEUS stops at the first accepted step
that meets either condition.

- **Solid** (status 10). The mantle melt mass fraction `Phi_global` falls
  to or below `params.stop.solid.phi_crit` (0.01).
- **24 h** (status 11). The elapsed run time reaches 24 h while the melt
  fraction still exceeds 0.01. Use this row even if the planet needs
  more time to solidify.

For 24 and 25, the inputs use the larger of the fluid Roche limit for an Earth analogue
and twice the largest stellar radius on the [MORS track](../Reference/config/star_orbit.md)
with `tracks = "spada"` from 10 Myr to 5 Gyr.
The radius sets the distance in both cases.

## Submit a run

Use an installation at the exact commit to test. Keep the source, target
inputs and module checkouts free of tracked edits. The SOCRATES build
writes `make/Mk_cmd`, which the check excludes. Checkouts of the same
module must have the same commit, even if the directory names differ
only in case.

A start is one run of a case with a given seed. Each job records its
installation in `manifest.json`.

| Field | What the job records | Must agree across starts |
|---|---|---|
| `modules` | Commit of each module under its lower-case name | Yes |
| `python` | Python interpreter version | Yes |
| `packages` | First distribution of each name on the Python package search path | Yes |
| `tables` | Data checksums, excluding generated Zalmoxis caches | Yes |
| `rad_dir` | Value of `RAD_DIR` | No |
| `julia_manifest_sha256` | SHA-256 checksum of the active Julia project's `Manifest.toml` after the run, when available | No |

The tool does not compare individual Julia packages or SOCRATES compiler
settings.

Populate the data directory first. Each job runs offline on one CPU.
Choose a new ledger directory for each batch. The ledger contains each
input, job ID and command. Keep the same host class and CPU model for
each case.

```bash
python tools/regime_set.py submit --ref origin/main --install main \
    --host norma2 --ledger output_files/week01 --case 1 3 6
```

The Norma command needs the site's `norma` client. On Habrok, run the command
in the activated installation on a shared filesystem. Use `--host habrok`
and omit `--install`. Slurm must have access to the ledger. Set `PROTEUS_DIR`,
`RAD_DIR` and `FWL_DATA` in the job environment. To select a separate data
directory, pass its absolute path on the compute node with `--data`.

A second submission to the same case directory fails.
A duplicate case, incompatible options or
an existing job folder stops the entire request before submission. Inspect the scheduler before retrying a submission
that lost its connection. Use a new directory for the retry.

### Stop at 1 Myr

For cases 3, 9 and 13, add `--short` to both `submit` and `collect`.
Omit `--restart`, `--method`, `--hysteresis` and `--positive`.
The tool changes only the submitted copy and records the result under
a separate name, for example `13-short`. The short copy disables the
pressure, balance and solidification stops. The time limit must stop the
run (status 13) on the first step that reaches or exceeds 1 Myr.
For full runs, see [Choose the stop and spectrum](#choose-the-stop-and-spectrum).

## Recreate a late state

Submit 10, 11, 15, 18, 20 and 21 separately from the other cases. Add
`--prepare` to the submission. A control run locates the event. The tool
replays the input to 4 advances before the event, then resumes from the
saved files. For 21 it schedules the impact from `impact.csv` at the first
control row below 40% melt. An absent event fails the check. Regenerate
these states on the target installation whenever the model or tables change.

For case 20, the tool reads the satellite file from the target checkout.
It uses the first active evection zone in the orbit snapshots. An infinite
time step cap means there is no limit and says nothing about the zone.
For case 21, the tool checks the melt fraction on the impact step immediately
before the impact changes the mantle.

### Test the step size

For step size tests on 1, 4, 9 and 17, use `--method adaptive` or
`--method maximum` and `--hysteresis 0` or `--hysteresis 3`. Run each control
without a restart. Repeat with `--restart N` at 8 advances, at the first
subsequent decrease in the adaptive step and before a late transition.
Choose the steps at matching ages for the maximum step control. Use the same
options when you collect the results.

## Collect and compare

After the jobs exit, compare the results with the reference and the
previous batch. Prepare a [reference](#measure-the-scatter-for-a-new-reference)
in `output_files/reference` first. For the first comparison, give that
directory to both options. For later weeks, set `--previous` to the last
comparison directory. Repeat the first comparison procedure if the new
reference uses different sample ages.

```bash
python tools/regime_set.py collect --ledger output_files/week01 --case 1 3 6 \
    --reference output_files/reference --previous output_files/reference
```

Use `--local` to read results already on disk. For an initial measurement
without a pass verdict, use a separate ledger. Its `-plain.csv` files
cannot serve as a reference or a previous batch.

```bash
python tools/regime_set.py collect --ledger output_files/trial --case 1 3 6 --measure
```

Read `report.json` and the case CSV files. Times use years, elapsed time
uses seconds, temperature uses K, radius uses m, pressure uses bar and
flux uses W m⁻². The tool interpolates at common ages and at downward
crossings of melt fractions 0.95, 0.40, 0.05 and 0.01. It excludes jumps
from impacts. It checks the mass reservoirs and reconstructs the heat
ledger. With fixed oxygen fugacity the oxygen inventory can change.
For case 6, the fields with the prefix `restart_` give the maximum
absolute differences from an uninterrupted 20-step run over the 12
resumed advances.

### Measure the scatter for a new reference

The scatter of a metric is its largest absolute departure from the plain
run (seed 0). Each positive seed perturbs the initial state of the CVODE
time integrator with Gaussian relative noise of standard deviation 10⁻¹⁴.

Each seed gives one start. This example uses case 12.

1. Submit the plain run and repeat it with `--seed 1` in the same ledger.
2. Collect with `--measure --scatter 2`. This writes `12-pair.csv`.
   Only full cases 3, 4, 12 and 17 also write trajectories (`12-pair.npz`).
3. Read `12-pair` in `report.json`. The list `above_half_percent` names
   equal-age samples where the difference exceeds 0.5% of the absolute
   plain value. When the plain value is zero, any difference counts.
   If the state is `MEASURED` and the list is empty, the pair suffices.
   Investigate a `REVIEW` even if the list is empty.
4. If the list contains samples, submit one run with `--seed 2` and one
   with `--seed 3` in the same ledger. The collector submits no jobs.
   Collect with `--measure --scatter 4` or `--measure --scatter`.
   The collector compares the first 2 starts with the saved pair.
   A mismatch fails the case. The pair files and report entry stay intact.
   For case 12 the 4 starts give `12.csv` and `12.npz`.

### Request a weekly comparison

Start **Planetary regime report** manually on `main`. It has no schedule.
The `regime-request` artifact records the commit, run ID and proposed
placement. The table covers the numbered cases. The controller assigns
the additional variants separately. The workflow submits no simulations.

| Host | Cases |
|---|---|
| GitHub Linux | 00, 05, 06, 16, 22 (IW-6), 23, 24, 25 |
| Norma | 01, 02, 03, 04, 07, 08, 09, 10, 11, 12, 13, 14, 15, 17, 18, 21 |
| Norma, known failures | 19, 20, 26 |

An external controller must return a `regime-report` event with the
original `run_id` and `sha` strings. Its `cases` object needs a result for
each two-digit case and for `22-plus`, `03-short`, `09-short` and `13-short`.
Each result needs a `verdict` of `pass`, `review`, `fail` or `missing`.
Use lower case for `PASS`, `REVIEW` and `FAIL`. Report a `TIMEOUT` as
`fail` and an absent result as `missing`. A measurement alone gives no
verdict. Only `pass` clears a case, including a known failure.
The report does not block a merge.

### Select the weekly reference

Do not store reference values for a case with a saturated atmosphere
until the treatment of condensation heat is settled.

A reference needs 2 or 4 starts. For the weekly check, use a separate
ledger and only seed 0. The collector rejects either input folder as
the weekly ledger. If the weekly ledger holds a pair CSV for a case,
the collector records `FAIL` for that case and retains the pair entry.
Each case entry gives the latest result.

For case 12, for example, the collector reads `12.csv` in each input
directory if present and otherwise reads `12-pair.csv`. The report gives
`reference_file` and `reference_starts` once the collector reads the
reference. It gives `previous_file` and `previous_starts` after the second
comparison succeeds. The reference scatter sets both tolerances.

### When an earlier result cannot be used

The collector saves the current CSV and the reference comparison before
it opens the previous batch. For full cooling cases it also saves the
measured end states.

| Problem | Verdict | What the collector saves |
|---|---|---|
| Missing, unreadable or incompatible reference | `FAIL` | No new CSV or comparison |
| Previous batch missing, incomplete, unreadable, incompatible or too large for the CSV reader | `REVIEW` | The current CSV and the reference comparison |

Read `reason` for the cause and the name of the previous file. For an
incompatible batch, check the machine, sample ages, stop and input
settings. A failure of the current run or its checks remains `FAIL`.

### Check the outcome

A missing current result, a non-finite value or the wrong end state fails the
check. The external time limit is 24 h. Full cases 3, 4, 12 and 17
allow 25 h for the whole job, including preparation and output.
For a restart in case 4 or 17, the tool subtracts the elapsed run time
before the restart from the 24 h budget. Exhaustion of that budget before
the restart or exit code 124 gives `TIMEOUT`. Exit code 137 gives
`FAIL` because it does not identify the cause of the kill. Neither gives
a measurement.

Read `state` in `report.json`. A successful measurement gives
`MEASURED`. For a full cooling track, different end states or melt
crossings between starts give `REVIEW`. In all other cases, including
the balance stop in case 01, different melt crossings give `FAIL`.

A comparison gives `PASS` when both comparisons agree within scatter and
cost limits. For `REVIEW`, read `reason` for a file or compatibility
problem and `changes` for differences in the measurements. The
tool reports shifts outside scatter and costs above 1.5 times either
comparison. It marks shifts above 1% in temperature, melt fraction,
radius and melt crossing times for the owner. Record the commit range,
cause and size of each accepted shift separately. Keep the original
reference so a series of small changes remains visible. Replace it only
in a dedicated pull request. Keep the compact CSV files below 1 MB in total.

### Compare cooling histories before solidification

For full cases 3, 4, 12 and 17, a trajectory contains the accepted steps
through the first solid row or the 24 h stop. A later remelt cannot
extend it. Different end states give `REVIEW`.

Each comparison starts at the latest initial age and ends at the
earliest endpoint among the trajectories in its row.

| Operation | Trajectories that set the interval |
|---|---|
| `--measure` | Current batch |
| Compare with the reference | Current batch and reference |
| Compare with the previous batch | Current batch, reference and previous batch |

The tool calculates the reference scatter separately over each interval.

- The tool samples physical fields at 25%, 50% and 75% of the interval.
  It interpolates cumulative masses at both boundaries to calculate changes.
- Peak errors use only accepted rows in the interval, including exact
  endpoints. Only `E_residual_cons_frac` excludes age zero. Cumulative
  residuals retain contributions from before a restart.
- `solid_yr` is the age of the first accepted solid row, even beyond the
  common interval. It depends on step size. A shift above 1% outside
  the scatter requires owner review.

Keep the compressed `.npz` beside its CSV. The CSV records the checksum and the
number of metrics. The collector requires both. The CSV summarises the batch over its own interval. A damaged or missing
trajectory, an empty interval or a peak without accepted samples gives
`FAIL` for the current batch or reference. If only the previous batch
causes the problem, the verdict is `REVIEW`.
The tool never extrapolates or interpolates across impacts.
An impact in the trajectory fails the
[mass check](#how-the-tool-checks-masses-and-atmosphere-files).

### Read the report for the 4 cooling cases

In `report.json`, check the interval of each quantity.

- `comparison_end_yr` and `comparison_wall_s` give the end age and elapsed
  seconds of the plain run over the measurement or reference interval.
  `previous_end_yr` and `previous_wall_s` give the corresponding values
  for the comparison with the previous batch. This interval can be shorter.
- `endpoints_yr` and `end_states` give each trajectory's endpoint and
  state (`solid` or `24 h`), plain run first. A failure before the
  collector records the end state gives `end_states = ["failure"]`.
  Check `reason` to distinguish a run failure from a reference error.
  A ledger conflict after measurement gives `FAIL` but keeps the measured end state.
- `diagnostics` covers the plain run from age zero through its trajectory
  endpoint, including rows before a restart.
- Checks and flags cover the full run. Steps and `wall_s` cover the timed
  run through its stop.

## How the tool checks energy and solver cost

Read `flags` in `report.json` for the run without a seed. With
`--scatter`, read `seed_flags` for each perturbed start. The checks
include the rows before a restart.

### Surface temperature

When PROTEUS limits a rise in surface temperature, the row has
`T_magma_clipped = 1`. The report adds `T_magma_clipped` to `marks`
if any row has this flag. The mark alone does not fail a case.
`clipped_rows` counts these rows. `first_clip_yr` and `last_clip_yr`
give their first and last ages in years, or `null` if there are none.

`max_fall_K` gives the largest decrease in `T_magma` over one step,
from rows 30 to 31 onwards. Row 1 is the last state at age zero.
The value is zero if the temperature never falls over these steps
and `null` if there are fewer than 31 rows.
`aragog_version` gives the version in the run log, or `null` if the
log lacks a version. The case CSV records it with the PROTEUS commit.

### Energy residual

`E_residual_cons_frac` measures the difference between the cumulative
heat change and the predicted change, relative to the magnitude of the
heat change. The [output reference](../Reference/output.md#energy-conservation-columns)
gives the formula and its 1 J lower bound on the denominator.
After the rows at age zero, an absolute residual above 0.01 fails the case,
even during measurement. `max_abs_residual` gives the peak magnitude.
`first_excess_yr` gives the first age above the limit or `null` if the
residual stays within it.

### Peaks in core heat flux

`booked_cmb_flux_spikes` lists the age (`time_yr`) and flux (`flux_W_m2`)
of isolated peaks at the core-mantle boundary (CMB). The tool divides the energy
recorded in `step_dE_F_cmb_J` by the step duration in seconds and the core
area in square metres at the start of the step. The flux magnitude must
exceed 1 W m⁻² and 10 times both neighbouring magnitudes. The rates of
change of CMB temperature in the peak step and the next step must have
the same sign and agree within a factor of 2, or both be zero. A peak
in the recorded energy alone cannot establish a change in core cooling.

### Solver cost and wall time

In the Aragog entropy solver logs under `planet`, `ledger_misses` counts
CMB closure warnings, including refused calls that the solver repeats at
a tighter tolerance. `max_internal_steps` gives the largest step count
with a matching start line, even for an attempt that failed.
`call_start_yr`, `call_end_yr` and `phi_init` give its start, requested end
and initial melt fraction. Missing logs give `null`.

`max_row_s` measures elapsed wall time between accepted rows. The first
row after a restart includes the time to initialise the new process.
More than 20,000 internal steps in one call adds `many_internal_steps`
to `marks`. More than 300 s for one row adds `slow_row`. Neither mark
fails the case.

## How the tool checks masses and atmosphere files

For hydrogen, carbon, nitrogen, sulphur and oxygen, the tool adds the masses in
the atmosphere, liquid, solid, condensates and sealed reservoir. On
each row, it compares this sum with the total for the element. This check excludes noble gases.
The allowed difference in kg is the total times `outgas.solver_rtol`
plus the smaller of `outgas.mass_thresh` and 10,000 kg. This cap on
the absolute margin prevents a large chemistry threshold from hiding
a deficit in a trace element. A depleted reservoir gets only the
absolute margin.

The tool prints the largest absolute error in kg for each element.
It checks the phases of buffered oxygen too, but excludes it from the
escape budget because its source can change the total.

The tool checks the inventory even when escape is off. In that case the
expected escape loss is zero. For escape, the tool multiplies the element rate at the end of each step by its
duration in seconds to obtain the requested mass. The tool estimates the loss of each element from
`esc_step_kg` times its share of the total rate. A separate cap on one
element can change that share. The tool adds this loss
and any mass deleted at the reservoir floor to the final mass. The sum
must agree with the initial inventory to within 1%. For an initially
absent element the tool uses the absolute limit of 10,000 kg. An impact
can supply or strip material, so the escape check excludes the impact step.
The 4 full cooling cases also require an uninterrupted trajectory.
If the budget fails, check for a cap on an individual element or mass
removed at desiccation before attributing the difference to escape.

Each AGNI snapshot must record scalar flags. The allowed pairs for
`(flag_continuum, transparent)` are `(y, n)` and `(n, y)`.
