# Compare planetary regimes

Use this check to see whether a change to PROTEUS alters a planet's
evolution or the time it takes to compute it. Choose from 27 cases in
`input/regimes/` and submit them with `tools/regime_set.py`.
A batch contains the runs that you submit together. Its directory is the
ledger. The reference is a fixed set of measurements. Compare with
the reference to detect a gradual drift, and with the preceding batch
to detect a change since the last check. Agreement measures
reproducibility. It cannot establish physical accuracy.

For a first check, [choose a case](#select-a-case),
[prepare the installation](#submit-a-run) and
[measure a reference](#measure-the-scatter-for-a-new-reference).
For a weekly check, [submit](#submit-a-run) the unperturbed run,
[collect the results](#collect-and-compare) and
[read the verdict](#check-the-outcome).

## Select a case

| Cases | What to check | Required end |
|---|---|---|
| 0 | Earth with the target checkout's `input/all_options.toml` | 12 steps |
| 1 | CHILI Earth | Radiative balance for the weekly check |
| 2 | CHILI Venus | 5% melt |
| 3, 4 | Half an Earth mass (03) and 3 Earth masses with a live core (04) | 1% melt or 24 h of run time |
| 5, 6 | Deep mantle and a small core | 12 steps, with a restart after 8 steps in 6 |
| 7, 8 | TRAPPIST-1 b and a planet without escape | Radiative balance |
| 9 | Energy-limited escape at 0.1 au | Pressure at or below 0.001 bar |
| 10 | TOI-561 b near a stellar age of 10 Gyr | 12 steps around the age of 10 Gyr |
| 11 | A new stellar spectrum above a partly molten mantle | 12 steps around the new spectrum |
| 12 | Low stellar flux | 1% melt or 24 h of run time |
| 13, 14 | Reducing and oxidising atmospheres | Radiative balance |
| 15 | Hydrogen leaves the gas and CO2 passes it | 12 steps around the event |
| 16 | A wet mantle | 12 steps |
| 17 | GJ 9827 d | 1% melt or 24 h of run time |
| 18 | TOI-500 b analogue at 0.01 au | 12 steps around the first contraction of the molten planet |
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

CHILI cases 1, 2 and 7 have columns that start at 0.0001 bar. They set the
[transparent limit](../Explanations/coupling_loop.md#when-does-agni-treat-the-atmosphere-as-transparent)
`atmos_clim.agni.psurf_thresh` to 0.1 bar, the value of the CHILI protocol.
PROTEUS refuses the default of 0.0001 bar for them, because it leaves no room for
the pressure grid. The other numbered cases use the default.

Case 19 solves the tides raised by the star with the `solid1d-relax` solver of
[Obliqua](../Reference/config/star_orbit.md#obliqua-tides-orbitobliqua). It has no separate fluid tide.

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

Case 26 falls below its stop pressure of 0.001 bar after about 35 yr. Its
input therefore sets `params.stop.time.minimum` to 1 yr. With the default of
1000 yr, PROTEUS would [hold back the pressure stop](../Explanations/coupling_loop.md#set-the-limit-below-the-escape-stop)
and continue while the atmosphere thins further.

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

### Installation record

A start is one run of a case with a given seed. Each job records its
installation in `manifest.json`.

| Field | What the job records | Must agree across starts |
|---|---|---|
| `modules` | Commit of each module under its lower-case name | Yes |
| `python` | Python interpreter version | Yes |
| `packages` | First distribution of each name on the Python package search path | Yes |
| `tables` | Checksums of the interior tables that PROTEUS requires for the case, the spectral files and the stellar tracks | Yes |
| `rad_dir` | Value of `RAD_DIR` | No |

In the same file, `job` holds the commit of the tool as `tool_commit`,
with the ending `-modified` if a tracked file in its checkout differs.
Starts can have different values if the checksum of the tool, `tool`,
agrees. A finished job writes the checksum of the star spectrum that
it read to `result.json` as `spectrum`. This value must agree across
starts.

The tool does not compare individual Julia packages or SOCRATES compiler
settings. It checks the import path of PROTEUS only, so a module imported
from another directory can differ from the checkout in the manifest.

### Submit on Norma or Habrok

Populate the data directory first. Before it submits a job, the tool
checks the data of all requested cases in one call and prints the
missing files. Fetch them and submit again. The check looks for the
interior tables, spectral files, stellar tracks and the star spectrum.
PROTEUS itself selects the interior tables, with the same function that
stops a run without them.
For the stellar tracks and a PHOENIX spectrum it needs at least one file
of the grid, but does not check every file. Each job repeats the check
when it starts.

Each job runs offline on one CPU.
Choose a new ledger directory for each batch. The ledger contains each
input, job ID and command. Keep the same host class and CPU model for
each case. Habrok has no CPU constraint in this submission, so a different
CPU model can give `FAIL`. If a host has no free memory or scratch space,
choose another host for all starts of the case, because CPU times
compare only on the same CPU model.

```bash
sha=$(git rev-parse origin/main)
python tools/regime_set.py submit --ref "$sha" --install main \
    --host norma2 --ledger output_files/week01 --case 17
```

The Norma command needs the site's `norma` client. The data check runs in
the installation on the gateway, over SSH. Set `NORMA_GATEWAY` if the
gateway is not `kapteyngateway`. The gateway must see the data directory. On Habrok, run the command
in the activated installation on a shared filesystem. Use `--host habrok`
and omit `--install`. Slurm must have access to the ledger. Set `PROTEUS_DIR`,
`RAD_DIR` and `FWL_DATA` in the job environment. To select a separate data
directory, pass its absolute path on the compute node with `--data`.

### Retry a job

A duplicate case, incompatible options, missing data or a folder of a
different request stops the entire submission before the first job.

If the scheduler refuses a job, for example because the installation is not
ready, the tool removes the folder of that case, lists the cases without a
job and ends with exit code 1. Repeat the same command with the same ledger
later. It skips each case that already has a job for the same commit, input,
options and tool.

If the CPUs on norma are full, norma accepts the job, holds it in the pool and
starts it by itself. Do not submit it again.

The tool knows the complete text of the usual refusals. After any other
answer, such as a lost connection, the scheduler can hold the job
although the tool has no job number. The tool then prints `unknown answer`,
and the folder stays and stops the next submission. Look for the job name
in the queue. If no such job exists, delete the folder and repeat the
command.

After an eviction, check that the job has stopped. A partial `planet/`
directory can prevent a repeat on the worker. Submit the case again in a
new ledger. Each accepted job name has a unique suffix. The collector matches the
worker's Slurm job ID or HTCondor cluster ID against the number from
submission.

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
control row below 40% melt. An absent event, or an event in the first 5 steps,
fails the check: PROTEUS needs 5 rows to resume, and 3 of them have age 0. Regenerate
these states on the target installation whenever the model or tables change.

For case 20, the tool reads the satellite file from the target checkout.
It uses the first active evection zone in the orbit snapshots. An infinite
time step cap means there is no limit and says nothing about the zone.
For case 21, the tool checks the melt fraction on the impact step immediately
before the impact changes the mantle. The first step after the impact is too
long: PROTEUS holds the flux of the molten surface, 132 kW m⁻², constant for
3,200 yr. In a trial run the melt fraction rose from 0.400 to 0.530 at the
impact and fell to 0.359 in this step, below its value before the impact. Make
the reference of case 21 again when PROTEUS shortens this step.

Cases 10 and 11 start with an old star shortly before the event, because a run
from a young star would need more than 24 h to reach it.

- **Case 10** starts at a stellar age of 9.998 Gyr with a hot mantle, 2 Myr
  before the event. Its control run ends at a model time of 2.1 Myr. It tests
  the planet under an old star with little radiogenic heat, and a restart
  there. It does not test 10 Gyr of escape or of cooling. The hot start
  still acts at the event, but weakly. There, a step of 4,000 yr changes `T_magma`
  by +0.003 K and the melt fraction by −0.00004. The first step of this length, at
  31,000 yr, changes the melt fraction by −0.014.
- **Case 11** starts at a stellar age of 0.998 Gyr, and its control run ends at
  a model time of 0.52 Myr. PROTEUS writes a new spectrum when the last one is
  older than `params.dt.starspec` (0.5 Myr here). In a trial run the first step
  past that age ended at 502,894 yr, with a melt fraction of 0.617. The melt
  fraction must lie between 0.01 and 0.99 at that step, or the case fails. The
  case tests the update itself: PROTEUS writes a new spectrum file, AGNI builds
  its atmosphere again with it, and a run that restarts 4 steps earlier must
  still reach the update. It does not test the effect of an evolving star,
  which hardly changes in this time: the effective temperature rises by
  0.0002 K and the XUV flux falls by 0.012%. It also does not test 1 Gyr of
  melt history.

**Case 15** starts from a young star, and its control run ends at a model time
of 6,000 yr. The oxygen budget is almost constant, so H2 turns into water and
CO into CO2 while the planet cools. The event is the first step at which the
partial pressure of CO2 exceeds that of H2. In a trial run it came at 3,769
yr, with a melt fraction of 0.943, 0.061 bar of CO2 and 0.052 bar of H2, down
from 0.25 bar of H2 at the start. Up to then escape removes only 6 ppm of the
hydrogen and 2 ppm of the oxygen, and 99% of the hydrogen is dissolved in the
melt as water. The case tests this change of the gas and a restart shortly
before it. It does not test a loss of hydrogen to space or a change of the
main gas, which is helium. No case tests steam passing nitrogen: here steam
leads from the first step.

**Case 18** starts from a young star, and its control run ends at a model time
of 4,000 yr. PROTEUS solves the interior structure again when `T_magma`, the
melt fraction or the dissolved water or hydrogen has changed enough, and the
interior radius `R_int` changes only at these updates. The event is the first
update that shrinks the planet. In 3 runs it came at 2,956 yr, with a fully
molten mantle and a decrease of 29.9 km. The case tests strong irradiation, an
escape radius `R_xuv` at the Hill radius, and a restart shortly before the
update. It does not test a partly solid mantle, because the melt fraction
stays above 0.999 in the 12 steps. It also does not test a minimum of the
planet radius, the loss of the atmosphere by escape, or the approach to
radiative balance. The control run ends well before 6,486 yr, because the
atmosphere solve at that age failed in the trial runs.

Check `atm_converged` in the first rows of `control/runtime_helpfile.csv` before you
use a result of case 18; −1 marks a failed solve. The collector does not fetch this
file, so read it in the job folder on the cluster. In 2 trial starts with a time
limit of 900 s for each AGNI attempt, the first 8 and 9 rows of the control failed,
most attempts on that limit. These rows lost 1.6 to 3.5 MW m⁻². A converged solve
at the same initial temperature gives 0.08 MW m⁻². The planet therefore cooled too
fast and shrank at 122 yr, in step 5, which is too early for a restart. PROTEUS
limits an AGNI attempt by its solver iterations, not by its time: 200 in the 3 rows
at age 0, then `atmos_clim.agni.max_steps`, which is 70 in this case. No start of
case 18 has tested whether these solves converge within these limits.

No case reaches model times of 1e10 yr. The unit test
`test_the_time_advance_keeps_short_steps_near_ten_gyr` checks the rounding of
short steps there.

### Test the step size

For step size tests on 1, 4, 9 and 17, use `--method adaptive` or
`--method maximum` and `--hysteresis 0` or `--hysteresis 3`. Run each control
without a restart. Repeat with `--restart N` at 8 advances, at the first
subsequent decrease in the adaptive step and before a late transition.
`N` must be at least 2. Choose the steps at matching ages for the maximum step control. Use the same
options when you collect the results.

## Collect and compare

After the jobs exit, compare the results with the reference and the
previous batch. Prepare a [reference](#measure-the-scatter-for-a-new-reference)
in `output_files/reference` first. For the first comparison, give that
directory to both options. For later weeks, set `--previous` to the last
comparison directory. Repeat the first comparison procedure if the new
reference uses different sample ages. For a case without a trajectory, a
ledger with measurements at other ages gives `FAIL`, so use a new ledger
for that comparison.

Pass the full commit saved at submission as `--sha`. Recover it from
the `sha` field of the case's `job.json` if you start a new shell. A different commit
in any job in the ledger invalidates the batch. The collector marks all
requested cases `REVIEW` before the first fetch. If collection stops,
repeat the same command. The collector publishes the trajectory before
the CSV and accepts a matching trajectory after an interruption.

```bash
python tools/regime_set.py collect --sha "$sha" --ledger output_files/week01 --case 17 \
    --reference output_files/reference --previous output_files/reference
```

Use `--local` to read results already on disk. For an initial measurement
without a pass verdict, use a separate ledger. Its `-plain.csv` files
cannot serve as a reference or a previous batch.

```bash
python tools/regime_set.py collect --sha "$sha" --ledger output_files/trial --case 1 3 6 --measure
```

Read `report.json` and the case CSV files. Times use years, elapsed time
uses seconds, temperature uses K, radius uses m, pressure uses bar and
flux uses W m⁻². The tool interpolates at common ages and at downward
crossings of melt fractions 0.95, 0.40, 0.05 and 0.01. It excludes jumps
from impacts. An excursion between samples can escape detection if it
changes no recorded extremum, crossing or endpoint.
The tool checks the mass reservoirs and reconstructs the heat
ledger. With fixed oxygen fugacity the oxygen inventory can change.
For case 6, the fields with the prefix `restart_` give the maximum
absolute differences from an uninterrupted 20-step run over the 12
resumed advances. A difference above 0.5% of the uninterrupted value
at any resumed step gives `REVIEW`. For melt fraction the limit is 0.005
in absolute units.

### Measure the scatter for a new reference

The scatter of a metric is its largest absolute departure from the plain
run (seed 0). Each positive seed perturbs the initial state of the CVODE
time integrator with Gaussian relative noise of standard deviation 10⁻¹⁴.

Check for [water saturation](#select-the-weekly-reference) before you
choose a reference. Use the same installation for both starts. For
example, to measure case 17 on an installation named `main`, submit both
jobs and wait for them to finish before the last command.

```bash
sha=$(git rev-parse origin/main)
python tools/regime_set.py submit --ref "$sha" --install main \
    --host norma2 --ledger output_files/reference --case 17 --seed 0
python tools/regime_set.py submit --ref "$sha" --install main \
    --host norma2 --ledger output_files/reference --case 17 --seed 1
python tools/regime_set.py collect --sha "$sha" --ledger output_files/reference \
    --case 17 --measure --scatter 2
```

Read `17-pair` in `report.json`. The CSV contains the measurements.
Full cooling cases and 12-step cases also have a compressed trajectory.
The list `above_half_percent` names physical metrics whose scatter exceeds
0.5% of the absolute plain value. The melt fraction limit is 0.005 in
absolute units. Any excess gives `REVIEW`, and the collector refuses
that reference. For a zero plain value outside the melt fraction, the
relative limit permits no scatter. Use only a `MEASURED` set.

To investigate the spread, repeat the submission with `--seed 2` and
`--seed 3` in the same ledger. Collect with `--measure --scatter 4`.
The same limits apply to all 4 starts. The collector checks the first
2 starts against the saved pair, then writes `17.csv` and `17.npz`.
A shorter extra start cannot cancel excess scatter in the pair. The pair stays on disk.

### Request a weekly comparison

Start **Planetary regime report** manually on `main`. It has no schedule.
The `regime-request` artifact records the commit, run ID and proposed
placement. The table covers the numbered cases. The controller assigns
the additional variants separately. The workflow submits no simulations.

| Host | Cases |
|---|---|
| GitHub Linux | 00, 05, 06, 16, 22 (IW-6), 23, 24, 25 |
| Norma | 01, 02, 03, 04, 07, 08, 09, 10, 11, 12, 13, 14, 15, 17, 18, 21, 26 |
| Norma, known failures | 19, 20 |

For case 26, the reference pair measures scatter between two starts on the same day and cannot establish how much results vary between weeks.

The controller is the external service or operator that reads the
request and returns the case results. The repository does not supply
this service. The controller must arrange separate GitHub Linux jobs for
the 8 cases in that group. The submission tool accepts only Norma and
Habrok. Without those separate jobs, report the GitHub cases as `missing`.

The controller must pass the request's `collect_args` to `collect` and
return a `regime-report` event with the
original `run_id` and `sha` strings. Its `cases` object needs a result for
each two-digit case and for `22-plus`, `03-short`, `09-short` and `13-short`.
Each result needs a `verdict` of `pass`, `review`, `fail` or `missing`.
For each pass, copy the case's `sha` from the collector report. The
workflow checks each commit against the request before upload.
Use lower case for `PASS`, `REVIEW` and `FAIL`. Report a `TIMEOUT` as
`fail` and an absent result as `missing`. A measurement alone gives no
verdict. The report does not block a merge.

The report job turns red for every verdict other than `pass`. The known
failures are the exception. Their list is `known_failures` in
`.github/workflows/regime-set.yml`. A `fail` of a case on this list leaves
the job green, and the summary shows it as `fail (known failure)`. If such
a case gives `pass`, the job turns red and the summary says
`remove it from the list of known failures`. The job compares only the
verdicts: read the log of a known failure to see whether its cause is the same.

### Select the weekly reference

Do not store reference values for a case with a saturated atmosphere
until the treatment of condensation heat is settled. Water reaches
saturation in sampled profiles of CHILI Earth and Venus (01 and 02),
the half Earth mass and 3 Earth mass planets (03 and 04), the small core (06), the low-flux
case (12) and both redox cases (13 and 14). This list is incomplete.
For every case, check the water partial pressure against the AGNI
saturation pressure at each level below the critical temperature.
An unsaturated snapshot cannot exclude saturation at another age.

### Select the input directories

After a change of any setting in an input file, `config_version` included,
measure the reference of that case again. The collector refuses the old one.

A reference needs 2 or 4 starts. For the weekly check, use a separate
ledger and only seed 0. The collector rejects either input folder as
the weekly ledger. If the weekly ledger holds a pair CSV for a case,
the collector records `FAIL` for that case and retains the pair entry.
Each case entry gives the latest result.

For case 12, for example, the collector reads `12.csv` in each input
directory if present and otherwise reads `12-pair.csv`. The report gives
`reference_file` and `reference_starts` once the collector reads the
reference. It gives `previous_file` and `previous_starts` after the second
comparison succeeds. Both comparisons use the same reference.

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

| State | Meaning |
|---|---|
| `MEASURED` | Measurement complete without a weekly comparison |
| `PASS` | The current run passes all checks and agrees with both batches |
| `REVIEW` | A difference, a warning or an incomplete check needs inspection |
| `FAIL` | A required check failed or a required input is unusable |
| `TIMEOUT` | The run exhausted its time allowance without an accepted endpoint |

A missing current result, a non-finite value or the wrong end state fails the
check. The external time limit is 24 h. Full cases 3, 4, 12 and 17
allow 25 h for the whole job, including preparation and output.
For a restart in case 4 or 17, the tool subtracts the elapsed run time
before the restart from the 24 h budget. Exhaustion of that budget before
the restart or exit code 124 gives `TIMEOUT`. Exit code 137 gives
`FAIL` because it does not identify the cause of the kill. Neither gives
a measurement.

Read `state` in `report.json`. A successful measurement gives
`MEASURED`. For cooling tracks and 12-step cases, different end
states or melt crossings between starts give `REVIEW`. For the other
cases, different crossings between starts give `FAIL`.

A comparison gives `PASS` when both comparisons agree within the
tolerances and cost limits. For `REVIEW`, read `reason` for a file or
compatibility problem and `changes` for differences in the measurements.

#### Tolerances

Use the larger of the reference scatter and these minimum tolerances.

| Quantity | Minimum tolerance |
|---|---|
| Mantle temperature | 0.1 K |
| Melt fraction | 0.0001 absolute |
| Radius, pressure, flux, mass and age | 0.01% of the comparison value |
| Counts of crossings and remelts | Exact |

For oxygen exchanged with a buffer, both relative limits use the oxygen
inventory. The change itself can be close to zero after subtraction of
two large masses. Pressure and flux use their actual magnitudes, even
near a stop. A small absolute change there can exceed 0.5%.

Mass and energy errors have separate checks below. A smaller residual
within those limits does not require review. The tool flags a step count
or wall time above 1.5 times either comparison value.
It marks shifts above 1% in temperature, melt fraction,
radius and melt crossing times for the owner. Record the commit range,
cause and size of each accepted shift separately. Keep the original
reference so a series of small changes remains visible. Replace it only
in a dedicated pull request. Keep the compact CSV files below 1 MB in total.

### Compare trajectories at common ages

For full cases 3, 4, 12 and 17, a trajectory contains the accepted steps
through the first solid row or the 24 h stop. A later remelt cannot
extend it. Different end states give `REVIEW`.

For 12-step cases, compare the physical state over the same interval
even if the step sizes differ. A comparison at equal step number can
compare different ages. The tool also checks the actual final planet
mass and element totals. It compares elapsed time, steps per simulated
year and seconds per simulated year over all 12 steps. A cost above
1.5 times either comparison gives `REVIEW`. The shape of a trajectory
beyond the common interval remains untested.
An age one floating-point step from a stored row uses that row,
including at an impact.

Each comparison starts at the latest initial age and ends at the
earliest endpoint among the trajectories in its row.

| Operation | Trajectories that set the interval |
|---|---|
| `--measure` | Current batch |
| Compare with the reference | Current batch and reference |
| Compare with the previous batch | Current batch, reference and previous batch |

The tool calculates the reference scatter separately over each interval.
An excess that first appears on the shorter interval gives `REVIEW`
and preserves the current measurement. A 4-start assessment also checks
each perturbed start against the plain run over their own shared interval.

- The tool samples physical fields at 25%, 50% and 75% of the interval.
  Preserve a nominal sample within one floating-point step of either
  endpoint. If a sample falls further inside the gap between the
  earliest pre-impact row and the latest
  impact row, the tool uses the latter age for every start. Coincident
  ages give one sample. The tool interpolates cumulative masses at both
  boundaries to calculate changes.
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
Only case 21 permits an impact.

### Read the intervals in the report

In `report.json`, check the interval of each quantity.

- `comparison_end_yr` and `comparison_wall_s` give the end age and elapsed
  seconds of the plain run over the measurement or reference interval
  for cooling. For 12-step cases, elapsed time covers all 12 advances.
  `previous_end_yr` and `previous_wall_s` give the corresponding values
  for the comparison with the previous batch. This interval can be shorter.
- `endpoints_yr` and `end_states` give each trajectory's endpoint and
  state (`solid`, `24 h` or `12 steps`), plain run first. In cases 3, 4, 12
  and 17 without `--short`, a failure before the collector records the end
  state gives `end_states = ["failure"]`. Other cases then have no `end_states`,
  and no case has them if a job in the ledger names another commit.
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

### Atmosphere convergence

A negative `atm_converged` means that the atmosphere did not converge.
On an advance this adds `atm_unconverged` to
`marks`. Read `unconverged_rows` for the count. Two consecutive negative
advances add `atm_repeated` and give `REVIEW` for any start.
Isolated failures remain visible even when the case passes.

### Aragog version

`aragog_version` gives the version in the run log, or `null` if the
log lacks a version. The case CSV records it with the PROTEUS commit.

### Energy residual

The tool recomputes `E_residual_cons_frac` from `E_residual_cons_J`
and `E_state_heat_cons_J` on each advance. The [output reference](../Reference/output.md#energy-conservation-columns)
gives the formula and its 1 J lower bound on the denominator.
After the rows at age zero, an absolute residual above 0.01 fails the case,
even during measurement. `max_abs_residual` gives the peak magnitude.
`first_excess_yr` gives the first age above the limit or `null` if the
residual stays within it.

The tool also checks the magnitude of `E_core_residual_frac` and the
magnitude of `solver_residual_J` divided by the same heat scale as the
global residual. Either fraction above 0.01 gives `REVIEW`, with the mark
`core_residual` or `solver_residual`. This check can detect a large
component error even when the global residual is small.

### Wall time

`max_row_s` measures elapsed wall time between accepted rows. The first
row after a restart includes the time to initialise the new process.
More than 300 s for one row adds `slow_row` without changing the verdict.

## How the tool checks masses and atmosphere files

### Reservoir masses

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

### Escape

The tool checks the inventory even when escape is off. In that case the
expected escape loss is zero. For escape, the tool multiplies the element rate at the end of each step by its
duration in seconds to obtain the requested mass. The tool estimates the loss of each element from
`esc_step_kg` times its share of the total rate. A separate cap on one
element can change that share. The tool adds this loss
and any mass deleted at the reservoir floor to the final mass. The sum
must agree with the initial inventory to within 1%. For an initially
absent element the tool uses the absolute limit of 10,000 kg. The comparison includes
the initial and final planet mass and the final totals of all 5 elements.
### Dry impact

Case 21 uses one dry impact without atmospheric stripping. The mass
added as rock must agree with the difference between the merged and
target masses in `impact.csv` within a relative tolerance of 10⁻¹².
The check of the planet's net gain allows for mass uncertainty on both
sides of the impact. It uses `interior_struct.zalmoxis.newton_tol` times
the sum of the two planet masses. Each element must retain its inventory across the
impact after escape and deletion at the floor.
If the budget fails, check for a cap on an individual element or mass
removed at desiccation before attributing the difference to escape.

### Atmosphere files

Each AGNI snapshot must record scalar flags. The allowed pairs for
`(flag_continuum, transparent)` are `(y, n)` and `(n, y)`.
