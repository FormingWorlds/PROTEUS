# Troubleshooting

This section includes troubleshooting advice for common errors, organized by
platform. If you encounter errors that you cannot solve via the standard
step-by-step guide or the advice below,
[contact the developers](../Community/contact.md).

`install.sh` prints one line per build step on the terminal. The full output of every step, where the install errors below appear, is in the log file `install_<date>_<time>.log` in the PROTEUS folder; a failed step also prints its last 40 lines, and `bash install.sh --verbose` shows all of it on the terminal.

### Quick error index

| Error / symptom | Section |
|---|---|
| `Aragog retry ladder exhausted` / a rejected T_core jump on coupled runs | [Numerically fragile coupled runs](#numerically-fragile-coupled-runs) |
| `Aragog CMB closure check failed (CMBClosureError)` | [The CMB closure check of Aragog fails](#the-cmb-closure-check-of-aragog-fails) |
| `was written before N column(s) of the current output schema existed` | [Resuming an older run](#resuming-a-run-written-by-an-older-proteus) |
| `Resume: moved the unreadable snapshot ...` | [A resume moves an unreadable snapshot aside](#a-resume-moves-an-unreadable-snapshot-aside) |
| `Resume: kept the unreadable snapshot ... of a dropped row` | [A resume moves an unreadable snapshot aside](#a-resume-moves-an-unreadable-snapshot-aside) |
| `Resume: ... exists again; kept the moved file as ...` or `Resume: could not put back ...` | [A resume moves an unreadable snapshot aside](#a-resume-moves-an-unreadable-snapshot-aside) |
| `Snapshot ... is damaged: ...` | [A resume moves an unreadable snapshot aside](#a-resume-moves-an-unreadable-snapshot-aside) |
| `SnapshotCheckError` for `<time>_orbit.nc` | [The orbit snapshot check stops a restart](#orbit-snapshot-check) |
| `SnapshotCheckError: Checking the snapshot ...` | [A resume moves an unreadable snapshot aside](#a-resume-moves-an-unreadable-snapshot-aside) |
| `ReadError: ... data.tar lost data at byte ...`, `... data.tar is cut inside ...`, or `Kept ... data.tar` | [Resume stops: the archive lost data](#resume-stops-the-archive-lost-data) |
| `Resume: ... which holds the melt-redox state, is damaged` | [The melt redox state is damaged](#resume-stops-the-melt-redox-state-is-damaged) |
| `Resume: no Zalmoxis structure file matches the helpfile row` | [Resume stops on the Zalmoxis structure](#resume-stops-no-zalmoxis-structure-file-matches-the-row) |
| `interior_energetics.aragog.<law>` or `interior_energetics.mixing_length is ... but the run was written with`, or `... is not recorded in`, after `Resume refused:` | [Resume stops on a separation law](#resume-stops-on-a-separation-law) |
| `interior_struct.zalmoxis.gas_pressure is ... but the run was written with`, after `Resume refused:` | [The pressure rule of the mantle](#the-pressure-rule-of-the-mantle) |
| `Resume refused: the interior snapshot ... holds a mesh of` | [Resume stops on a separation law](#resume-stops-on-a-separation-law) |
| `Resume: the interior snapshot at t = ... is on an earlier structure` | [A resumed run and the uninterrupted run](#a-resumed-run-and-the-uninterrupted-run) |
| `Resume: a structure update was pending at the stop` | [A resumed run and the uninterrupted run](#a-resumed-run-and-the-uninterrupted-run) |
| `the sub-grid lid restarts as the phantom lid` / `Resume: the lid of the snapshot at t = ... yr is refused` | [A resumed run with the sub-grid lid](#a-resumed-run-with-the-sub-grid-lid) |
| `melting curves '...' are valid to`, `melting curves '...' start at`, `no pressure limits of the melting curves` or `the resumed run reads the melting curves` | [A run stops on its melting curves](#a-run-stops-on-its-melting-curves) |
| Simulation fails to converge (general) | [Stabilise a simulation](stabilise_run.md) |
| `Aragog needs the SUNDIALS CVODE solver` / `sundials4py==7.9.0` | [Aragog stops at setup](#aragog-stops-at-setup-cvode-cannot-be-imported) |
| `AragogStepBoundError` / `bound solver.max_steps_per_call` | [Aragog reaches the CVODE step bound](#aragog-reaches-the-cvode-step-bound) |
| `Permission denied (publickey)` | [SSH keys](#cannot-clone-module-or-permission-denied-publickey) |
| `Out-of-date modules detected` | [Module updates](#out-of-date-modules-detected) |
| `Refusing to delete it` during an install | [Module checkout kept](#an-install-refuses-to-replace-a-module-checkout) |
| Slow Zenodo downloads | [Data downloads](#data-download-errors-or-slow-zenodo-downloads) |
| `libudev.so.1` not found | [libudev](#libudevso1-not-found) |
| `OpenSSL_jll` / Julia error | [Julia compatibility](#julia-compatibility-error) |
| Exit code 138 (macOS) after a run has finished, or `Julia threads     1` in the log | [Julia threads and signals](#julia-threads-and-signals) |
| A process that does not end after its run, or a log line `Julia exit        juliacall jl_atexit_hook` with more than 1 thread or an unknown thread count | [A process that does not end after its run](#julia-exit) |
| Output of a C or Fortran library missing at the end of a run (Linux) | [Output at the end of a run on Linux](#julia-exit-output) |
| A crash at exit after a Julia task | [A crash at exit after a Julia task](#julia-task-at-exit) |
| A run on SLURM keeps status 1 after `scancel` or the time limit | [Stop a run with scancel or the time limit](habrok_cluster_guide.md#stop-signals) |
| `PythonCall ... is required but does not seem to be installed` / `failed to find source of parent package` | [Julia depot with no packages](#julia-depot-with-no-packages) |
| `could not load library ".../.juliaup/bin/../lib/julia/sys.so"`, or pytest exits with code 1 and prints nothing | [Julia system image not found](#julia-system-image-not-found) |
| PETSc fails on Apple Silicon | [PETSc Apple Silicon](#petsc-compilation-fails-on-apple-silicon) |
| `x86-pad-for-align` / SOCRATES | [SOCRATES compilation](#errors-during-the-socrates-compilation) |
| `libcrypto.3.dylib` not found | [netCDF error](#python-netcdf-library-error) |
| PETSc error moving libraries | [Fedora/RHEL PETSc](#cannot-compile-petsc-error-moving-libraries-fedorarhel) |

---

## General (all platforms)

### Numerically fragile coupled runs {#numerically-fragile-coupled-runs}

A coupled run can stop with `proteus.interior_energetics.aragog.RetryLadderExhaustedError: Aragog retry ladder exhausted`.
PROTEUS checks the core temperature after a successful solve (`status=0`) or an event that advances time (`status=1`).
It rejects the step if the final temperature or the reported maximum change is non-finite.

If the temperature at the core-mantle boundary was positive at the start of the step, PROTEUS also limits the change during that step.
It uses the largest change that Aragog reports during the solve, or the absolute difference between the endpoints if Aragog supplies no maximum.
PROTEUS rejects a change above `max(3000, 1500 * planet.mass_tot)` K, with the planet mass in Earth masses.

Check the last rejected step in the log. Exhaustion of the retries alone does not identify the cause.
If identical launches give different results, try `--deterministic` to reduce sensitivity to the order of floating-point operations.
Replace `input/all_options.toml` with your configuration file.

```bash
mkdir -p output
nohup proteus start -c input/all_options.toml --offline --deterministic \
    > output/launch.log 2>&1 &
```

The flag intercepts itself in `sys.argv` *before* any heavy imports, sets `JAX_ENABLE_X64=1` and `XLA_FLAGS=--xla_cpu_enable_fast_math=false`, and self-re-execs once. PROTEUS already pins BLAS thread counts at import time; `--deterministic` adds the JAX/XLA layer that BLAS pinning alone does not cover.

Do not enable by default; the flag has a small per-step cost. Use only when a config shows noise-floor divergence between launches.

For broader convergence problems, see [stabilising simulations](stabilise_run.md).

### The CMB closure check of Aragog fails {#the-cmb-closure-check-of-aragog-fails}

The setting `interior_energetics.aragog.core_bc` determines which check Aragog makes at the core-mantle boundary (CMB).

- With `"energy_balance"` or `"gradient"`, the change in core heat must match the heat transferred through the CMB.
- With `"core_module"`, the CMB node must follow the temperature change at the top of the core.
- With `"quasi_steady"` or `"bower2018"`, Aragog skips this check.

A residual above the solver bound gives a warning. A residual above 10 times the bound triggers a closure error.
For this error, Aragog can repeat the call once at `rtol = 1e-10` if the original `rtol` was at least `1e-9`.
The repeat must finish and pass the check. Its absolute residual must be at most 10 times the original bound and at most 10 times the new bound.
An invalid CMB node slope (non-positive or non-finite) does not trigger this repeat.

If Aragog passes a `CMBClosureError` to PROTEUS, the driver logs `Aragog CMB closure check failed (CMBClosureError) #n/3` with the message of Aragog. It keeps the interior state of the previous step for this step, sets the energy columns of the call to 0, and goes on with the other modules. Three failed Aragog calls in a row stop the run. The retry ladder does not run for this error.

What to check, by the message of Aragog:

- `node slope (dT/dS)_P = ...`: the CMB node is in a part of the P-S tables where the temperature does not rise with entropy, or the slope there is not a number. Compare the temperature or entropy in the message with the range of the tables at the CMB pressure.
- `ledger miss ... is above 10x the solver bound`: the absolute residual exceeds 10 times its bound.
  Three errors contribute to the bound for the heat balance.

    - the error that the solver tolerance allows at the CMB node,
    - the error of the tabulated slope there,
    - the error of the time integral of the CMB heat.

    The first error is the error that the CVODE local error test allows in each step of the call, summed over the steps. The bound is a worst case for these 3 errors only. It does not include the error that builds up in the solve from one step to the next. With `"energy_balance"` and the bottom of the mantle in the mush (the partly molten layer), that error can take the miss above 10 times the bound: see [A run that stops in the mush with energy_balance](#a-run-that-stops-in-the-mush-with-energy-balance). In other cases, a miss above 10 times the bound points to the closure at the CMB.

#### A run that stops in the mush with energy_balance {#a-run-that-stops-in-the-mush-with-energy-balance}

With `core_bc = "energy_balance"`, the check can stop a run while the bottom of the mantle is in the mush (the partly molten layer). This happens at the Aragog default `interior_energetics.rtol = 1e-8`. `rtol` is the relative tolerance of CVODE, the default Aragog integrator from the SUNDIALS library. In the mush the solve itself then misses the heat balance at the CMB ([aragog issue 138](https://github.com/FormingWorlds/aragog/issues/138)). In the runs of that issue, the 8 starts that stopped at 1e-8 all reached the end at `rtol = 1e-10`.

For a run whose CMB heat history matters, set in the config file:

```toml
[interior_energetics]
    rtol = 1e-10
```

The runs of aragog issue 138 show the effect and the cost:

- At 1e-10, those starts took 2 to 3 times the solver steps of the same starts at 1e-8. In that measurement, the starts at 1e-8 reach the end only because each call that the check refused was solved once more from its start state at 1e-10 ([aragog issue 138](https://github.com/FormingWorlds/aragog/issues/138)).
- At 1e-9, a replayed call (a call that stopped at 1e-8, solved again from its start state) still failed the check in 1 of 4 starts.

A call that takes its maximum number of CVODE steps without reaching its end (`CV_TOO_MUCH_WORK`) is retried by the retry ladder, first with a larger step budget and a looser `rtol`, then with a halved step. The looser `rtol` has an upper limit: at most 2 times the value you set when that value is 1e-10 or below, and at most 10 times above 1e-10. The runs of aragog issue 138 at 1e-10 needed no such retry, so the limit does not change them; it keeps a stiff retry within 2 times the `rtol` you set. The limit applies only at 1e-10 or below: a value above 1e-10, for example 2e-10 or 5e-10, keeps the factors 2, 5 and 10, so its retries can reach 1e-9 or looser. Set exactly `rtol = 1e-10`. The `rtol` row of the [interior configuration reference](../Reference/config/interior.md) states the same limit.

### A run stops on its melting curves {#a-run-stops-on-its-melting-curves}

The mantle leaves the pressure range in which the set of `interior_struct.melting_dir` is valid. The message has one of 2 forms:

```console
melting curves 'my_set' are valid to 10 GPa (the solidus lies above the liquidus); the mantle reaches 20 GPa
melting curves 'my_set' start at 1 GPa, but the mantle starts at 0.0001 GPa, where they give no melting temperature. Add a first row at 0 GPa
```

1. Use a set that covers the mantle. [Valid pressure range of a melting-curve set](../Reference/melting_curves.md#valid-pressure-range-of-a-melting-curve-set) lists the range of each served set.
2. If the reason is the last row of a file and the range ends at 10<sup>-6</sup> GPa or less, the file holds pressure in GPa. Write the first column in Pa.
3. If the set starts too deep, use a set that covers the top of the mantle. If you know the temperatures at 0 GPa, you can add that row to both files; the solidus must not lie above the liquidus there.

PROTEUS also stops with a `ValueError` that names the file when a P-T file does not have 2 columns and at least 2 rows, holds text or a value that is not finite, holds a pressure below 0 Pa or a temperature that is not above 0 K, or has 2 rows at 1 pressure.

A resumed run that warns `no pressure limits of the melting curves` holds entropy curves without a stored range, so PROTEUS cannot check them. Compare the mantle pressure with the range of the set, or start a new run. The warning `the resumed run reads the melting curves` means that `melting_dir` names another set than the one in the run folder; the run goes on with the curves and the limits in its folder.

### Aragog stops at setup: CVODE cannot be imported {#aragog-stops-at-setup-cvode-cannot-be-imported}

Aragog needs `sundials4py==7.9.0` for the default `solver_method = "cvode"`.
A missing or incompatible binding stops a fresh run before PROTEUS clears the output directory.
An installation with only `scikits.odes` also fails this check.
On resume, the same error changes status 0 (started) or 1 (running) to 20 (error).
The saved history stays intact.

Activate the Python environment that runs PROTEUS. From the PROTEUS root, run

```bash
bash tools/get_cvode.sh
```

Check the `cvode` line in `proteus doctor`. If the binding fails to load,
`install.sh`, `proteus install-all` and `proteus update-all` warn and continue because other interior solvers can still run.
To select a different
integrator, set `solver_method = "radau"` or `"bdf"` in `[interior_energetics.aragog]`.
Both use SciPy and can give different results.

### Aragog reaches the CVODE step bound {#aragog-reaches-the-cvode-step-bound}

If the status file starts with code 21 and the second line includes
`CVODE steps (bound solver.max_steps_per_call =`, Aragog reached its limit on the
total number of internal steps in one call. This limit belongs to Aragog.
It is not a PROTEUS config option. PROTEUS stops without a retry.

Read the second line for the time interval, stop time in years and step count.
The failed step contributes no row to `runtime_helpfile.csv`.
If the first interior step on resume fails, PROTEUS leaves the file unchanged.
Its last row can be later than the last complete snapshot.
If the run accepts a new step before the failure, PROTEUS writes the history
through the last accepted step.
Keep the status file, the run log and the configuration with the last snapshots.
Report the failed interval and step count with these files so the solver call can be reproduced.

### Resuming a run written by an older PROTEUS {#resuming-a-run-written-by-an-older-proteus}

`proteus start --resume` stops with a message naming columns the run's `runtime_helpfile.csv` does not carry:

```text
Helpfile 'output/<run>/runtime_helpfile.csv' was written before 1 column(s)
of the current output schema existed that carry physical state and cannot
be reconstructed: R_xuv.
Run this configuration again from t=0, or read this run with the PROTEUS
version that wrote it.
```

A missing required column stops the restart unless the reader defines a default.
The reader fills missing diagnostic columns, selected restart fields and columns for solid trapping, the lid seal and condensates with zero.
For a cumulative field, such as `esc_kg_cumulative` or the total mass trapped in solids, a zero discards the history before the restart.
Some missing escape diagnostics, such as `esc_efficiency` and `esc_kn_sonic`, take the value `-1` to indicate that the model did not evaluate them.
Once it can read the table, PROTEUS searches backwards for the latest eligible row with readable snapshots for the active modules.

Either run the configuration again from `t = 0`, or check out the PROTEUS version the run was launched with and read it under that version. Do not invent values for the missing required columns, because several modules decide what to do by testing whether a quantity is present at all: CALLIOPE refuses a run whose oxygen budget is missing, the dummy interior falls back to a configured core size where the boundary interior requires the core radius from the structure, and the atmosphere lower boundary moves to the solvus only when a solvus radius exists. Supplying a placeholder satisfies each of those tests and passes the placeholder to the solver behind it, which produces a result that looks ordinary and is wrong.

`proteus observe` and `proteus offchem` are held to a smaller set of columns, because reading a stored run to synthesise an observation or run offline chemistry touches only a small part of the schema. An archived run stays postprocessable after a schema addition it never used, and stops only when a column those commands actually read is absent. When that happens, the practical remedy for a run that is expensive or no longer possible to reproduce is the second one: check out the PROTEUS version the run was launched with and postprocess it under that version. Re-running from `t = 0` under current code does not reproduce the archived run, it produces a different one.

To keep a long run resumable across an upgrade, note the PROTEUS version it was launched with and stay on it until the run finishes.

### The orbit snapshot check stops a restart {#orbit-snapshot-check}

For a `SnapshotCheckError` that names `data/<time>_orbit.nc`, keep the file in place.
PROTEUS selects the restart row before it checks the orbit snapshot.
Moving that file cannot select an earlier row.

- If the check times out, retry when the machine and file system are less busy.
- If the file opens in the check but fails to open in the run, check whether another process has it open for writing.
  Wait for the writer to finish before you resume.
- For an import or permission error, check the Python environment or read access to the file.

If the error persists, copy the run folder before you change any files.
Restore the orbit snapshot for the selected row from a backup of the same run.
The initial search in `data/data.tar` extracts snapshots for the latest 10 times and leaves existing files in place.

To recover an older snapshot or replace a damaged file, work in the copy of the run folder.
For example, for a restart at 21 yr, check that the archive lists `21p000_orbit.nc`.
Use the exact name for the selected time in both commands.

```bash
tar -tf data/data.tar 21p000_orbit.nc
```

If the name appears, move any existing `data/21p000_orbit.nc` to a safe place outside `data/`.
Then extract the snapshot and resume the copy of the run.

```bash
tar -xf data/data.tar -C data 21p000_orbit.nc
```

If the [orbit snapshot](../Reference/output.md#orbit-snapshots) check remains inconclusive, PROTEUS stops before the first step, even without a backup.
If the snapshot is missing, damaged or inconsistent, the first step depends on the orbit model.

- For [star-planet tides](usage_running.md#resuming-a-run-with-star-planet-tides) with `sp1d`, PROTEUS takes an approximate first step.
- For [satellite tides](usage_running.md#resuming-a-run-with-a-satellite), PROTEUS takes an approximate first step unless `ps1d_evec` needs the missing history near evection resonance.
  In that case, PROTEUS stops.

### A resume moves an unreadable snapshot aside {#a-resume-moves-an-unreadable-snapshot-aside}

A snapshot is a file in the `data/` folder of the run, such as `<time>_atm.nc` or `<time>_int.nc`, from which the run can continue at that time. The time in the name is in years, with `p` for the decimal point: `32257599p418` is t = 32257599.418 yr. A resume prints a warning when it moves a snapshot aside, that is, renames it to a name ending in `.incomplete`:

```console
Resume: moved the unreadable snapshot 32257599p418_atm.nc, written after the kept row at t = 3.225360e+07 yr, to 32257599p418_atm.nc.incomplete
```

A run that stops while it writes a snapshot, for example on a fault of the file system, can leave a file that does not open. A fault of the file system can also replace a part of a complete file by zeros. The resume opens each snapshot and reads all its values; below, a file "opens" when this check finds no error. For a file that does not pass, the log gives the reason in a warning of the form `Snapshot <file> is damaged: <reason>`.

A resume starts from the last row of the helpfile (`runtime_helpfile.csv` in the run folder) whose interior and atmosphere snapshots both open. This row is the kept row. A helpfile row after the kept row is dropped: its snapshot files that open and belong to that row are deleted (a file that records the time of another row stays where it is), and each file that does not open is renamed to `<name>.incomplete` with the warning `Resume: kept the unreadable snapshot ... of a dropped row`. A snapshot written after the kept row that has no helpfile row belongs to no row, and the resumed run repeats that step and would read it. The resume therefore:

- renames each such file that does not open to `<name>.incomplete`, with one warning per file (`written after the kept row`);
- renames an unreadable file under a name of the kept row in the same way (`written under a name of the kept row`);
- leaves a readable file where it is;
- uses the next free name (`.incomplete.1`, `.incomplete.2`, ...) when a file with the `.incomplete` name exists from an earlier resume.

The renamed file keeps its bytes. Delete it when you no longer need it. When `params.out.archive_mod` is set, the run packs the files of `data/` into `data/data.tar` at its end, the `.incomplete` files too, and each resume unpacks them from the archive again: delete such a file from the archive as well.

The resume deletes files only after every move has succeeded. When it stops before that, for example on a failed rename or an interrupt, every file it moved is back under its name and no file is deleted. A moved file keeps its `.incomplete` name when a new file took its name meanwhile (warning `Resume: ... exists again`) or when the rename back fails (warning `Resume: could not put back`). When a delete fails, the resume stops with that error after the moves; fix the cause the error names and resume again: the next resume drops the same rows and deletes the rest of their files.

The table below applies to interior and atmosphere snapshots. For `<time>_orbit.nc`, follow the [orbit snapshot instructions](#orbit-snapshot-check).

The resume stops with a `SnapshotCheckError` when it cannot find out whether a file opens. The error names the file and the cause, the status file reads 20 (`Error (generic case, or configuration issue)`) and `proteus start` exits with code 1. What to do depends on the cause the error names:

| Cause in the error | What to do |
|---|---|
| `crashed ... before netCDF4 was imported`, or `exited with` and an import error | The Python environment of the run is at fault, not the file. Check that `python -P -c "from netCDF4 import Dataset"` works with the Python and the environment variables of the run, fix it, and resume again. Do not move the file: the next file fails in the same way. |
| `Permission denied` | The file system refused the read (a permission error), for example after a change of owner or mode. Fix the access to the file and resume again. Do not move the file. |
| `did not finish in 120 s`, `could not start`, `stopped by signal`, or `exited with` and `MemoryError` (for example when the machine runs out of memory) | A slow or loaded machine or file system can cause this. Resume again unchanged. When it returns for the same file at every resume, see the last row. |
| `exited with` and `OSError: [Errno 22] Invalid argument` or `OSError: [Errno 7] Argument list too long` | A netCDF3 file with a damaged header can give these errors. The PROTEUS writers write netCDF4 files, so the current PROTEUS did not write such a file. Follow the last row. |
| `opens in the check but not in the run` | Another process holds the file open for writing (an HDF5 file lock), for example a second run or a program that edits files in the same folder. Stop that process and resume again. Do not move the file. |
| `exited with` or `failed:` and another error | No cause is known for these errors. Resume again unchanged, and do not move the file. When the error returns for the same file at every resume, see the last row. |
| A damaged netCDF3 header, or a time-out, a signal or another `exited with` or `failed:` error that returns for the same file at every resume | Copy the run folder first. Then move that file out of the `data/` folder and resume again. When the file is a snapshot of a helpfile row, the resume continues from an earlier row: it deletes the readable other half of that row and its `<time>_zalmoxis.dat`, and the next write to the helpfile omits that row. If a different file then fails with the same cause, the fault is not in the files: put the moved file back and resume on a less loaded machine. A file that is also in the archive of the run (`data/data.tar`) can come back from it at the next resume. |

The interior snapshots of Aragog (`<time>_int.nc`), the orbit snapshots, and the `<time>_redox.nc` file of a SPIDER run with the melt redox state store a SHA-256 digest of their variables in the attribute `content_sha256`. The resume calculates the digest again and refuses a file whose variables changed. A program that changes a value in one of these files, or adds, removes, renames or reshapes a variable, must also store the new digest (`netcdf_digest` in `proteus.utils.helper`), or the resume refuses the file.

Two kinds of file have no digest:

- The JSON snapshot of SPIDER. The resume refuses it when it is not complete JSON, but it cannot detect a changed number.
- The atmosphere file `<time>_atm.nc`. AGNI compresses its arrays, and netCDF4 raises an error when a part of a compressed array was lost. The single numbers in this file, such as the surface temperature, are not compressed: the resume accepts them when they became zeros. JANUS compresses nothing, so the resume accepts zeros in its arrays too.

An `_int.nc` file that an earlier version of PROTEUS wrote has no digest either. When some of its values became zeros after it was written, for example in a zeroed tail, it can still open, and the resume cannot detect this. When the zeroed part holds the time that an interior snapshot records, the resume reads that time as 0. For a row after t = 0 and below about 2.5 Gyr, it then drops the row, deletes the readable other half and leaves the damaged file under its name. Above about 2.5 Gyr, where every snapshot is matched to its row by name alone, it keeps the row and the run continues from the damaged file. After a known loss of data, for example a disk fault, copy the run folder first, then move the damaged file out of the `data/` folder and resume again.

The AGNI and JANUS atmosphere writers and the Aragog interior writers write each snapshot under the temporary name `<name>.partial`, flush it to the storage (`fsync`) and rename it when it is complete. A write that fails or is stopped in the run process therefore leaves no partly written file under a snapshot name, and after a crash of the machine (a power loss) the name holds the earlier or the complete new file, as far as the file system honours `fsync`. A `.partial` file left by a run that was killed during a write can be deleted, from `data/data.tar` as well. The SPIDER interior writes its JSON snapshot itself, without the temporary name, so a truncated SPIDER file is covered by the move aside above.

### Resume stops: the archive lost data {#resume-stops-the-archive-lost-data}

A run with `params.out.archive_mod` set that is stopped while it adds files to `data/data.tar` leaves an archive that is cut inside its last file. The files it was adding are still in the `data/` folder, because the run deletes them only after the archive is on disk. The next resume removes the cut end with the warning `Removed the incomplete end of ...`, and no file is lost.

Only a run that adds files, or resumes, changes the archive, and it removes a cut end only when `data/` still holds the cut file, with a time that is not earlier than in the archive. `proteus extract-archives` unpacks the complete files and leaves a cut archive as it is. It deletes the archive after the unpack, except when `data/` does not hold the cut file or when the archive changed during the unpack. It then gives the warning `Kept ... data.tar`.

The resume stops with a `tarfile.ReadError` in two cases. The archive can then hold the only copy of a file, so PROTEUS does not change it. Copy the run folder before you do anything else, and keep the damaged archive.

- `... is cut inside <file>, and the folder holds no copy of this file that is as new`: the end of the archive is missing, for example because a copy of the run folder was stopped. The best repair is a complete copy of the archive. Without one, this version of `<file>` and all files after it are lost. Run `proteus extract-archives -c [cfgfile]` to unpack the complete files (it can unpack an older version of `<file>`), move the archive out of `data/`, and resume again.
- `... lost data at byte N, before its end`: a complete file or other data follow the damaged place. In an empty folder, run `tar --ignore-zeros -xf <run folder>/data/data.tar`. This unpacks what `tar` can still read. When `tar` prints an error or a warning, files are missing or cut: the `tar` of macOS can stop at the damaged place, before files that are whole, and it can write a cut file with its full size. GNU `tar`, the usual one on Linux, continues after the damaged place in more cases. Compare the unpacked files with the times in the helpfile. Move them to `data/`, but keep each file that is already there. Then move the damaged archive out of `data/`, and resume again.

### Resume stops: the melt redox state is damaged {#resume-stops-the-melt-redox-state-is-damaged}

A SPIDER run with `planet.fO2_source = 'from_mantle_redox'` stores the iron and metal of the mantle at each step in `data/<time>_redox.nc`. When the file of the resume row is damaged, the resume stops with `Resume: ... which holds the melt-redox state, is damaged`. The warning before it gives the reason.

1. Copy the run folder.
2. When you have a good copy of the file, put it back and resume again.
3. Without a good copy, resume from an earlier row. If `data/data.tar` exists, run `proteus extract-archives -c [cfgfile]` first, or the resume unpacks the same files again. Then move the damaged file and the SPIDER snapshot of the same time (`<time>.json`, with the time rounded to the year) out of `data/`, and resume again. The resume drops this row and starts from an earlier one, with the redox file of that row.

Do not move only the `_redox.nc` file: the run then continues from the interior of that row, but with the initial iron ratio `planet.interior_chem.ferric_fraction_initial` and without the metal that formed before.

### Resume stops: no Zalmoxis structure file matches the row {#resume-stops-no-zalmoxis-structure-file-matches-the-row}

`proteus start --resume` on a Zalmoxis + Aragog run stops with status 20 and a message such as:

```text
Resume: no Zalmoxis structure file matches the helpfile row at t = 6.020140e+02 yr
within max(1 m, 1e-9 of the mantle thickness); zalmoxis_output.dat: R_core +8.513e+03 m,
R_int -5.486e+04 m; ...
```

A structure solve rewrites `data/zalmoxis_output.dat` at once, while the helpfile and the snapshots are written only on snapshot iterations, so a stopped run can hold a structure newer than the row it resumes from. PROTEUS tries three files in this order: the copy saved with that row (`data/<time>_zalmoxis.dat`), `data/zalmoxis_output.dat`, and its backup `data/zalmoxis_output.dat.prev`. The run resumes on the first one whose inner and outer radii match the row within the tolerance in the message. When none of them matches, or none of them exists, run the configuration again from `t = 0`.

### Resume stops on a separation law {#resume-stops-on-a-separation-law}

`proteus start --resume` stops with status 20 when a recorded law of the run changes. For an Aragog run the message is, for example:

```console
Resume refused:
  interior_energetics.aragog.separation_buoyancy is 'mixture' in run.toml, but the run was written with 'solid' (output/run/init_coupler.toml); set it to 'solid' to keep the law, or set interior_energetics.aragog.allow_resume_law_change = true to switch it at the resume
```

The run's `init_coupler.toml` records the config of its last start; a resume writes it again only after its first interior step, once every resume check and the mesh check of the interior snapshot have passed. A resume under another `separation_viscosity`, `separation_buoyancy` or `separation_heat` would change the drainage of melt, or the heat that this melt carries, from the resume row on, so the resume stops; the refused attempt writes only its own `proteus_NN.log` and status 20. Set the field to the recorded value to continue under the same law, or set `interior_energetics.aragog.allow_resume_law_change = true` to switch the law at the resume: the log records one warning per switched law, and `init_coupler.toml` then records the new law with the switch off, so a run that stops before its first new row needs the switch again to go back to the old law. A resume with `-c` pointing at the run's own `init_coupler.toml` compares that file with itself, so an edit of a law in that file is not detected. The heat acts only in the gravitational separation, so the resume does not compare it when `interior_energetics.trans_grav_sep` is off in the run and in the resume.

A record that names the Aragog module and lacks `separation_viscosity` counts as `'melt'`, and one that lacks `separation_heat` as `'interval'`. To continue a run whose record lacks both under its own drag and its own [heat of the moving melt](../Explanations/model.md#how-much-heat-does-moving-melt-carry), set this in the config file:

```toml
[interior_energetics.aragog]
    separation_viscosity = "melt"
    separation_heat = "interval"
```

Any other law the record does not hold must be set in the config file: a `separation_buoyancy` it lacks, a `separation_viscosity` or a `separation_heat` it lacks when it names no interior module, and the 3 laws when `init_coupler.toml` is missing or unreadable or names another interior module (as after a resume with `interior_energetics.module = 'dummy'`). The allow switch does not cover them. A run without a recorded `separation_buoyancy` ran under `'solid'` with an aragog below 26.10.22 and under `'mixture'` from 26.10.22; each start writes the aragog version to its `proteus_NN.log`.

The same check keeps the solid rheology (`interior_energetics.aragog.rheology.enabled`), the sub-grid lid (`interior_energetics.aragog.lid_mush_base`) and the melt fractions of the separation flux (`interior_energetics.aragog.separation_subcell`) of the run, with the same allow switch. A record that names the Aragog module and lacks one of them counts as off. A missing record, or one that names no module and holds no Aragog table, leaves all 3 unchecked, with a note in the log.

If `rheology.enabled` differs, replace all rheology settings in your file, including dotted keys, with the `[interior_energetics.aragog.rheology]` table from `init_coupler.toml`, or remove them all if the record has no such table.

If solid rheology is on in both runs, check all the [solid rheology settings](../Reference/config/interior.md#solid-rheology-interior_energeticsaragogrheology) against `init_coupler.toml`. A record without `activation_energy` uses `"none"`. To keep that law, omit the energy or set it to `"none"`, leave `activation_volume` at zero and leave `activation_volume_decay_pressure` at `inf`.

The same check, with the same allow switch, keeps the core temperature law of every run with the Zalmoxis structure: `adiabat_mode` in `[interior_energetics.aragog.core_module]`, and with `'power_law'` its exponent and pressure shift. A record that names its interior module or holds an Aragog table, and lacks `adiabat_mode`, counts as `'exact'`. A missing record, or one with neither, leaves the law unchecked, with a note in the log.

The same check keeps the mixing length (`interior_energetics.mixing_length`) of an Aragog run and of a SPIDER run. The default is `'constant'`, so a run that was written with `'nearest'` and is resumed with a config file that does not set the field stops with status 20:

```console
Resume refused:
  interior_energetics.mixing_length is 'constant' (the default; run.toml does not set it), but the run was written with 'nearest' (output/run/init_coupler.toml); set it to 'nearest' to keep the law, or set interior_energetics.aragog.allow_resume_law_change = true to switch it at the resume
```

To keep the same law, set `mixing_length = 'nearest'` in `[interior_energetics]`.
Aragog rejects this value when `core_bc` is `'energy_balance'` or `'gradient'`.
For either condition, start a new run with `mixing_length = 'constant'` or explicitly change the law at the resume row.
To change the law at that row, set `mixing_length = 'constant'` and `interior_energetics.aragog.allow_resume_law_change = true`.
This permission also applies to SPIDER.

A resumed Aragog run must also build the mesh of the run, because the snapshot entropy is put back node by node. In its first interior step the resume compares the node radii it builds with the `radius_b` of the interior snapshot, and stops with status 20 and a message such as:

```console
Resume refused: the interior snapshot output/run/data/5000p000_int.nc holds a mesh of 80 nodes, bottom cell 3000.0 m, top cell 65798.8 m, but the config of the resume builds 80 nodes, bottom cell 35561.0 m, top cell 65798.8 m (num_levels = 80, cmb_cell_thickness = 0.0, surface_cell_thickness = 'uniform'); the snapshot entropy is put back node by node, so the resume must build the mesh of the run: set these fields to the values the run used
```

Set `num_levels`, `cmb_cell_thickness` and `surface_cell_thickness` to the values the run used; `allow_resume_law_change` does not cover the mesh. When the resume builds the solver on a structure that moved since the snapshot (see the structure update below), the check compares the node count and the 2 end cells: a set cell must keep its length to 1 m, and a uniform cell, scaled with the mantle thickness, must agree to 10 %. It does not compare `mass_coordinates`. An older snapshot without `radius_b` is not checked.

With the dummy structure and Aragog, before this step the resume compares `num_levels` with the level count of the run, and `M_int` with `M_int_struct` to a relative tolerance of 1e-9. It stops when they differ. The level count comes from the interior snapshot: its node radii `radius_b`, or in an older snapshot its cell entropies `entropy_s`. Only a run whose snapshot holds neither is checked against the stored profile `zalmoxis_output.dat`. If the message says that this file cannot be read, no snapshot of that row holds the entropy to resume from, and the run must start again from t = 0. The [limits of the dummy structure](../Validation/interior_struct/dummy_mass.md#limits-of-the-solve) list these cases.

A run on the uniform mesh whose config file sets no cell field builds the default 3000 m cell at the CMB when it is resumed with the same file, and stops with status 20 on the mesh check: the snapshot holds a bottom cell of 35561.0 m on 80 nodes for an Earth-mass planet, the resume builds 3000.0 m. Set `cmb_cell_thickness = 0` in the `[interior_energetics.aragog]` table to resume it. The default `surface_cell_thickness = 'uniform'` builds the top cell of the uniform mesh, so set `surface_cell_thickness` only when the run used another value. If the record of such a run holds `mixing_length = 'nearest'` and the config file does not set the field, the resume stops on the mixing length first, before its first interior step and so before the mesh check.
Keep `nearest` only if the core boundary condition permits it.
For `energy_balance` or `gradient`, use the instructions above to change the law or start a new run.

#### The pressure rule of the mantle {#the-pressure-rule-of-the-mantle}

The same check keeps the [pressure rule of the mantle](../Explanations/model.md#the-gas-between-2-structure-solves) (`interior_struct.zalmoxis.gas_pressure`) of every run, because after a switch the mantle would gain or lose all the gas since the last solve in 1 step. A record with a table of the structure or of the interior, but without the rule, counts as `'last_solve'`. A missing record, or one with neither table, leaves the rule unchecked, with a note in the log.

With `interior_energetics.aragog.allow_resume_law_change = true` you can switch the pressure rule at the resume. The first step then has the pressures and the temperatures of the new rule, but its heat columns do not hold the pressure change of the switch itself:

- After a switch to `'follow'`, `step_dE_compression_J` holds the change of the gas in the last row before the stop, and the structure solve that waits for this step, if there is one.
- After a switch to `'last_solve'`, it holds only the structure solve that waits, if there is one.
- The 2 points above need `core_bc = 'energy_balance'` or `'core_module'`. With another `core_bc` the first step after a resume holds neither of the 2 changes, also without a switch.
- With `core_bc = 'energy_balance'`, `step_dE_struct_core_J` holds the heat of the core for the same changes only. `step_dE_core_J` holds this heat and that of the step itself, but not the heat of the switch.

A run that started with an earlier PROTEUS has no surface pressure in the last line of `data/zalmoxis_output.dat`. Its record counts as `'last_solve'`, so a switch to `'follow'` needs the allow switch. Its mantle then keeps the pressures of the last solve until the next one, also in the first step, and the log warns once.

### A resumed run and the uninterrupted run {#a-resumed-run-and-the-uninterrupted-run}

A Zalmoxis + Aragog run solves the structure after the interior step of an iteration, and Aragog takes the new mesh at the start of the next iteration. A run that stops between the two leaves an interior snapshot on the earlier structure and a helpfile row on the new one. On resume, PROTEUS builds Aragog on the earlier structure, restores the snapshot, and then makes the same structure update as a running loop. The first resumed step then records the compression work of that update (`step_dE_compression_J`) and carries the entropy to the new mesh by mass parcel, as the uninterrupted run does.

This needs a mesh file of the earlier structure: the copy saved with its row (`data/<time>_zalmoxis.dat`), `data/zalmoxis_output.dat.prev`, or the copy saved with an older row on the same structure. With a snapshot on every iteration (`params.out.write_mod = 1`), one of them is present after a normal stop. With sparser snapshots, it is present only when the run stopped before the next structure solve, and the landing row of a giant impact keeps no copy. A resume that continues without the update gives one of two warnings:

```text
Resume: the interior snapshot at t = 3.220037e+02 yr is on an earlier structure (...) and no row with a mesh file of that structure is left.
Resume: a structure update was pending at the stop. With core_bc = 'gradient' the solver is built on the structure of the row and the update is not replayed from the earlier mesh
```

The first appears when no mesh file of the earlier structure is left. The second appears when `core_bc` is neither `energy_balance` nor `core_module`, or when a giant impact landed between the snapshot and the row. In both cases, the run continues on the structure of its row: the first resumed step records no compression work, and the entropy is handed over by node. The resumed run then differs from the uninterrupted one from that step on. A structure update that moves both radii by less than 1 m is not detected and is handled in the same way, without a warning. A snapshot that holds its node radii and another node count stops the resume (see the mesh check above); only an older snapshot without node radii and with another node count starts from a fresh initial condition on its row. If the solver is built on the earlier structure and the snapshot entropy does not fit its cells, the resume stops with an error, and the run must start again from t = 0.

### A resumed run with the sub-grid lid {#a-resumed-run-with-the-sub-grid-lid}

With the Aragog sub-grid lid on (`interior_energetics.aragog.lid_mush_base = true`), each interior snapshot `data/<time>_int.nc` holds the lid thickness `lid_delta_state` \[m\] and the lid energy `lid_E_state` \[J m-2\], and for a lid handed over to the mesh its hand-over time `lid_handover_time_state` \[yr\]. A resume starts the lid from these values. A snapshot without them, or with a value that is not finite, gives the warning

```text
Snapshot lid thickness is absent and lid energy is absent; the sub-grid lid restarts as the phantom lid at lid_delta_lo.
```

The lid then starts at `lid_delta_lo` with a linear temperature profile, and the resumed run differs from the uninterrupted one. A run written without the lid and resumed with it stops before this at the check of [Resume stops on a separation law](#resume-stops-on-a-separation-law), unless `allow_resume_law_change` is true. A stored lid that Aragog refuses stops the resume with `Resume: the lid of the snapshot at t = ... yr is refused`: a thickness at or below 0 other than the handed-over lid (thickness and energy both 0), a negative hand-over time, or a hand-over time with a live lid. A stored live lid over a top cell that Aragog does not accept at a start stops the run with `lid_mush_base: the top cell starts at ...`: below the floor of the step check ($S_\mathrm{sol}$ + 0.5 J/kg/K), or where the heat jump of the lid base is below 1000 J/kg (up to about $S_\mathrm{sol} + 1000/T_\mathrm{sol}$ J/kg/K). For a solidus below 2000 K that band reaches above the floor of the step check, so a top cell the step check accepted at the end of a step can still be refused at the next start. The check runs at every live start of the solver, and PROTEUS starts the solver at every coupling step, not only on a resume. The phantom lid of a snapshot without a lid needs the top cell 1 J/kg/K above $S_\mathrm{sol}$ and stops the run with the same message below it. Run the configuration again from t = 0.

### Cannot clone module, or Permission denied (publickey) {#cannot-clone-module-or-permission-denied-publickey}

Have you added your SSH key to GitHub? See these pages for guidance:

* [Checking for existing SSH keys](https://docs.github.com/en/authentication/connecting-to-github-with-ssh/checking-for-existing-ssh-keys)
* [Generating a new SSH key](https://docs.github.com/en/authentication/connecting-to-github-with-ssh/generating-a-new-ssh-key-and-adding-it-to-the-ssh-agent)
* [Adding a new SSH key to your Github account](https://docs.github.com/en/authentication/connecting-to-github-with-ssh/adding-a-new-ssh-key-to-your-github-account)
* [Testing your SSH connection](https://docs.github.com/en/authentication/connecting-to-github-with-ssh/testing-your-ssh-connection)

### Out-of-date modules detected {#out-of-date-modules-detected}

You will see an error that looks like this:

```console
[ INFO  ] Validating module versions
[ ERROR ] (MODULENAME) module is out of date: (INSTALLED VER) < (REQUIRED VER)
Uncaught exception
    ...
OSError: Out-of-date modules detected. Refer to the Troubleshooting guide on the wiki
```

This means one of the required PROTEUS modules is outdated on your machine. You need to update the named module before running PROTEUS again. For fwl-io, which downloads the reference data, the error line reads `fwl-io <installed> is below the version PROTEUS needs (<required>). Fix: <command>`, where the command is the one `proteus doctor` gives for your installation (a pip upgrade, or for an editable checkout the update of that checkout), or `fwl-io is not installed. Fix: pip install "fwl-io>=<required>"`. An fwl-io version that cannot be read only gives a warning, and the run goes on. For VULCAN, a version that cannot be read stops the run with the same error and the upgrade command. `proteus doctor` lists a package whose version cannot be read as a warning with the upgrade command.

You can check which modules are out of date by running:

```console
proteus doctor
```

If you have **not** manually installed this module, go to the **PROTEUS** folder and run:

```console
python -m pip install -e .
```

If you have a **developer installation** of the module, go to the **module's own folder** and run:

```console
git checkout main
git pull
python -m pip install -U -e .
```

### An install refuses to replace a module checkout {#an-install-refuses-to-replace-a-module-checkout}

The install scripts for SOCRATES, SPIDER, LavAtmos, ThermoEngineLite and petitRADTRANS
delete an existing clone of the expected repository only if it has its own `.git` directory
and no linked worktrees. For SPIDER, a non-empty `SPIDER_GIT_URL` replaces the pinned
URL as the expected repository.

Save untracked files before you reinstall. Git can also miss changes to files marked
`assume-unchanged` or `skip-worktree`. The scripts delete these files with the clone,
along with stashed changes and commits that only a tag holds. SOCRATES ignores changes
to `make/Mk_cmd`, which its build writes again.

If Git reports changes to tracked files or commits on no remote, even on a detached
HEAD, the scripts move the clone aside. They do the same for other folders, including
clones of another repository. The module goes into the original path.
One line names the new location.

```console
/path/to/socrates is not a clean clone of the pinned repository; moved it to /path/to/socrates.kept-20261218-230500-4242; delete it when you no longer need it
```

Your files are in the `.kept-` folder. If the installer moved a linked worktree or its
main checkout, run `git worktree repair` from the saved folder to restore the links.
Keep the main checkout while any worktree depends on it.

PETSc comes from an archive, so its script moves every earlier install aside.
The petitRADTRANS script does the same for an install whose source it patched.
A symbolic link at the install path stops these scripts, as does a folder that cannot
be moved or a path with a `..` component. Give the path without `..`.

For SOCRATES, SPIDER, LavAtmos and ThermoEngineLite, `--force` discards local changes
and unpushed commits in a clone of the expected repository. Even with `--force`, the
scripts move aside a clone with linked worktrees or a symbolic link at `.git`.

The BOREAS install script (`get_boreas.sh`, which `install.sh` does not run) deletes its
checkout on every run. It stops when the checkout has changes to tracked files or commits
that are not on a remote:

```console
ERROR: /path/to/BOREAS has uncommitted changes or commits not on a remote.
       Refusing to delete it. Commit and push your work, or run
       bash tools/get_boreas.sh --force  to discard the checkout.
```

Commit and push the work, and the next run replaces the checkout normally. A folder that is
not a git clone, a linked worktree, and files that git does not track are deleted without
this message. To
discard the checkout deliberately, run from the PROTEUS folder:

```console
bash tools/get_boreas.sh --force
```

A second message reports a checkout git cannot read at all, from a truncated
copy or a clone interrupted after it started writing refs:

```console
ERROR: git could not report the state of /path/to/BOREAS, so whether
       it holds local work is unknown. Refusing to delete it.
       Inspect the checkout, or run
       bash tools/get_boreas.sh --force  to discard it.
```

The same `--force` discards it. A clone killed before it committed anything
does not get either message: the next install deletes it and clones it again.

The setup scripts of the Python modules (MORS, JANUS, CALLIOPE, ZEPHYRUS,
Aragog, Zalmoxis, VULCAN, Morrigan and atmodeller) never give these two messages: without
`--force` they install a module folder that is already there as it is
(`get_vulcan.sh` first runs `make` in its `fastchem_vulcan` folder) and print
the commands that move it to its release tag (for atmodeller, its pinned commit) or replace it; an empty folder
gets a new clone. `get_obliqua.sh` does the same for an Obliqua folder (for
a folder whose `.git` is a file it names no replace command: move that
folder away or delete it by hand), and
instantiates its Julia environment in place of the pip install; a link to a
folder stands for that folder. It stops, with or without `--force`, for the
PROTEUS folder, your home folder and a folder that holds one of them, for a
file or a broken link, for a path that holds a line break, for a path that
goes through a folder that does not
exist and then through `.` or `..`, and for a folder with files that is not an Obliqua
project; with `--force` it also stops for a folder with files that is not a
git clone of its own with a commit, and for a folder whose `.git` is a file (a git worktree or a submodule). They stop with an error when the pip install of the folder
fails, and `get_vulcan.sh` stops when the folder has no `fastchem_vulcan`
folder or its `make` fails.

### Data download errors or slow Zenodo downloads {#data-download-errors-or-slow-zenodo-downloads}

PROTEUS downloads input data through fwl-io from Zenodo, without an API token. A file that Zenodo does not serve is fetched from its DataverseNL mirror, and every file is checked against the committed registry. When neither source serves a file, the error lists the failure from each source: a timeout, a connection error or an HTTP 429 or 5xx clears if you retry later; a 404 or a checksum mismatch from both sources does not, so report it as an issue. `fwl-io check proteus` lists what is missing or corrupt among the datasets PROTEUS declares in its own manifest.

### PETSc complains about being in the wrong directory

First, check that you are in the correct directory when running `make` or `./configure`. If you are, this could be caused by the environment variable `PETSC_DIR` remaining set after a previous PETSc installation. Run `unset PETSC_DIR` and try again.

### `libudev.so.1` not found {#libudevso1-not-found}

This happens when compiling SPIDER within a Python environment that is incompatible with PETSc. Try compiling SPIDER (and/or PETSc) in your system's base Python environment, and ensure that you are not using Python >= 3.13, as SPIDER is only supported for Python versions <= 3.12 currently.

### Julia depot with no packages {#julia-depot-with-no-packages}

`import juliacall` stops with `Package PythonCall ... is required but does not seem to be installed`, or `using AGNI` stops with `failed to find source of parent package`. The project of Julia records its packages, but the folder in `JULIA_DEPOT_PATH` does not hold them. This happens when the value changed by hand, or when a move to a new depot had no network; the installer then stops at its import check, or earlier at a Python package it cannot download. Run `bash install.sh` again with network, or install the packages of each project from the PROTEUS folder; this changes no `Manifest.toml`:

```console
LD_LIBRARY_PATH="" "$PYTHON_JULIAPKG_EXE" --project="$CONDA_PREFIX/julia_env" -e 'using Pkg; Pkg.instantiate()'
LD_LIBRARY_PATH="" "$PYTHON_JULIAPKG_EXE" --project=AGNI -e 'using Pkg; Pkg.instantiate()'
```

A project that you set yourself with `PYTHON_JULIAPKG_PROJECT` needs the same command; the installer leaves it alone.

### Julia system image not found {#julia-system-image-not-found}

`import proteus`, `import juliacall` or a run with AGNI stops with `could not load library ".../.juliaup/bin/../lib/julia/sys.so"`, or pytest exits with code 1 and prints nothing. This happens in some shells, not all. juliapkg has recorded the juliaup launcher (`~/.juliaup/bin/julia`) as the Julia program, and juliacall looks for the Julia system image (`sys.so`) next to it, where there is none. Julia then ends the Python process, so there is no Python traceback.

Point juliacall at the real Julia program and at the Julia project of your Python environment. Set both variables together, because juliacall refuses one without the other, in the shell before any PROTEUS, AGNI or test command:

```console
export PYTHON_JULIACALL_EXE="$(julia --startup-file=no -e 'print(joinpath(Sys.BINDIR, "julia"))')"
export PYTHON_JULIACALL_PROJECT="$(python -c 'import juliapkg; print(juliapkg.project())')"
```

The first line asks Julia, through the launcher, for the path of the program it runs, for example `~/.julia/juliaup/julia-1.13.1+0.x64.linux.gnu/bin/julia`. The second prints the Julia project that juliacall uses for the active Python environment, which is `$CONDA_PREFIX/julia_env` in a conda environment. Run both with the `proteus` environment active.

To keep the values in every new shell, store them in the environment and activate it again:

```console
conda env config vars set -n proteus PYTHON_JULIACALL_EXE="$PYTHON_JULIACALL_EXE" PYTHON_JULIACALL_PROJECT="$PYTHON_JULIACALL_PROJECT"
conda deactivate && conda activate proteus
```

Set them again after a Julia update, since the path of the program changes with the version. Where juliacall starts Julia without them, leave both unset.

### Julia compatibility error {#julia-compatibility-error}

There are incompatibilities between Python and some versions of Julia. PROTEUS runs on Julia **1.13.x**: `install.sh` stops when it finds no Julia 1.13, and `proteus doctor` warns on any other version. The one exception: when the import of PROTEUS fails on `OpenSSL_jll` because Python links an OpenSSL older than 3.5, `install.sh` binds Julia 1.11 if juliaup holds that channel; run `conda install -c conda-forge 'openssl>=3.5'` first to use 1.13. Obliqua, the tides module, installs only on 1.11 or 1.13. Newer releases are untested and may fail when juliacall resolves shared libraries.

You must use **Python 3.12** with a supported Julia to avoid these problems. Add Julia 1.13
beside your default Julia, which stays as it is, and point `PYTHON_JULIAPKG_EXE` at its binary
in your conda environment:

```console
juliaup add 1.13
conda env config vars set -n proteus PYTHON_JULIAPKG_EXE="$(julia +1.13 --startup-file=no -e 'print(joinpath(Sys.BINDIR, "julia"))')"
conda deactivate && conda activate proteus
```

### Julia threads and signals {#julia-threads-and-signals}

Julia runs inside the Python process of PROTEUS and ends with it. This section covers exit code 138 on macOS (below), [a process that does not end after its run](#julia-exit), [output at the end of a run on Linux](#julia-exit-output) and [a crash at exit after a Julia task](#julia-task-at-exit).

A run on macOS can end with exit code 138 (SIGBUS) when the process exits, after the run has written its output. This happens with more than 1 Julia thread and the Julia signal handlers off. Handlers off is the default of juliacall, the package that runs Julia inside the Python process of PROTEUS.

PROTEUS therefore starts Julia with 1 thread: when `JULIA_NUM_THREADS` asks for more, PROTEUS sets `PYTHON_JULIACALL_THREADS=1` before it starts Julia and logs `Julia threads     1 (JULIA_NUM_THREADS=... not used; ...)`. A script that imports `juliacall` before `proteus` keeps the Julia threads it started with.

To run Julia with more threads, set `PYTHON_JULIACALL_THREADS`. PROTEUS then sets `PYTHON_JULIACALL_HANDLE_SIGNALS=yes`, unless you set it yourself. Julia, not Python, then handles SIGTERM (the request to stop from SLURM and from `kill`) and Ctrl-C:

- The run stops with a Julia backtrace. A Julia exit hook records status 25 (died, or exit requested by user) when the status was 0 (started) or 1 (running).
- The temporary folder `proteus_*` of the run stays in `$TMPDIR`.
- A program that the run started, such as SPIDER, can keep running after the run has stopped, and it does not react to SIGTERM or Ctrl-C. Stop it with `kill -KILL <pid>`.

On SLURM, start a single run in which Julia handles the signals with `exec`, not `srun`; see [Stop a run with scancel or the time limit](habrok_cluster_guide.md#stop-signals).

#### A process that does not end after its run {#julia-exit}

If a run has finished but its process does not end, find the `Julia exit` line in the log and compare it with the table below.

At a normal exit with 1 Julia thread, Julia runs its exit hooks (functions registered with `atexit` in Julia, such as the one that records the status). It then runs the finalizers of the Julia objects that still exist (the functions that free an object, for example close its file). With more than 1 thread, this full exit routine can leave the process waiting forever after the run has ended.

PROTEUS therefore lets Julia run only its exit hooks. The finalizers do not run, so data that is not written yet is lost from:

- a Julia file that is still open at exit;
- a Python object, such as an open Python file, that only a Julia object holds.

Python then shuts down as usual: it runs its `atexit` functions, frees the objects that it holds and keeps its exit code. Python `atexit` functions registered after the import of PROTEUS run before the Julia exit hooks; those registered before it run after them. On Linux the process then ends as [Output at the end of a run on Linux](#julia-exit-output) describes.

This covers a process that ends through Python: at the end of a script, with `sys.exit`, with an exception, and with a `KeyboardInterrupt` that Python raises. A stop by a signal that Julia handles does not end through Python, and this section does not cover it. With more than 1 thread, PROTEUS sets `PYTHON_JULIACALL_HANDLE_SIGNALS=yes` unless it is set already, so Julia handles SIGTERM, for example from `scancel` or a SLURM time limit. The tests show for such a stop with 2 threads that the status file reads 25 and that the process ends by SIGTERM within 60 seconds.

The `Julia exit` line of the log names the way Julia ends and counts the default and the interactive threads:

| Line in the log | Meaning |
|---|---|
| `Julia exit        Base._atexit, _exit after the Python shutdown (Julia threads: 3)` | Linux with 2 default threads and 1 interactive thread: Julia runs its exit hooks only, and the process ends with `_exit`. |
| `Julia exit        Base._atexit (Julia threads: 3)` | The same on macOS, and on Linux when the C library does not register `on_exit`: the C library exit is not changed. |
| `Julia exit        juliacall jl_atexit_hook (Julia threads: 1)` | 1 thread: Julia ends with its full exit routine. |
| `Julia exit        juliacall jl_atexit_hook (Julia threads: 3)` or `(Julia threads: unknown)` | PROTEUS could not replace the exit of juliacall and prints a warning that names the cause. The process can wait forever at exit. |

If a process waits at exit:

1. Read the file `status` in the output folder of the run. A code from 10 to 19 or 29 (`Completed`) or from 20 to 28 or 30 to 32 (`Error`) is final: the run has ended, and the wait comes after its end. This section covers a run with a final code. A code of 0 or 1, or no readable `status` file, means that the run has written no final code; no test covers a wait at exit in that case.
2. With a final code, end the process with `kill -TERM <pid>`, and with `kill -KILL <pid>` if it does not end. Output that a C or Fortran library still holds in a buffer can be lost.
3. To avoid the wait, run with 1 Julia thread: set `PYTHON_JULIACALL_THREADS=1` and do not give the Python option `-X juliacall-threads` with a value that asks for more than 1 thread (such as `2`, `auto` or `1,1`), since PROTEUS reads that option first.
4. Report the wait in an issue on the PROTEUS repository, with the `Julia exit` line of the log, any warning of PROTEUS about the Julia exit, the operating system, and the Julia and juliacall versions.

#### Output at the end of a run on Linux {#julia-exit-output}

Read this section when a C or Fortran library, such as SOCRATES, writes less output than you expect at the end of a run on Linux with more than 1 Julia thread.

PROTEUS ends such a process with `_exit`, the C function that ends a process at once. This happens after Python has shut down, with the exit code that Python sets.

**What is kept.** A C or Fortran library can hold output in a memory buffer before it writes the output to its file; writing it out is a flush. Just before `_exit`, the process flushes the buffers of the C library and of each gfortran runtime that is loaded. When Fortran code ends the process with `STOP` (the Fortran statement that ends a program), the flush covers the gfortran runtimes that are loaded when the import of PROTEUS ends.

**What is lost.** `_exit` skips these parts of a normal exit:

- The C exit handlers (functions that a program registers to run at exit) that were registered before the end of the import of PROTEUS do not run. Those registered later, for example by a library that the run loads, still run.
- The destructors of the shared libraries (their clean-up functions) do not run.
- Output that a library holds in a buffer of its own is lost, for example that of a C++ file stream (`std::ofstream`) that is still open.
- The buffered output of Fortran code is lost when its runtime is not a loaded gfortran library: code built with another compiler, or linked to a static gfortran runtime.

**Ctrl-C.** When Python code raises a `KeyboardInterrupt` that nothing catches, the tests show that the process ends by the signal SIGINT after the Python shutdown, as in a Python process without PROTEUS. A process that a signal ends runs no C exit handler, so the flush does not run and the buffered C and Fortran output can be lost; no test checks this output. With more than 1 Julia thread, Julia handles the signals (see [A process that does not end after its run](#julia-exit)), so a real Ctrl-C goes to the signal handler of Julia, not to Python; no test covers that case.

#### A crash at exit after a Julia task {#julia-task-at-exit}

A Julia task that still runs when the process exits can crash the C library exit. An example is a task that your script starts with `Threads.@spawn` and does not wait for. The crash comes after the run has written its output and its final status. The exit code then shows a crash, not the code that the run set. The status file still shows how the run ended.

Whether the crash can happen:

- On Linux, when the `Julia exit` line has an `_exit` part: the tests show no crash. With 4 Julia threads, 3 Julia tasks that still run at the end of the script end the process with exit code 0 in each of 3 runs. `_exit` skips the steps of the C library exit that come after the Python shutdown, other than the C exit handlers registered after the import of PROTEUS, which still run.
- On macOS: yes. The C library exit is not changed.
- On Linux, when the `Julia exit` line is `Base._atexit (Julia threads: N)` with no `_exit` part: yes, for the same reason.

To avoid a false failure:

- Wait for each of your Julia tasks before your script ends, with `wait(task)` or `fetch(task)`.
- Or run with 1 Julia thread.
- Read the status file of the run, not the exit code, to see whether the run finished.

---

## macOS

### PETSc compilation fails on Apple Silicon {#petsc-compilation-fails-on-apple-silicon}

!!! warning "Applies to: macOS on Apple Silicon (M1, M2, M3, Ultra)"

The `get_petsc.sh` script automatically detects Apple Silicon and applies the necessary workarounds. If it still fails, check the following.

**Prerequisites**

Make sure you have installed GCC and OpenMPI via Homebrew:

```console
brew install gcc open-mpi
```

Also ensure Xcode Command Line Tools are installed:

```console
xcode-select --install
```

**Common issues**

1. **Deprecated linker warnings** (macOS 13+/clang 15+): PETSc's configure uses `-bind_at_load` and `-multiply_defined` flags that are deprecated on modern macOS. The script suppresses these with `-Wl,-w`.

2. **C++ template errors** (macOS 26+/clang 17+): PETSc 3.19's CUDA/CUPM headers trigger `-Wmissing-template-arg-list-after-template-kw`. The script avoids this by disabling C++ (`--with-cxx=0`), which is safe because SPIDER is pure C.

3. **SDKROOT not set**: On macOS Catalina and later, system headers are inside the SDK, not `/usr/include`. The script sets `SDKROOT` automatically via `xcrun --show-sdk-path`.

??? info "Manual fix (if the script does not work)"
    1. Set environment variables:

        ```console
        export SDKROOT=$(xcrun --show-sdk-path)
        ```

    2. Navigate to `petsc/` and run the configure command manually:

        ```console
        cd petsc
        ./configure \
           PETSC_ARCH=arch-darwin-c-opt \
           LDFLAGS="-Wl,-w" \
           --with-debugging=0 \
           --with-fc=0 \
           --with-cxx=0 \
           --download-sundials2 \
           --COPTFLAGS="-g -O3"
        ```

    3. Build and test:

        ```console
        make PETSC_DIR=$(pwd) PETSC_ARCH=arch-darwin-c-opt all
        make PETSC_DIR=$(pwd) PETSC_ARCH=arch-darwin-c-opt check
        ```

    With `LDFLAGS="-Wl,-w"`, `get_petsc.sh` was tested on M1 Ultra (macOS 26.6.2). The earlier command, which also passed the Homebrew library path, was tested on M1 Ultra (macOS 15.6.1), M2 (macOS 26.2), and M4 Max (macOS 26.3).

### PETSc configure: "Downloaded sundials2 could not be used"

PETSc configure on macOS stops with:

```
Downloaded sundials2 could not be used. Please check install in .../arch-darwin-c-opt
```

and `configure.log` reports `_CVDense` and `_CVSpgmr` as undefined symbols.

A SUNDIALS 7 from Homebrew is in the linker search path ahead of the SUNDIALS 2.5 that PETSc downloads, and SUNDIALS 7 has no `CVDense`. `get_petsc.sh` passes no Homebrew library path, so on Apple Silicon, where Homebrew lives in `/opt/homebrew`, PETSc builds with a Homebrew SUNDIALS installed. `brew list --versions sundials` shows whether Homebrew's SUNDIALS is installed.

### PETSc tests error (network configuration)

Error when running the PETSc tests:

```console
Fatal error in PMPI_Init_thread: Other MPI error, error stack:
MPIR_Init_thread(467)...............:
MPID_Init(177).....................: channel initialization failed
MPIDI_CH3_Init(70).................:
MPID_nem_init(319).................:
MPID_nem_tcp_init(171).............:
MPID_nem_tcp_get_business_card(418):
MPID_nem_tcp_init(377).............: gethostbyname failed, localhost (errno 3)
```

This is a network configuration issue. To fix it, add the following to `/etc/hosts`, where `computername` is your hostname:

```console
127.0.0.1   computername.local
127.0.0.1   computername
```

Then enable Remote Login in your Sharing settings and add your user to the *allowed access* list.

### Errors during PETSc configuration or compilation (x86 header)

One of the following errors during PETSc configuration or compilation:

```
This header is only meant to be used on x86 and x64 architecture
#error "This header is only meant to be used on x86 and x64 architecture
```

Install Python via Homebrew and use pip to manage packages, rather than Conda.

### Errors during the SOCRATES compilation {#errors-during-the-socrates-compilation}

One of the following errors happen during the SOCRATES compilation (with `install.sh`, they are in its log file `install_<date>_<time>.log` in the PROTEUS folder):

1. `clang (LLVM option parsing): Unknown command line argument '-x86-pad-for-align=false'.  Try: 'clang (LLVM option parsing) --help'`
2. `clang (LLVM option parsing): Did you mean '--x86-slh-loads=false'?`

There is an issue with your compiler, either the standard Apple `clang` or `gcc` installed by `brew`. Follow the steps provided at the [StackOverflow thread](https://stackoverflow.com/questions/72428802/c-lang-llvm-option-parsing-unknown-command-line-argument-when-running-gfort):

```console
sudo rm -rf /Library/Developer/CommandLineTools
sudo xcode-select --install
```

### FastChem compilation with Apple Silicon

With Apple Silicon hardware (M1/M2/M3), the option `-march=native` sometimes causes issues.

Make sure to use the GNU version of `g++`, not the Apple one. The Apple version located at `/usr/bin/gcc` is actually a wrapper around `clang`.

The Homebrew version located at `/opt/homebrew/bin/` works well. Find out which `gcc` version Homebrew installed (`ls /opt/homebrew/bin/gcc-*`), and edit the file `make.globaloptions` in the FastChem directory to use, e.g. `g++-12` or `g++-13` instead of `g++`.

### Python netCDF library error {#python-netcdf-library-error}

Error: `Library not loaded: '@rpath/libcrypto.3.dylib'`

Create a symlink in the local Python installation. See [this guide](https://pavcreations.com/dyld-library-not-loaded-libssl-1-1-dylib-fix-on-macos/) for details.

```console
brew install openssl
```

Follow the instructions at the end of the `openssl` installation (replace `USERNAME` with your own system username):

```console
echo 'export PATH="/usr/local/opt/openssl@3/bin:$PATH"' >> /Users/USERNAME/.bash_profile
echo 'export LDFLAGS="-L/usr/local/opt/openssl@3/lib"' >>/Users/USERNAME/.bash_profile
echo 'export CPPFLAGS="-I/usr/local/opt/openssl@3/include"' >>/Users/USERNAME/.bash_profile
ln -s /usr/local/opt/openssl/lib/libcrypto.3.dylib /Users/USERNAME/opt/anaconda3/envs/proteus/lib/python3.10/site-packages/netCDF4/../../../
ln -s /usr/local/opt/openssl/lib/libssl.3.dylib /Users/$USER/opt/anaconda3/envs/proteus/lib/python3.10/site-packages/netCDF4/../../../
```

### `ModuleNotFoundError: No module named 'yaml'`

Install `yaml` via pip rather than via conda:

```console
python -m pip install pyyaml
```

### Missing `ifort` compilers

If the SOCRATES installation steps complain about missing `ifort` compilers:

Install Intel compilers from the [Intel oneAPI Toolkit page](https://www.intel.com/content/www/us/en/developer/tools/oneapi/toolkits.html). First install Intel oneAPI Base Toolkit, then Intel oneAPI HPC Toolkit. Follow the instructions provided after the installation to set the locations of `ifort` in your environment.

### `ModuleNotFoundError: No module named '_tkinter'`

Install the `tkinter` package using `brew`:

```console
brew install python-tk
```

### TkAgg backend / X-forwarding error

Error: `ImportError: Cannot load backend 'TkAgg' which requires the 'tk' interactive framework, as 'headless' is currently running`

If you are connecting to a computer over SSH, make sure to enable X-forwarding. This can be done in your SSH configuration file or as a command line parameter. Install [XQuartz](https://www.xquartz.org/) on your Mac.

### YAML library error

Error: `ld: unsupported tapi file type '!tapi-tbd' in YAML file '/Library/Developer/CommandLineTools/SDKs/MacOSX13.sdk/usr/lib/libSystem.tbd' for architecture arm64`

There is an issue with your `ld`, potentially caused by an existing installation of `anaconda`. Delete all traces of `anaconda` by following the steps at the [Anaconda uninstall guide](https://docs.anaconda.com/free/anaconda/install/uninstall/), then install Python via `brew`.

### gfortran cannot find system libraries

Error: `ld library not found for -lsystem`

This usually occurs when your operating system has been updated, but Xcode is not on the latest version. Try updating or reinstalling Xcode.

Alternatively, try adding the following flag to the gfortran compile and link steps:

```console
-L/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/usr/lib/
```

---

## Linux

### Cannot compile PETSc on compute cluster

There are various reasons that PETSc might have problems compiling. On a cluster, this could be caused by a mismatch between your MPICH version and SLURM. This is a known problem on Snellius.

Try loading the OpenMPI module:

```console
module load mpi/openmpi-x86_64
```

### Cannot compile PETSc, error moving libraries (Fedora/RHEL) {#cannot-compile-petsc-error-moving-libraries-fedorarhel}

If you are using Fedora or RedHat Linux distributions, you might encounter an error:

```
Error moving
  /home/$USER/PROTEUS/petsc/arch-linux-c-opt/externalpackages/f2cblaslapack-3.8.0.q2
  libraries
```

To resolve, follow these steps:

1. Install libraries:
    ```console
    sudo dnf install lapack lapack-devel lapack-static sundials-mpich \
        openmpi openmpi-devel f2c f2c-libs
    ```
2. Enable module utility: `source /etc/profile.d/modules.sh`
3. Load OpenMPI module: `module load mpi/openmpi-x86_64`
4. Add the commands from steps 2 and 3 to your `~/.bashrc` file.
5. Run the `get_petsc.sh` script again.

### `netcdff.so` not found

This happens when SOCRATES cannot find the NetCDF-Fortran library. Make sure that it's installed. You can also try adding the library location to your `LD_LIBRARY_PATH` variable. Find the location of the NetCDF-Fortran library using:

```console
nf-config --flibs
```
