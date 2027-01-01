# Running and output

This page covers how to launch or resume a single PROTEUS simulation from the command line, how to run it on a remote machine, where the results are written, and how to archive them. For running many simulations at once, see [Parameter grids](usage_grids.md).

## Running PROTEUS from the terminal

PROTEUS has a command-line interface (CLI) accessed by running `proteus` on the command line. Run `proteus --help` to list the available commands. To run a simulation:

```console
proteus start -c [cfgfile]
```

where `[cfgfile]` is the path to the configuration file. A good first test is the `all_options.toml` config in the `input` folder:

```console
proteus start -c input/all_options.toml
```

This writes its results to a timestamped `output/run_<timestamp>_xxxx/` folder inside your PROTEUS directory, because the config sets `params.out.path = "auto"`. Set `path` to a fixed string in the config to choose the folder name instead. See the [configuration guide](config.md) for how to edit configuration files and an explanation of their structure.

The most useful flags for `proteus start` are:

| Flag | Effect |
|---|---|
| `-c, --config [cfgfile]` | Path to the configuration file (required). |
| `--offline` | Skip the check for lookup tables and reference data to download. Use when the data is already present. |
| `--resume` | Resume the simulation from the state saved on disk rather than starting from `t = 0`. |
| `--deterministic` | Pin the JAX/XLA reduction order on top of the always-on BLAS thread pins. Use this when a coupled run fails on noise-floor floating-point divergence between launches (see [troubleshooting](troubleshooting.md#numerically-fragile-coupled-runs)). |

By default PROTEUS checks whether any lookup tables or data need to be downloaded before it runs; pass `--offline` to disable that check.

!!! tip "Long runs"
    A coupled simulation can run for hours. Detach it from the terminal so it survives disconnects, for example with `nohup`:

    ```console
    mkdir -p output
    nohup proteus start --offline -c input/all_options.toml > output/launch.log 2>&1 &
    ```

    On a remote machine, `tmux` is usually more convenient (see below).

## Resuming a stopped run

```console
proteus start --resume -c output/run_example/init_coupler.toml
```

Replace `run_example` with the folder of the stopped run. With `params.out.path = "auto"`, the original configuration selects a new folder.

PROTEUS selects the last helpfile row with readable interior and atmosphere snapshots.
The dummy and boundary interiors need no interior snapshot.
A dummy atmosphere needs no atmosphere snapshot.

### Entropy tables on resume

A resumed run keeps the pressure-entropy tables it was started with, also when the settings or the installed Zalmoxis changed since.

**Which bridgmanite entropy and which melt does the run use?** A run that reads PALEOS MgSiO$_3$ tables keeps the values of `brg_entropy` and `melt_heat` in `interior_struct.zalmoxis` it was started with. PROTEUS looks for each in this order:

1. The key of the tables, the file `.cache_info.txt` beside them: first in the run folder (`data/spider_eos`), then in the shared folder that the run recorded in `data/spider_eos_cache.txt`. A folder that lacks a table comes last. A key that names no entropy comes from a version of PROTEUS or Zalmoxis without this option. It means `"paleos"` when `fwl-zalmoxis` 26.12.10 or an earlier release made the tables, and `"debye893"` for a later release, because each release then used its own default. A development version of Zalmoxis counts as the release before it. A key that names no melt always means the melt of the PALEOS files (`melt_heat = "paleos"`). Tables without a key do not decide.
2. The file `init_coupler.toml` in the run folder, when no recorded folder has a key.
3. When neither names a value, the run keeps the one of the PALEOS files (`"paleos"`).

A warning says so when the configuration names the other value. To change the entropy or the melt, start a new run. A run that reads no PALEOS MgSiO$_3$ table takes the value of the configuration.

**Which form of the liquidus does the run use?** The run keeps its value of `interior_struct.zalmoxis.liquidus_curve`, also in the tables that it builds after a giant impact. PROTEUS looks at the keys of the tables in the order above. A key with `_liq=exact` means `"exact"`, and a key without `_liq` means `"flat"`. Without a key, a run that reads PALEOS MgSiO$_3$ tables takes the value in `init_coupler.toml`, or `"flat"` when the file or the field is missing. Any other run takes the value of the configuration. A warning says so when the run keeps another value than the configuration names.

**Which melting curve does the run use?** The run keeps its value of `interior_struct.zalmoxis.mantle_melting_curve`. PROTEUS looks for it as for the entropy and the melt: a key with `_curve=equilibrium` means `"equilibrium"`, and a key without `_curve` means `"paleos"`. For the other 3 options another value in the configuration only gives a warning. For the melting curve it stops the resume, because the 2 curves differ by up to 942 K. The helpfile, the tables and `init_coupler.toml` stay as they are.

**What stops a resume?**

- The configuration names another `mantle_melting_curve` than the run was started with. The error names both values.
- The run has the equilibrium melting curve, and the configuration now lacks a setting that this curve needs, for example it names another `mantle_eos`. The error names each setting.
- The run has the equilibrium melting curve, and its tables are more than 5 K off the curve of the installed Zalmoxis, for example because a new version changed the curve. The error names the folder, the pressure and both temperatures.
- The run recorded a table folder, no folder holds all files, and PROTEUS cannot build these tables: the mantle EOS is not a PALEOS one, or the SPIDER structure is in use. The error names the missing files.
- The run needs `init_coupler.toml` for the entropy, the melt, the liquidus or the melting curve, and the file does not parse or holds an unknown value of `brg_entropy`, `melt_heat`, `liquidus_curve` or `mantle_melting_curve`. The error names the file.
- The key of the tables holds a value of one of these options that this PROTEUS does not know. The error names the value and the run folder.
- The tables that the resumed run would keep have another entropy, melt, liquidus or melting curve than the run. The error names their folder and both settings.
- The run needs `"debye893"` or `"twostate"`, the `"equilibrium"` melting curve, or new tables with the `"exact"` liquidus, and the installed Zalmoxis does not have it. Update `fwl-zalmoxis`.

**When does PROTEUS compare the other settings?** When the resumed run asks for its tables again, PROTEUS compares their key with the key that the present settings give, once for each table folder. A warning gives both keys when they differ, or the reason when PROTEUS cannot make the present key, as for the PALEOS-API tables. The run asks at the start of a resume with giant impacts, at a giant impact, and at a structure update that follows a change of the dissolved H$_2$ or H$_2$O. A run without any of these logs no comparison.

**When does PROTEUS build the tables of a resumed run again?** At the start of the resume, when no recorded folder has a complete set: the key `.cache_info.txt`, the 2 phase boundaries, the 10 property tables, `valid_mask_solid.dat` and `valid_mask_melt.dat`. The 2 masks mark the table cells that hold real states; the tables of older versions do not have them. The shared folder of a run is also incomplete when the cache was emptied or the run moved to another machine, because the run records this folder as an absolute path. To keep the earlier tables, put them back at this path, or put a copy into `data/spider_eos` of the run, before the resume. The new tables keep the bridgmanite entropy, the melt, the liquidus and the melting curve of the run, but they come from the installed Zalmoxis. A warning names each folder with what it lacks, and says that the relation between entropy and temperature can change at this step.

**What happens at a giant impact?** The impact raises the planet mass. The tables reach 200 GPa plus 150 GPa for each Earth mass, and at most 10 TPa. When the impact changes this pressure by more than 1 part in 10$^6$, PROTEUS takes the tables of the new mass from the shared cache or makes them. New tables keep the bridgmanite entropy, the melt, the liquidus and the melting curve of the run, but they come from the installed Zalmoxis. When that is another version, a warning says that the solidus can change at this step. The run keeps its earlier tables until the new ones are complete. When a job ends while the new folder takes their place, the earlier tables wait in `data/spider_eos.old`, and the next resume moves them back.

### Time step limits on resume

After a slowdown, the adaptive controller can limit the growth factor to `params.dt.hysteresis_sfinc`.
The [helpfile](../Reference/output.md#model-tracking) column `dt_hysteresis_remaining` gives the number of requests for a longer step that still use this [growth limit](../Explanations/coupling_loop.md#time-stepping).
Each accepted step that requests an increase uses one count.
A restart keeps the count from the last complete snapshot.
If the column is absent, PROTEUS warns once and starts the count at zero.
Changing `params.dt.hysteresis_iters` to another positive value affects the next slowdown.
The default value of zero disables the limit immediately.

On each step with escape, the helpfile records the upper limit on the next timestep in `escape_dt_limit` (years). On a longer step, the same escape rate would ask for more than the share `escape.step_max_frac` of the mass that is left.
The controller applies the escape timestep floor to this value.
An impact can shift the time in the row without changing the step length used by escape.
A restart therefore uses the saved limit from the last complete snapshot.
The first step uses this limit even if you change the escape settings at restart.
Zero means that no limit applies, because the last step lost no mass. If the column is absent, PROTEUS warns and uses zero.

### Resuming a run with star-planet tides

`orbit.star_planet_model = 'sp1d'` reads the response of the planet to the star, so PROTEUS requires `orbit.perturber = 'star'` when it loads the configuration.
Keep the [orbit snapshot](../Reference/output.md#orbit-snapshots) with the interior snapshot.
PROTEUS checks the orbit model and tidal module against the configuration.
The time, semi-major axis, eccentricity and spin period must be finite and match the selected helpfile row.
If the eccentricity of the selected row lies outside the Hansen table, PROTEUS stops before it reads the snapshot.
With Obliqua above an eccentricity of 0.9, the saved response must contain every harmonic of the configured orders, or PROTEUS treats the snapshot as inconsistent.
PROTEUS [requests all of these harmonics](../Explanations/orbit.md#harmonics-in-the-tidal-response) in each tidal call.
A run that stops between eccentricity 0.9 and 0.95 can therefore use its saved response, and its first steps use the same heating, response and substep as a run without a stop.
A snapshot with fewer harmonics gives the approximate first step described below.

**With a matching snapshot**, the first interior step uses the saved heating and melt fraction.
The first orbit step uses the saved response of the planet to the star.
The adaptive orbit solver uses the saved substep.
If the snapshot has no substep (`dt_yr = -1`), the solver starts from `orbit.solver.dt0_yr`.
PROTEUS then computes the response for the next step.

**If the file is missing, damaged or inconsistent**, PROTEUS warns you that the first step is approximate.
The interior can read the heating and melt fraction from `data/tides_recent.dat`, which can belong to a different step.
After that interior step, PROTEUS computes the planet's response to the star before it advances the orbit.
The adaptive orbit solver starts again from `orbit.solver.dt0_yr`.

**If the file check is inconclusive**, PROTEUS stops with [`SnapshotCheckError`](troubleshooting.md#orbit-snapshot-check).

### Resuming a run with a satellite

If `orbit.satellite.include_satellite = true` and `orbit.planet_satellite_model` is `ps1d` or `ps1d_evec`, keep the [orbit snapshot](../Reference/output.md#orbit-snapshots) with the other snapshots.
It stores how each body responds to the other's tidal forcing, and the heat that the next interior step needs.
These models read the response of the planet to the satellite, so PROTEUS requires `orbit.perturber = 'satellite'` when it loads the configuration.
The orbit values that the model integrates must be finite and match the selected helpfile row: `ps1d` does not integrate the evection angle, which can be undefined.
The eccentricity checks of [star-planet tides](#resuming-a-run-with-star-planet-tides) apply to the satellite eccentricity.

If PROTEUS cannot determine whether the file opens, it stops with [`SnapshotCheckError`](troubleshooting.md#orbit-snapshot-check).
Removing the orbit file leaves the selected row unchanged.

If the snapshot is missing, damaged or inconsistent with the selected row, orbit model or tidal module, PROTEUS cannot use it.

1. For `ps1d_evec`, PROTEUS first checks the [relative distance from resonance](../Explanations/orbit.md#evection-resonance-ps1d_evec) at the selected row.
   The limit is 1.5 times the larger of `orbit.solver.resonance_margin_enter` and `orbit.solver.resonance_margin_exit`.
   If the distance is finite and its magnitude is at or below this limit, the run stops with `Unknown evection state`.
   Restore the matching orbit snapshot from a backup or start again.
2. In all other cases, including `ps1d`, PROTEUS warns you before an approximate restart.
   The first interior step can use heating and melt fractions from `data/tides_recent.dat`, which can belong to a different step.
   PROTEUS then computes both tidal responses on that interior and resets the [orbit substep](../Explanations/orbit.md#adaptive-substep-controller).
   For `ps1d_evec`, the resonance filter, history and time step cooldown return to their initial states.
   For this model, the last sample time and next output time for `fine_evection_data.csv` also reset.

After any `ps1d_evec` restart, check `fine_evection_data.csv` for repeated times.
Even when PROTEUS restores the orbit snapshot, the file can contain samples from after the selected row.
PROTEUS appends new samples when it repeats those steps.

In an Earth-Moon run with `ps1d`, SPIDER and AGNI, the restart time is 21 yr.
At 1,021 yr, the first step after restart, the surface tidal heat flux (`F_tidal`) is 1.16 MW m$^{-2}$ without the orbit snapshot.
With the orbit snapshot, the flux is 0.684 MW m$^{-2}$, the same as in the uninterrupted run.
These values depend on the state at restart.

### Resuming a run that stopped with status 19

A run can stop with status 19, volatile oxygen spent ([When escape drains the oxygen budget](../Explanations/outgas.md#when-escape-drains-the-oxygen-budget)). The run ends on the last helpfile row before the step that would solve with too little oxygen. The stop gives the interior snapshots, stellar spectra (`.sflux`) and tides files (`<year>_obliqua.nc`) of the dropped step an `.incomplete` name.

!!! warning "Files that the stop does not move"
    A tides file with the whole-year name of the last row can keep the state of the dropped step, and so can the files with one name for the whole run: `zalmoxis_output.dat`, `spider_mesh.dat`, `sat_tides.nc` and `fine_evection_data.csv`.

[Resume the stopped run](#resuming-a-stopped-run) with the same configuration.
PROTEUS resumes from the last row with a usable snapshot pair. With the Aragog interior, PROTEUS searches backwards and skips each [giant impact row](#resuming-a-run-after-a-giant-impact) it encounters before it finds a usable pair. Each required snapshot for the selected row must open.

- The dummy and boundary interiors write no interior snapshot. All other interiors require one.
- The dummy atmosphere writes no atmosphere snapshot. All other atmospheres require one.

The selected row can precede the last helpfile row.

- With Aragog, the stop writes no final interior snapshot.
- SPIDER names its snapshot `'%.0f.json'` from the time in years. If the stopped step and the last row round to the same whole year, the stopped step overwrites the snapshot of the last row.

PROTEUS schedules snapshots by step count (`params.out.write_mod`) and elapsed time (`params.out.dt_write_rel`).
If the last accepted step fell between scheduled snapshots, it can have a final atmosphere snapshot but no orbit snapshot.
If PROTEUS selects that row, follow the instructions for a missing orbit snapshot under [star-planet tides](#resuming-a-run-with-star-planet-tides) or [satellite tides](#resuming-a-run-with-a-satellite).
For `ps1d_evec`, the default `params.out.write_mod = 1` saves the orbit at each accepted step once both responses are available.

!!! note "The resumed run can stop again"
    With unchanged settings the resumed run can stop again at its first solve. The stop value is the lower of `outgas.mass_thresh` and 10$^6$ kg, so only an `outgas.mass_thresh` below 10$^6$ kg lowers it. Do not raise `outgas.mass_thresh` above every volatile and noble-gas total: the desiccation check can then count the planet as desiccated, and the desiccated path empties the atmosphere and, without solid-phase trapping, the melt.

### Resuming a run after a giant impact

With the Aragog interior, the snapshot describes the mantle before the impact re-melts it. If the search reaches an impact row, PROTEUS resumes from the last usable earlier pair and replays the impact. This applies whether or not the impact row has a complete pair. Keep accretion enabled for replay. If no earlier pair has enough history, start a new run. A usable snapshot after the impact needs no replay.

## Running PROTEUS on remote machines and servers

Using PROTEUS on a remote machine (for example Habrok or the Kapteyn cluster) is best done through `tmux`, which keeps programs running in the background for long periods. Full documentation is [here](https://tmuxcheatsheet.com/).

- Start a new tmux session:
    ```console
    tmux new -s <session_name>
    ```
- Inside the session, start your simulation:
    ```console
    proteus start -c input/all_options.toml
    ```
- Detach from the session with `Ctrl + b`, then `d`. Reattach later with:
    ```console
    tmux attach -t <session_name>
    ```
- List all sessions with `tmux ls`, and kill one with `tmux kill-session -t <session_name>`.
- The simulation stores its output in the PROTEUS `output/` folder. Check progress by reading the log files there.
- To see whether you are using CPUs on the cluster, run `htop -u $USER`; press `Ctrl + c` to exit.

For site-specific instructions, see the cluster guides: [Kapteyn](kapteyn_cluster_guide.md), [Snellius](snellius_cluster_guide.md), and [Habrok](habrok_cluster_guide.md).

## Output and results

A PROTEUS simulation creates several types of output file. With `params.out.path = "auto"` (as in the `all_options` example) the results land in a timestamped `output/run_<timestamp>_xxxx/` folder. The tree below outlines the purpose of the main files and subfolders:

```text
run_<timestamp>_xxxx/
 ├─runtime_helpfile.csv         <---- table containing the main simulation results
 ├─proteus_00.log               <---- the log file from the simulation
 ├─init_coupler.toml            <---- a completed copy of the configuration file
 ├─status                       <---- status of the simulation
 ├─data/
 │ ├─files ending in _atm.nc    <---- atmosphere data
 │ ├─files ending in _chem.nc   <---- atmospheric chemistry results (VULCAN)
 │ ├─files ending in _int.nc    <---- Aragog interior data (.json for SPIDER)
 │ └─data.tar                   <---- atmosphere & interior data archive
 ├─observe/
 │ └─files ending in .csv       <---- synthetic/simulated observations of the planet
 ├─offchem/
 │ ├─vulcan_{time}.csv          <---- mixing ratios at one snapshot (e.g. vulcan_12p320.csv)
 │ └─vulcan.csv                 <---- copy of the latest snapshot processed
 ├─plots/
 │ ├─plot_chem_atmosphere.png   <---- plot of atmospheric mixing ratios
 │ ├─plot_escape.png            <---- plot of volatile inventories over time
 │ ├─plot_global_log.png        <---- plot containing an overview of the simulation
 │ └─other files                <---- any other plots
```

The full column layout of `runtime_helpfile.csv` and the data-file formats are documented in the [output format reference](../Reference/output.md).

Use the completed run's `init_coupler.toml` for `proteus plot`.
The original file with `params.out.path = "auto"` selects a new folder.
Replace `run_example` with the name of your run folder.
Use `atmosphere` to plot atmospheric temperature profiles.

```console
proteus plot -c output/run_example/init_coupler.toml atmosphere
```

To make every available plot:

```console
proteus plot -c output/run_example/init_coupler.toml all
```

## Relocating the output root

By default every run is written under the `output/` folder inside your PROTEUS installation, so `params.out.path` names a subfolder of `<PROTEUS>/output/`. Set the `PROTEUS_OUTPUT_PATH` environment variable to write runs somewhere else instead, for example onto fast scratch storage on a cluster or into a shared area used by several checkouts:

```console
export PROTEUS_OUTPUT_PATH=/scratch/$USER/proteus_output
```

With that set, a run whose `params.out.path` is `trial1` lands in `/scratch/$USER/proteus_output/trial1/`, and its `data/`, `observe/`, `offchem/`, and `plots/` subfolders follow. Use an absolute path; `~` and `$VAR` references are expanded. Leaving the variable unset (or empty) keeps the default `<PROTEUS>/output/` location, so existing setups are unaffected. Only the run output moves: input files and the code tree are unchanged. When resuming or plotting a relocated run, keep the same `PROTEUS_OUTPUT_PATH` in the environment so PROTEUS looks in the right place.

## Timing a run

For a quick look at where the wall time of a run goes, set `PROTEUS_TIMING=1` before `proteus start`. The log then gets one `[INIT_TIMING]` line before the main loop, with the seconds spent in each init step (`data`, `structure`, `equilibrate`, `stellar`, `orbit`), and one `[IT_TIMING]` line per iteration, with the seconds spent in each module and `init_stage=1` for the first iterations, while the model settles. Each line ends with `other` (time not in a listed step) and `total`. A step that did not run is left out: `structure` and `equilibrate` on a resumed run, `equilibrate` without the Zalmoxis equilibration, and in `[IT_TIMING]` a module that was not called in that iteration. Independently of `PROTEUS_TIMING`, every Aragog run logs `[BACKEND] aragog solver=<name>`, the integrator that runs. PROTEUS reads the variable once at start-up, and leaving it unset costs nothing measurable.

To track performance over a longer time, use [proteus-bench](https://github.com/egpbos/proteus-bench) instead. It runs PROTEUS with timing switched on, records the timings together with the exact code, module versions and machine, and publishes a dashboard that compares each run with earlier ones, by date or by PROTEUS commit, and flags regressions.

## Archiving output files

A simulation can generate a large number of files, which becomes a problem when running large [parameter grids](usage_grids.md). The `params.out.archive_mod` configuration option tells PROTEUS when to gather a run's output files into `.tar` archives.

On resume, PROTEUS unpacks the runtime files, such as the EOS tables, and the latest 10 snapshot times from `data.tar`. To [replay a giant impact](#resuming-a-run-after-a-giant-impact), it also reads older snapshots as needed. The complete files in the archive are not changed. When an earlier stop cut the archive while the run added files to it, the resume first [removes the cut end](troubleshooting.md#resume-stops-the-archive-lost-data): the files of a stopped append are still in `data/`. When the cut file is not there, for example in a copy of the run folder that was not complete, the resume stops and does not change the archive. Archiving skips a file whose archived copy has the same size, modification time and contents.

Extract the archives before you analyse or plot the files. Use the saved configuration because `params.out.path = "auto"` in the input file selects a new folder. Replace `run_example` with the name of your run folder.

```console
proteus extract-archives -c output/run_example/init_coupler.toml
```

This deletes the archive after the unpack, so do not use it on a run that is still active. The archive stays when it can hold a file that was not unpacked.

This is reversible. To pack the data files back into `.tar` archives:

```console
proteus create-archives -c output/run_example/init_coupler.toml
```

---

**See also:** [Usage overview](usage.md) | [Configuration file](config.md) | [Output format reference](../Reference/output.md) | [Parameter grids](usage_grids.md) | [Postprocessing and chemistry](usage_postprocessing.md) | [Troubleshooting](troubleshooting.md)
