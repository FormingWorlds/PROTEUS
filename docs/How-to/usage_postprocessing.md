# Postprocessing and chemistry

After a PROTEUS simulation has run, its atmospheric state can be postprocessed to compute detailed chemistry, synthetic observations, and multi-angle thermal profiles. This page covers chemistry and the thermal profiles; synthetic observations have their own page, [Synthetic observations](usage_observations.md).

## Atmospheric chemistry with VULCAN

PROTEUS can run the [VULCAN](https://github.com/FormingWorlds/VULCAN) chemical kinetics model on the atmospheric state it has simulated. VULCAN needs `atmos_chem.module = "vulcan"` and the AGNI atmosphere (`atmos_clim.module = "agni"`). `atmos_chem.module = "dummy"` writes parameterised profiles in the same format without a kinetics solver, for testing.

### When chemistry runs: `atmos_chem.mode`

| `atmos_chem.mode` | At the end of `proteus start` | With `proteus offchem -c [cfgfile]` |
|---|---|---|
| `"none"` (default) | Not run | Runs at `atmos_chem.times` |
| `"offline"` | Runs at `atmos_chem.times` once the simulation stops on a termination criterion; not after a fatal error | Runs at `atmos_chem.times` |
| `"online"` | Rejected when the config is loaded: not yet implemented | Rejected |

`proteus offchem` runs the chemistry with both modes, `"none"` and `"offline"`, so a finished run can be postprocessed with other chemistry settings (for example [another network](#chemical-network-atmos_chemvulcannetwork), or photochemistry off) without running the evolution again:

```console
proteus offchem -c [cfgfile]
```

### Which snapshots: `atmos_chem.times`

| `atmos_chem.times` | Snapshots processed | Number of chemistry runs |
|---|---|---|
| `"end"` (default) | The final state of the simulation | 1 |
| `"all"` | Every atmosphere snapshot, `data/<time>_atm.nc` | One per snapshot |
| `[t1, t2, ...]` | For each time (yr), the first helpfile row at or after it, as `{Time = [t1, t2, ...]}`; times that give the same row run once | Up to the length of the list |
| `{key = [v1, v2, ...], ...}` | For each value, every helpfile row at which the column `key` reaches or crosses it (see below) | One per crossing |

The snapshots run in order of increasing time. Each target uses the latest atmosphere snapshot at or before its row, and each snapshot the latest helpfile row and stellar spectrum at or before its time: the state and spectrum the run had reached then, never a later one. A snapshot that AGNI treats as [transparent](../Explanations/coupling_loop.md#when-does-agni-treat-the-atmosphere-as-transparent) (surface pressure below `atmos_clim.agni.psurf_thresh`, by default 0.0001 bar) has no atmosphere to process, so it is skipped with a warning, as is a snapshot after desiccation.

#### States of the evolution: a table of helpfile columns

To run the chemistry at a state of the planet rather than at a fixed time, give `times` a table. Each key is a column of the helpfile (`runtime_helpfile.csv`), and each value is in that column's unit (see the [output reference](../Reference/output.md)): `T_surf` in K, `P_surf` in bar, `Phi_global` as a fraction, `Time` in years.

```toml
[atmos_chem]
    times = {Time = [1e2, 1e4, 1e6], Phi_global = [0.01], T_surf = [1500.0], end = true}
```

A value selects **every** row at which its column reaches it or crosses it, in either direction. A melt fraction that rises again after a giant impact and then falls crosses `Phi_global = 0.5` three times, giving three chemistry runs. `Time = [t]` selects the first row at or after `t`. `end = true` adds the final state. A value that is never reached is skipped with a warning.

With a list or a table, the run writes an atmosphere snapshot, and the helpfile, on each step that reaches a target, besides those it writes every `params.out.write_mod` steps, so each target has a snapshot of its own. A run made before this, or a target reached during the initialisation steps, uses the latest snapshot before the target instead, with a warning.

The chemistry of a snapshot uses the stellar spectrum that the climate of that snapshot used. A new spectrum is written every `params.dt.starspec` years, so set that interval short enough for the targets you choose.

### Chemical network: `atmos_chem.vulcan.network`

The network is the list of gases and reactions that VULCAN solves. Each option is named by its elements and selects one file in the `thermo/` folder of VULCAN:

| `network` | Elements | File with photochemistry | File with `photo_on = false` |
|---|---|---|---|
| `"SNCHO"` (default) | H, C, N, O, S | `SNCHO_photo_network_2025.txt` | none, refused when the config is loaded |
| `"SNCHO_2024"` | H, C, N, O, S | `SNCHO_photo_network.txt` | none, refused when the config is loaded |
| `"NCHO"` | H, C, N, O | `NCHO_photo_network.txt` | `NCHO_thermo_network.txt` |
| `"CHO"` | H, C, O | `CHO_photo_network.txt` | `CHO_thermo_network.txt` |

Use `"SNCHO"` for new work and `"SNCHO_2024"` to repeat a result that was made with the 2024 file. [Which sulfur network the chemistry uses](../Explanations/chemical_networks.md) gives the difference and its size.

**One run folder holds the results of one network.** VULCAN writes its network file into each `data/<time>_chem.nc`. PROTEUS compares that record with the config and stops, before it removes or writes a result, when they differ:

- `proteus start -r` with `mode = "offline"` checks every stored result.
- `proteus offchem`, and the chemistry at the end of a run, check the results that they keep. A result that they compute again can come from any network.
- A result without a record comes from an older PROTEUS version and counts as a result of `"SNCHO_2024"`.
- The check compares the names of the files. It does not see an edit inside a network file.

The message names the file and its network. When all kept results have the same network, it also names the option that continues with it.

To change the network of a whole run folder, set the new `network` and run `proteus offchem` with `times` that cover every stored result, for example `times = "all"`. If this stops half-way, the folder holds both networks until the same command has finished.

To compare two networks, copy the run folder and give the copy its own `params.out.path` and `network`; the tutorial [Compare two chemical networks](../Tutorials/chemical_networks.md) shows this.

### Condensation: `atmos_chem.vulcan.use_condense`

Condensation is off by default. With `use_condense = true` VULCAN condenses each gas for which the network has a condensation reaction: water (H$_2$O) and sulfur (S$_8$) with `"SNCHO"`, sulfur alone with `"SNCHO_2024"`, and no gas with `"NCHO"` and `"CHO"`. The log names the gases.

VULCAN condenses only from a model time of 10$^{10}$ s (about 300 years) on. To see whether it acted, read the attribute `model_time_s` of `data/<time>_chem.nc`. A run that settles or reaches its step limit before that time condenses nothing.

Nothing goes back: the water that VULCAN condenses does not reach the ocean, the interior, the helpfile or the climate of the evolution.

[Condensation and rainout](https://proteus-framework.org/VULCAN/Explanations/condensation.html) in the VULCAN documentation gives the growth rate and the saturation pressures.

### Rain in AGNI

AGNI rains out water, or another gas, where the snapshot is cold enough to condense it. The vertical mixing of VULCAN can then carry the gas up again, with or without `use_condense`. With `ini_mix = "outgas"` the gas is in every layer from the start, except a gas with a surface mixing ratio of `clip_vmr` (default 10$^{-10}$) or less, which the first composition leaves out. PROTEUS compares the top with the lowest layer of the snapshot and writes the result to the attribute `agni_rained_out` of `data/<time>_chem.nc`:

| `agni_rained_out` | Meaning | Log |
|---|---|---|
| `H2O`, or a list such as `CH4, H2O` | These gases of the network rained out: from the lowest to the top layer, their mixing ratio falls behind that of the gases that do not condense by more than 1 %. | 1 warning, `AGNI rained out H2O` |
| `none` | No gas of the network falls behind by more than 1 %. Water that condensed only in the lowest layer, for example into an ocean, can be missing here. | |
| `unknown` | The configuration sets `atmos_clim.agni.chemistry = "eq"`: AGNI computes chemical equilibrium, which changes the mixing ratios too. Water can have rained out. | |

`ncdump -h data/<time>_chem.nc | grep agni_rained_out` shows the attribute. A file without it comes from an older PROTEUS version. The snapshot does not record whether AGNI computed equilibrium chemistry. PROTEUS takes `atmos_clim.agni.chemistry` from the configuration that you give to the postprocessing, so use the value of the planet run there. With another value, the attribute can name gases that did not rain out, or say `unknown` for a column that it could judge.

The attribute describes the snapshot at the start of the chemistry, not the climate that `couple_agni` computes, and the `.csv` files do not hold it.

To see where a gas rained out, plot its mixing ratio in `data/<time>_atm.nc`: `x_gas` has 1 row for each layer, from the top down, and 1 column for each name in `gases`. Go up from the surface to the layer where the mixing ratio starts to fall. From there on up, do not use this gas, or the gases that it makes. When the attribute is `unknown` or missing, do this for water and for each other gas that can condense.

[What happens to water in a cold layer](../Explanations/chemical_networks.md#what-happens-to-water-in-a-cold-layer) gives the reason and an example.

### Initial composition: `atmos_chem.vulcan.ini_mix`

VULCAN integrates from an initial composition to a steady state, and the initial composition changes how many steps it needs to converge.

| `ini_mix` | Initial composition | Requirement |
|---|---|---|
| `"profile"` (default) | The mixing ratio profile of the atmosphere snapshot, interpolated in log pressure onto the VULCAN grid | |
| `"outgas"` | The outgassed surface mixing ratios are  used at every level | |
| `"previous"` | The result of the latest earlier chemistry snapshot, interpolated to new pressure grid | `atmos_chem.vulcan.fix_surf = true` |

`"previous"` is meant for `times = "all"` or a list, where consecutive snapshots are close in time and in composition, to help convergence.

### When the chemistry does not settle

VULCAN has a limit of 30,000 steps. When the mixing ratios still change there, the log of PROTEUS holds the warning `did not reach a settled steady state`. The result is written, but it is a state on the way and not an answer.

A second warning then names the gases that `still changed by more than a factor of 2 in the last half of the chemistry time`, with their pressures. Do not use the last values of these gases. If the second warning is absent, that does not show a steady state: the time step can be too long to follow a change, and a VULCAN whose `run_vulcan` does not return its history gives no second warning.

A run that cannot settle shows early: the line `Elapsed time` in the log hardly grows over thousands of steps. A cold atmosphere with nitrogen and sulfur can do this, because one rate of the two sulfur networks is far too fast at low temperature ([limits of the 2025 file](https://proteus-framework.org/VULCAN/Explanations/chemical_networks.html#limits-of-the-2025-file)). Then try the other sulfur network in a copy of the run folder.

### Bottom boundary condition

The bottom of the VULCAN column is the planet's surface. With `atmos_chem.vulcan.fix_surf = true` the mixing ratios are held at the outgassed surface values. With `false` (default), the surface VMRs are allowed to vary.

### Top boundary condition

The top of the column is set by `atmos_chem.vulcan.escape_bc`:

| `escape_bc` | Upper boundary | Requirement |
|---|---|---|
| `false` (default) | No gas crosses the top | |
| `true` | Each atom escapes at the rate PROTEUS computed for the snapshot | `fix_surf = true` |

With `escape_bc = true`, the escape rate of each element $e$ in the helpfile, `esc_rate_<e>` in kg s$^{-1}$, becomes a number flux of atoms through a sphere of radius `R_xuv`, the radius where the escape module evaluates escape:

$$F_e = \frac{\dot{M}_e \, N_A}{M_e \, 4 \pi R_\mathrm{xuv}^2}$$

A value of `R_xuv` below the surface radius `R_int`, including zero when the escape module leaves it unset, is replaced by `R_int`.

- Only the atoms in the network get a non-zero flux.
- VULCAN keeps the total number density of every layer fixed by hydrostatic balance, so escape changes the composition, not the pressure.
- The fluxes are constant during the VULCAN run, at the rates of the snapshot.
- VULCAN treats the column as plane-parallel, one unit of surface area. Spread over an `R_xuv` surface, the column loses atoms at a rate of $(R_\mathrm{int}/R_\mathrm{xuv})^2$ the PROTEUS escape rate.
- Atomic species are generated mostly by photolysis, so without photochemistry (`atmos_chem.photo_on = false`) PROTEUS logs a warning.
- With a free surface boundary condition, the mass budget will not be closed, so `escape_bc = true` requires `fix_surf = true`.

### Chemistry and climate together: `atmos_chem.vulcan.couple_agni`

By default VULCAN keeps the temperature and eddy diffusion ($K_{zz}$) profiles of the snapshot, which AGNI solved with the outgassed composition, the same at every height. The gases that VULCAN makes and destroys change the radiation, and so the temperature. With `couple_agni = true` the climate is solved again from the composition VULCAN computes, until the two agree:

```toml
[atmos_chem]
    module = "vulcan"
    mode   = "offline"

    [atmos_chem.vulcan]
        couple_agni    = true
        agni_call_frq  = 0      # climate updates only at the steady states of the chemistry
        agni_T_rtol    = 0.01   # settled when an update changes T by at most 1 % in every layer
        agni_max_calls = 10
```

PROTEUS sets AGNI up as it did for the snapshot, with the same configuration, surface condition and stellar spectrum, and loads the snapshot into it. Each time the chemistry reaches a steady state, AGNI solves the climate with VULCAN's composition, and VULCAN continues with the new temperature and $K_{zz}$ until an update leaves the temperature unchanged within `agni_T_rtol`. The chemistry takes steps of at most $10^{11}$ s in a coupled run. VULCAN 26.12.02 loses hydrogen atoms at a rate of about $3\times10^{-17}$ per second when `atmos_chem.moldiff_on = true`, so longer steps would change the composition of the column after each climate update. An uncoupled run has no such step limit. If the atom ratios H/O or C/O of a closed column (no escape, no fixed surface, no condensation) change by more than 1 %, coupled or not, the log gives a warning. A positive `agni_call_frq` also updates the climate every that many VULCAN steps. AGNI's own equilibrium chemistry is off in these solves, and `atmos_chem.Kzz_const`, when set, keeps $K_{zz}$ fixed. The coupled climate is written to `data/<time>_chematm.nc`, beside the snapshot, and the log gives its net flux at the top of the atmosphere against that of the evolution. The interior does not see this climate: the coupled state is a diagnostic of the snapshot, not a step of the evolution. When the temperature settles, VULCAN saves the state from before that last update, the one its chemistry is steady for. A VULCAN run that stopped at its time or step limit, or with the climate still changing after `agni_max_calls` updates, is kept and reported with a warning. This needs `atmos_clim.module = "agni"` with `atmos_clim.agni.solve_energy = true`, since a prescribed profile does not respond to the composition.

### Output files

Snapshot times in file names use the sub-year form of the other snapshots: `12p320` for t = 12.32 yr.

| File | Content |
|---|---|
| `data/<time>_chem.nc` | VULCAN NetCDF output of one snapshot, in CGS units |
| `offchem/<module>_<time>.csv` | Table of one snapshot, from the top of the atmosphere down. |
| `offchem/<module>.csv` | Copy of the table at the latest snapshot processed |
| `data/<time>_chematm.nc` | With `couple_agni`, the AGNI climate solved with the chemistry of that snapshot. A later result at the same time without `couple_agni` removes it |
| `offchem/mix.*`, `offchem/evo.*` | VULCAN's plots of the mixing ratios and their evolution |

Each chemistry call first clears `offchem/` (and its VULCAN input files), while the `data/*_chem.nc` files are kept. The chemistry plot (`plots/plot_chem_atmosphere.*`) shows the latest chemistry snapshot.

### Examples

Run VULCAN once on the final state, automatically at the end of the simulation:

```toml
[atmos_chem]
    module = "vulcan"
    mode   = "offline"
    times  = "end"
```

Postprocess every snapshot, each run starting from the result of the one before:

```toml
[atmos_chem]
    module = "vulcan"
    mode   = "offline"
    times  = "all"

    [atmos_chem.vulcan]
        ini_mix  = "previous"
        fix_surf = true
```

Run nothing automatically, then postprocess three chosen times with `proteus offchem -c [cfgfile]`:

```toml
[atmos_chem]
    module = "vulcan"
    mode   = "none"
    times  = [1e3, 1e5, 1e7]   # yr
```

### Grids

`proteus offchem --grid` (or `-g`) runs the chemistry on every case of a [grid](usage_grids.md) that has a helpfile:

```console
proteus offchem -g output/<grid folder>           # run the cases here
proteus offchem -g output/<grid folder> --slurm   # write a Slurm job array instead
```

- Each case runs `proteus offchem` with its own config, so `atmos_chem.module` must be set in every case.
- `max_jobs` of the grid file sets how many cases run at once, at most one per CPU core of the machine. With `--slurm`, the command writes `slurm_offchem.sh` to submit with `sbatch`, which packs the cases into jobs by `cores_per_job`, with `max_days` and `max_mem` per case, as the grid run does. Its jobs are named `proteusoffchem.grid.array`, so `scancel -n` stops them apart from those of the grid run.
- VULCAN compiles one chemical network file per local installation, so this command compiles it once, before any case runs, and refuses cases that use different networks.
- The command adds its log to `offchem.log` in the grid output folder, and the output of each case is in `logs/offchem/`.

### Chemistry configuration

The chemistry behaviour is further controlled by settings under `[atmos_chem]` and `[atmos_chem.vulcan]` in the configuration file. Key options include:

- `atmos_chem.vulcan.network`: [Chemical network](#chemical-network-atmos_chemvulcannetwork) to use (`"SNCHO"`, `"SNCHO_2024"`, `"NCHO"` or `"CHO"`)
- `atmos_chem.photo_on`: Enable photochemistry
- `atmos_chem.Kzz_on`: Enable eddy diffusion mixing

See the [atmosphere and chemistry reference](../Reference/config/atmosphere.md) for the full list of options.

## Synthetic observations

Transit and eclipse spectra of the simulated planet, with or without JWST
noise, have their own page: [Synthetic observations](usage_observations.md).

## Multiprofile analysis with AGNI

PROTEUS can postprocess the planet's atmosphere for a number of zenith angles. This yields localised thermal profiles based on the angle of irradiation on the atmosphere, which is particularly useful for tidally locked planets.

Access this functionality via the CLI, from within the PROTEUS directory:

```console
julia tools/multiprofile_postprocess.jl output/[outputdir] 0,36,45,89
```

This example computes results for four zenith angles (`0, 36, 45, 89`), but the script works for any number of zenith angles and creates a new `..._atm_z{angle}.nc` file in the `data/` directory of the output folder for each angle.

---

**See also:** [Usage overview](usage.md) | [Running and output](usage_running.md) | [Atmosphere and chemistry reference](../Reference/config/atmosphere.md) | [Synthetic observations](usage_observations.md) | [Observations reference](../Reference/config/observe.md) | [VULCAN submodule](https://proteus-framework.org/VULCAN/)
