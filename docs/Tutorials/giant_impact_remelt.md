# Giant impacts with a partial re-melt

This tutorial shows how a giant impact re-melts part of the mantle in a PROTEUS run.
You will write an impact timeline with a melt fraction and run the same planet with a full, a partial and no re-melt.
Then you read what the impact does to the mantle temperature, the liquid fraction of the mantle and the energy budget.

A giant impact melts the mass fraction $f$ of the mantle, the **melt fraction** of the impact.
PROTEUS raises the outermost mantle that holds this mass to the **initial condition** of the run, the thermal state that `planet.temperature_mode` sets at the start.
The deeper mantle keeps its state ([How much of the mantle an impact melts](../Explanations/model.md#how-much-of-the-mantle-an-impact-melts) explains the rule).
The setting `accretion.remelt` chooses $f$:

- `"full"`: $f = 1$, the whole mantle rises to the initial condition.
- `"computed"`: $f$ comes from the impact, as the Morrigan accretion module reports it or as the `f_melt` column of a timeline file gives it.
- Without a setting, a run with the Morrigan module uses `"computed"` and every other run `"full"`.

Four names on this page belong to the same quantity:

| Name | Where | What |
|---|---|---|
| $f$ | text | the melt fraction of an impact |
| `f_melt` | column of the timeline file (Step 1) | the $f$ of each impact, read by `"computed"` |
| `accretion.remelt` | configuration (Step 2) | chooses where $f$ comes from |
| `f_remelt` | output column (Step 4) | the $f$ that the impact applied on that row |

## Prerequisites

- PROTEUS installed with `bash install.sh` (see the [installation guide](../How-to/installation.md)), with the Aragog interior, and its environment active (`conda activate proteus`).
- `FWL_DATA` set (Step 3 downloads the interior data).
- `tomlkit` for Step 2; it comes with `pip install -e ".[develop]"`.

Run the Python blocks from the PROTEUS folder in one Python session, in the order of the steps.
Steps 4 and 6 use `out`, `runs` and `write_config` from Steps 1 and 2, and Steps 5 and 6 use `tables` from Step 4, so keep the session open during Step 3.
Run the commands of Step 3 in a second terminal, with the same environment and from the PROTEUS folder.
The 4 runs took about 4 minutes in total on a workstation.

## Step 1: write an impact timeline with a melt fraction

The `timeline` accretion module reads its impacts from a file with one row per impact.
The row in the code block below is one impact at 1000 yr: an impactor of 0.1 Earth masses hits a planet of 1 Earth mass.
The columns are, in order:

| Column | Meaning | Unit |
|---|---|---|
| `time` | time of the impact | yr |
| `M_target_before`, `M_impactor`, `M_merged_after` | masses of the target before, the impactor, and the merged body | kg |
| `v_impact`, `v_esc` | collision velocity and mutual escape velocity | m/s |
| `impact_parameter` | sine of the impact angle (0 is head-on) | 1 |
| `R_target_before`, `R_impactor` | radii of the target and the impactor | m |
| `rho_target`, `rho_impactor` | bulk densities | kg/m$^3$ |
| `a_before`, `a_after` | semi-major axis of the target before and of the merged body after | m |
| `e_before`, `e_after` | eccentricity before and after | 1 |
| `id_target`, `id_impactor` | body ids | |
| `f_melt` | melt fraction of the impact, from 0 to 1 | 1 |

You can leave the whole `f_melt` column out of the file.
A run with `accretion.remelt = "full"` then still works, but a run with `"computed"` stops at the start.
A column that is present needs a number in every row.
The block writes 3 files: one with $f = 0.3$, one with $f = 0$ (the impact adds mass but re-melts nothing), and one with a blank `f_melt` cell.

```python
import os

out = os.path.abspath(os.path.join('output', 'tutorial_remelt'))
os.makedirs(out, exist_ok=True)

header = (
    'time,M_target_before,M_impactor,M_merged_after,v_impact,v_esc,impact_parameter,'
    'R_target_before,R_impactor,rho_target,rho_impactor,a_before,a_after,e_before,'
    'e_after,id_target,id_impactor,f_melt'
)
impact = (
    '1000.0,5.972e+24,5.972e+23,6.569200000000001e+24,11493.277490259983,'
    '9599.456365907872,0.5,6284776.941068927,3231205.3330786866,5743.301092030068,'
    '4226.078100956827,74798935350.0,74660017423.92729,0.1,0.08646396912736636,0,1,'
)
for name, f_melt in (('f03', '0.3'), ('f00', '0.0'), ('blank', '')):
    with open(os.path.join(out, f'timeline_{name}.csv'), 'w') as file:
        file.write(header + '\n' + impact + f_melt + '\n')
print(sorted(os.listdir(out)))
```

On our run this printed:

```text
['timeline_blank.csv', 'timeline_f00.csv', 'timeline_f03.csv']
```

A blank `f_melt` cell is not a valid melt fraction. PROTEUS refuses the file when it reads it, also with `accretion.remelt = "full"`, which ignores the values:

```python
from proteus.accretion.common import read_timeline

try:
    read_timeline(os.path.join(out, 'timeline_blank.csv'))
except ValueError as err:
    print(err)
```

On our run this printed:

```text
impact 0 at t = 1.0000e+03 yr: f_melt must be finite and in [0, 1], got nan
```

## Step 2: write the configurations

The configurations start from `input/dummy.toml` and change the interior to Aragog ([model description](../Explanations/model.md)).
Aragog divides the mantle into cells, thin spherical shells, each with its own entropy.
The `dummy` interior, used in the fourth run, is a fast stand-in with one mantle temperature and no cells.
On Aragog, `planet.temperature_mode = "isothermal"` with `tsurf_init = 4000` sets a nearly uniform entropy, not one temperature.
With one entropy, the temperature rises with depth by compression.
Each run writes its state at every time step as one row of the output table `runtime_helpfile.csv`.
Its first row in our run has `T_magma`, the temperature at the top of the mantle, at 4000 K, and `T_cmb`, the temperature at the core-mantle boundary, at 6161 K.
The temperatures of that row come from a trial structure with the whole planet mass; from the second row on, they belong to an interior that holds the planet mass less the volatiles ([why](../Explanations/dummy_modules.md#how-the-dummy-structure-holds-the-planet-mass)), and `T_cmb` is 6083 K.
Its column `Phi_global`, the liquid fraction of the mantle (Step 4), is 1: the mantle starts fully molten.
The run stops at 1500 yr, 500 yr after the impact.
The stop at solidification is off.
The first 2 model years use 1 yr steps (`static`).
After that, while the history has at most `params.dt.window` + 3 rows, the controller requests `params.dt.initial` (10 yr here).
An impact starts this count again, including the impact row, even when a row carries an earlier atmospheric flux.
The hot surface loses heat fast, and the interior keeps the surface flux of a row over the whole next step ([coupling loop](../Explanations/coupling_loop.md)).
Only the later, dynamic steps use the floor set by `params.dt.minimum` (10 yr here) and `params.dt.minimum_rel`.
The upper limit is `params.dt.maximum` (100 yr here) plus `params.dt.maximum_rel` times the model time.
Other limits can still shorten a step, for example to reach the impact time.
The structure module stays `dummy` (`interior_struct.module`, set in `input/dummy.toml`); it gives the planet radius and the core size from scaling laws.
PALEOS is the set of equation-of-state (EOS) tables of the mantle material.
The numbers on this page come from runs on the PALEOS tables [v1.3.0](https://doi.org/10.5281/zenodo.22776069), with the separate solid and liquid MgSiO3 tables [v1.1.0](https://doi.org/10.5281/zenodo.19680050); with other versions, such as the [current defaults](../Reference/data.md#equations-of-state), your numbers differ.
The dummy structure still reads the table `interior_struct.zalmoxis`: it names the mantle EOS, and its `lookup_nP` and `lookup_nS` set the pressure and entropy points of the PALEOS EOS table that Aragog reads (150 by 60, to keep the runs short).
The configuration check requires `interior_struct.melting_dir` for Aragog unless the structure module generates a PALEOS table set, and the dummy structure generates none.
Aragog then reads the melting curves from the PALEOS EOS table and not from this folder, and the run prints a warning that you can ignore.
Aragog runs on the uniform mesh here (`interior_energetics.aragog.cmb_cell_thickness = 0`), not on the default mesh with its 3000 m cell at the core-mantle boundary; the end of Step 3 compares the 2 meshes.
The block writes 4 configuration files: `full`, `f03` (`computed` with $f = 0.3$), `f00` (`computed` with $f = 0$) and `dummy_f03` (the dummy interior with $f = 0.3$).
The `full` run reads the $f = 0.3$ timeline but ignores its `f_melt` value.

```python
import copy
import tomllib

import tomlkit

with open(os.path.join('input', 'dummy.toml'), 'rb') as file:
    base = tomllib.load(file)


def write_config(name, remelt, timeline, interior='aragog'):
    """Write <out>/<name>.toml: input/dummy.toml with one impact and the given re-melt."""
    cfg = copy.deepcopy(base)
    cfg['params']['out'].update(path=os.path.join(out, name), write_mod=1, plot_mod=0)
    cfg['params']['out']['archive_mod'] = 'none'
    cfg['params']['stop']['time']['maximum'] = 1500.0
    cfg['params']['stop']['solid']['enabled'] = False
    cfg['params']['dt'].update(initial=10.0, minimum=10.0, maximum=100.0)
    cfg['accretion'] = {
        'module': 'timeline',
        'remelt': remelt,
        'timeline': {'timeline_path': os.path.join(out, f'timeline_{timeline}.csv')},
    }
    cfg['interior_energetics']['module'] = interior
    if interior == 'aragog':
        cfg['planet'].update(temperature_mode='isothermal', tsurf_init=4000.0)
        cfg['interior_struct']['melting_dir'] = 'Monteux-600'
        cfg['interior_struct'].setdefault('zalmoxis', {}).update(lookup_nP=150, lookup_nS=60)
        cfg['interior_energetics'].setdefault('aragog', {})['cmb_cell_thickness'] = 0  # uniform mesh
    path = os.path.join(out, f'{name}.toml')
    with open(path, 'w') as file:
        file.write(tomlkit.dumps(cfg))
    return path


runs = {
    'full': write_config('full', 'full', 'f03'),
    'f03': write_config('f03', 'computed', 'f03'),
    'f00': write_config('f00', 'computed', 'f00'),
    'dummy_f03': write_config('dummy_f03', 'computed', 'f03', interior='dummy'),
}
print(runs)
```

## Step 3: run the planet

Download the interior data once; the command reads `f03.toml` from Step 2:

```text
proteus get interiordata --config-path output/tutorial_remelt/f03.toml
```

Then run the 4 configurations one after the other in the second terminal; together they take about 4 minutes.
Each run writes its output table `runtime_helpfile.csv` (the helpfile) into its output folder, and the last command shows how each run ended.

```console
proteus start --offline -c output/tutorial_remelt/full.toml
proteus start --offline -c output/tutorial_remelt/f03.toml
proteus start --offline -c output/tutorial_remelt/f00.toml
proteus start --offline -c output/tutorial_remelt/dummy_f03.toml
cat output/tutorial_remelt/*/status
```

In our run of this page on a workstation, each Aragog run took about 1 minute, and the dummy run 8 seconds.
Each Aragog run warns that an isothermal initial condition is not guaranteed to be fully molten.
Only `planet.temperature_mode = "liquidus_super"` starts above the liquidus, the temperature above which the mantle is fully molten, for any mantle.
Here the mantle starts fully molten (liquid fraction `Phi_global` 1, defined in Step 4) and crystallises a little before the impact (0.974 at 952 yr).
On our run all 4 ended with the status `Completed (target time)`, as the last command shows.

**Known limit.** After the impact the Aragog solves of this case are stiff: on the uniform mesh the slowest solve takes 33,810 steps of CVODE, the time integrator inside Aragog, in the run with $f = 0.3$, and 85,540 steps in the run with $f = 0$.
On the default mesh, with its 3000 m cell at the core-mantle boundary, the run with $f = 0.3$ also reaches 1500 yr, but its slowest solve takes many more steps: 186,145 with `mixing_length = "constant"`, the default, and 324,213 with `mixing_length = "nearest"`.
So this page runs Aragog on the uniform mesh.

## Step 4: read the impact row

The impact row is the row at `Time` = 1000 yr.
On that row:

- `f_remelt` is the melt fraction that the impact applied, 0 on a row without an impact;
- `step_dE_impact_J` is the heat that the re-melt added to the mantle \[J\];
- `Phi_global` is the liquid fraction of the mantle: the mean liquid fraction $\phi$ of the cells, each cell counted by its mass;
- a cell has $\phi = 0$ when solid and $\phi = 1$ when fully molten;
- `T_magma` is the temperature at the top of the mantle \[K\], and `T_cmb` the temperature at the core-mantle boundary \[K\].

Other pages call `Phi_global` the global melt fraction or the mantle melt mass fraction; neither is the melt fraction $f$ of an impact.
Each table shows the first row, the row before the impact, the impact row, the row after it and the last row.

```python
import pandas as pd

cols = ['Time', 'f_remelt', 'Phi_global', 'T_magma', 'T_cmb', 'step_dE_impact_J']
tables = {}
for name in runs:
    tables[name] = pd.read_csv(os.path.join(out, name, 'runtime_helpfile.csv'), sep=r'\s+')
for name in ('full', 'f03', 'f00'):
    t = tables[name]
    i = int(t.index[t['Time'] == 1000.0][0])
    print(f'--- {name}')
    print(
        t.loc[[0, i - 1, i, i + 1, len(t) - 1], cols].to_string(
            float_format=lambda v: f'{v:.6g}'
        )
    )
```

On our run this printed:

```text
--- full
      Time  f_remelt  Phi_global  T_magma   T_cmb  step_dE_impact_J
0        0         0           1     4000  6161.3                 0
17 924.905         0    0.979849  3530.97 5821.73                 0
18    1000         1           1  4000.07 6082.67        1.0599e+31
19 1060.08         0           1   3972.9 6172.09                 0
25    1500         0    0.996706  3757.39 6003.71                 0
--- f03
      Time  f_remelt  Phi_global  T_magma   T_cmb  step_dE_impact_J
0        0         0           1     4000  6161.3                 0
17 924.905         0    0.979849  3530.97 5821.73                 0
18    1000       0.3      0.9761  4000.07 5814.62       2.52846e+30
19 1060.08         0    0.971858  3839.26 5947.81                 0
31    1500         0    0.959783  3392.92 5925.26                 0
--- f00
      Time  f_remelt  Phi_global  T_magma   T_cmb  step_dE_impact_J
0        0         0           1     4000  6161.3                 0
17 924.905         0    0.979849  3530.97 5821.73                 0
18    1000         0    0.976413   3496.9 5814.62                 0
19 1060.08         0    0.969237  3472.47 5942.37                 0
25    1500         0     0.94772  3311.11  5904.4                 0
```

The full re-melt raises the whole mantle: `Phi_global` is 1, `T_cmb` goes back to 6083 K, its value at the start on this structure, and the re-melt adds the most heat ($1.1 \times 10^{31}$ J).
The partial re-melt with $f = 0.3$ raises `T_magma` to 4000 K and adds $2.5 \times 10^{30}$ J; the run with $f = 0$ adds none.
`T_cmb` is the same in the $f = 0.3$ and $f = 0$ runs (5814.62 K), because the deeper mantle keeps its entropy.

On the row after the impact, `T_cmb` rises in all 3 runs, also without a re-melt: from 5815 to 5942 K at $f = 0$.
Most of this rise is compression.
The impact row still holds the temperatures on the mesh from before the impact; on the next row the mesh has grown with the planet, and the pressure of the deepest cell goes from 130 to 142 GPa.
At the same entropy the PALEOS table gives 5815 K at the lower and 5951 K at the higher pressure; the mantle also cools during the step, so the row shows less.

The partial re-melt adds 0.24 of the heat of the full re-melt, not 0.30.
The melt fraction $f$ counts the mass of the dummy structure, which has a uniform density.
The heat counts the mass of each cell from the PALEOS density, which is lower at the top ([known limit](../Explanations/dummy_modules.md#which-mantle-aragog-uses-on-the-dummy-structure)).
Before the re-melt, the outer 30 % of the structure mass holds 24 % of that cell mass, and the cell-by-cell check below gives the rest.

??? info "Cell-by-cell check of the heat (outside this tutorial)"
    A separate check of this case recomputed the heat of each cell at the re-melt from the entropy before and after it; its script is not part of PROTEUS.
    The 16 fully re-melted cells take the same heat as in the full re-melt, and the partly re-melted cell at the melt front takes 6 % of the heat it takes in the full re-melt.
    In the full re-melt the 16 top cells hold 24.2 % of the cell mass (with the density before the re-melt) and take 23.8 % of the heat: per kilogram they take 3.66 MJ against 3.75 MJ for the deeper mantle, because their entropy rises more (929 against 755 J/kg/K) but at a lower temperature (about 3940 K against 4960 K along the path).

```python
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for name, label in (('full', 'full'), ('f03', 'computed, f = 0.3'), ('f00', 'computed, f = 0')):
    t = tables[name]
    axes[0].plot(t['Time'], t['T_magma'], label=label)
    axes[1].plot(t['Time'], t['Phi_global'], label=label)
for ax, ylabel in zip(axes, ('T_magma [K]', 'Phi_global')):
    ax.axvline(1000.0, ls=':', color='grey')
    ax.set_xlabel('Time [yr]')
    ax.set_ylabel(ylabel)
axes[0].legend()
fig.tight_layout()
fig.savefig(os.path.join(out, 'remelt_runs.png'))
```

The block draws the plot into `output/tutorial_remelt/remelt_runs.png`; the page does not show it.
In the plot, the left panel shows `T_magma` and the right panel `Phi_global` against time, one line per run, and the dotted line marks the impact.
The 3 lines agree before the impact.
At the impact the full and the $f = 0.3$ runs jump to 4000 K, the full run also to `Phi_global` = 1, and the $f = 0$ run does not jump.

## Step 5: why the liquid fraction can fall at a partial re-melt

Compare `Phi_global` on the impact row of the runs with $f = 0.3$ and $f = 0$.

```python
phi = {
    name: float(tables[name].loc[tables[name]['Time'] == 1000.0, 'Phi_global'].iloc[0])
    for name in ('f03', 'f00')
}
print(f'Phi_global at the impact: f = 0.3 {phi["f03"]:.6f}, f = 0 {phi["f00"]:.6f}')
```

On our run this printed:

```text
Phi_global at the impact: f = 0.3 0.976100, f = 0 0.976413
```

At the impact, the run with $f = 0.3$ has the lower `Phi_global`, by 0.0004.
The difference is small, but its sign is the opposite of what a hotter mantle suggests.
The top is 503 K hotter (`T_magma` 4000 K against 3497 K), and the re-melt added $2.5 \times 10^{30}$ J.
The reason is how `Phi_global` weights the cells.
Each cell counts with its mass $\rho V$, and $\rho$ is the density at the current entropy.
The re-melt heats a cell, so its density falls and it counts for less.
In this planet the re-melted outer 30 % of the mantle mass is already fully molten before the impact, so the re-melt adds heat there but no melt: the re-melt acts on 17 cells (the log of the run gives this number), and at 952 yr the outer 20 cells have $\phi = 1$.
These hotter molten cells count for less in the average.
Some deeper cells are not fully molten ($\phi < 1$); they now count for more, and the mean drops.
No heated cell becomes less molten: the [cell-by-cell check](#step-4-read-the-impact-row) of Step 4 found the 17 re-melted cells fully molten ($\phi = 1$) in both runs, with a mass $\rho V$ 0.3 to 5.6 % lower at $f = 0.3$.
The liquid mass that PROTEUS reports does fall, because `M_mantle_liquid` is `Phi_global` times the mantle mass, and the mantle mass is the same in both runs: it is $1.25 \times 10^{21}$ kg (0.03 %) lower at $f = 0.3$.
We expect a rise of `Phi_global` when the outer mantle is partly solid at the impact, because the re-melt then adds melt.
This tutorial does not run that case.
This mantle is 98 % molten before the impact (`Phi_global` 0.980 at 925 yr), so the effect of a partial re-melt shows in the heat and in `T_magma`, not in `Phi_global`.
After the impact the re-melted planet stays hotter and more molten: at 1500 yr `Phi_global` is 0.960 against 0.948 (Step 4).

## Step 6: other interiors

The dummy interior has one mantle temperature and no cells.
At an impact it moves that temperature the share $f$ of the way from its value just before the impact to the initial temperature `planet.tsurf_init`, so two impacts compound.
The dummy run keeps the default `tsurf_init` of 4000 K, because Step 2 changes the temperature settings only for Aragog.
The rule never cools the mantle: a mantle hotter than `tsurf_init` keeps its temperature.
The scalar interiors book no re-melt heat, so `step_dE_impact_J` is 0 on the impact row of the dummy run.
The row before the impact in the table is at 949.7 yr.
The mantle evolves further until the impact at 1000 yr, so the table does not show the value that the rule starts from.

```python
t = tables['dummy_f03']
i = int(t.index[t['Time'] == 1000.0][0])
print(
    t.loc[[i - 1, i, i + 1], ['Time', 'f_remelt', 'T_magma', 'Phi_global']].to_string(
        float_format=lambda v: f'{v:.6g}'
    )
)
```

On our run this printed:

```text
      Time  f_remelt  T_magma  Phi_global
18 949.659         0  3475.31           1
19    1000       0.3  3618.25           1
20 1080.55         0  3581.01           1
```

PROTEUS refuses an accretion run on the boundary interior.
That interior cannot shorten a time step to land on the impact time.
PROTEUS also refuses SPIDER, which has no re-melt path.
It also refuses `interior_struct.module = "spider"`.
The refusal comes when PROTEUS loads the configuration:

```python
from proteus.config import read_config_object

try:
    read_config_object(write_config('boundary', 'computed', 'f03', interior='boundary'))
except ValueError as err:
    print([line.strip() for line in str(err).splitlines() if 'cannot run with' in line][0])
```

On our run this printed:

```text
accretion.module = 'timeline' cannot run with interior_energetics.module = 'boundary': a giant impact re-melts the mantle and has to be applied where the timeline places it, but the boundary interior does not forward its interior state object to the time-stepper, so the step cannot be shortened to land on a scheduled impact. Use interior_energetics.module = 'aragog' (or 'dummy' for a test).
```

## Step 7: the radius after the impact with a Zalmoxis structure

The dummy structure of Steps 2 to 6 takes the radius from scaling laws, so the temperature of the mantle does not change it.
The Zalmoxis structure solves the balance of pressure and gravity with the PALEOS EOS, and a hotter mantle then gives a larger planet.
After an impact PROTEUS solves this structure until it has the temperature of the re-melted planet ([the structure of the planet after an impact](../Explanations/model.md#the-structure-of-the-planet-after-an-impact) explains the steps).

The block below takes the $f = 0.3$ configuration of Step 2 and changes 2 settings.
The structure module becomes Zalmoxis, with a core of 32.5 % of the planet mass.
The initial condition becomes `"liquidus_super"`, a mantle that is fully molten at every depth.

```python
with open(runs['f03'], 'rb') as file:
    cfg = tomllib.load(file)
cfg['params']['out']['path'] = os.path.join(out, 'zalmoxis_f03')
cfg['planet']['temperature_mode'] = 'liquidus_super'
cfg['interior_struct'].update(module='zalmoxis', core_frac=0.325, core_frac_mode='mass')
with open(os.path.join(out, 'zalmoxis_f03.toml'), 'w') as file:
    file.write(tomlkit.dumps(cfg))
```

Zalmoxis also needs the EOS table of the iron core, which the runs of Step 3 did not.
Download it in the second terminal, then run the planet and keep what it prints in a file:

```console
proteus get interiordata --config-path output/tutorial_remelt/zalmoxis_f03.toml
proteus start --offline -c output/tutorial_remelt/zalmoxis_f03.toml > output/tutorial_remelt/zalmoxis_f03.txt 2>&1
```

The run took 24 minutes on one core of a cluster node.
Then read the lines about the structure and the radius before and after the impact:

```python
with open(os.path.join(out, 'zalmoxis_f03.txt')) as file:
    for line in file:
        if 'structure after the impact' in line:
            print(line.split(']')[-1].strip())
t = pd.read_csv(os.path.join(out, 'zalmoxis_f03', 'runtime_helpfile.csv'), sep=r'\s+')
i = int(t.index[t['Time'] == 1000.0][0])
print(
    t.loc[[i - 1, i, i + 1], ['Time', 'M_int', 'R_int', 'P_cmb', 'Phi_global']].to_string(
        float_format=lambda v: f'{v:.6g}'
    )
)
```

On our run this printed:

```text
structure after the impact, solve 1: temperature differs from the re-melted planet by 0.01 in the mantle (mean) and 0.002 in the core
structure after the impact, solve 2: temperature differs from the re-melted planet by 0.00067 in the mantle (mean) and 0.00011 in the core
      Time       M_int       R_int       P_cmb  Phi_global
24 992.346 5.61272e+24 6.57726e+06 1.19236e+11     0.93933
25    1000   6.211e+24 6.78848e+06 1.31216e+11    0.934002
26 1010.01 6.21507e+24 6.78848e+06 1.31216e+11    0.934355
```

The impact needed 2 new solves.
The first one used a mantle temperature that was 1 % off that of the re-melted planet, more than the limit of 0.5 %; after the second one the difference is 0.07 %.
The radius `R_int` rises by 211 km and the pressure at the core-mantle boundary `P_cmb` from 119 to 131 GPa.
`Phi_global` falls although the impact adds heat, because the same entropy gives less melt at a higher pressure.
These rows do not separate this effect from the change of the cell masses in Step 5.
The next row has the same radius: PROTEUS solves the structure again when the mantle has cooled or crystallised enough ([when the structure updates](../Explanations/model.md#structure-interior-coupling)).

## Step 8: a mantle that holds water

In Steps 1 to 7 the dissolved water does not change the density of the mantle.
With `interior_struct.zalmoxis.dry_mantle = false` it does: Zalmoxis then puts the dissolved water into the mantle and solves the structure with it ([the dissolved mass in the structure](../Explanations/model.md#the-dissolved-mass-in-the-structure)).
An impact is a hard case for this step, because the mantle grows and its melt fraction changes in one row, while the structure solve itself brings no water into the mantle and takes none out.

The block below takes the configuration of Step 7 and changes 3 settings.
CALLIOPE computes how much of each volatile dissolves in the melt, and the planet starts with 1000 ppm of its mantle mass as hydrogen.

```python
cfg['params']['out']['path'] = os.path.join(out, 'zalmoxis_wet')
cfg['outgas']['module'] = 'calliope'
cfg['planet']['elements']['H_budget'] = 1000.0
cfg['interior_struct']['zalmoxis']['dry_mantle'] = False
with open(os.path.join(out, 'zalmoxis_wet.toml'), 'w') as file:
    file.write(tomlkit.dumps(cfg))
```

```console
proteus start --offline -c output/tutorial_remelt/zalmoxis_wet.toml > output/tutorial_remelt/zalmoxis_wet.txt 2>&1
```

The run took 42 minutes on one core of a cluster node.
Every structure solve writes one line that compares the dissolved mass in the solved mantle with the booked mass; `0.01` means 1 %.
The booked mass is what the last outgassing solve dissolved, adjusted to the melt fraction of the present step.
The solve runs before the outgassing of its step, so the booked mass can differ from the `H2O_kg_liquid` that the output table lists for that step.
Read these lines from the impact on:

```python
with open(os.path.join(out, 'zalmoxis_wet.txt')) as file:
    lines = file.read().split('Giant impact at')[1].splitlines()
for line in lines:
    if 'after the impact' in line or 'Dissolved volatiles in the structure' in line:
        print(line.split(']')[-1].strip())
t = pd.read_csv(os.path.join(out, 'zalmoxis_wet', 'runtime_helpfile.csv'), sep=r'\s+')
i = int(t.index[t['Time'] == 1000.0][0])
print(
    t.loc[[i - 1, i, i + 1], ['Time', 'M_int', 'R_int', 'H2O_kg_liquid', 'Phi_global']].to_string(
        float_format=lambda v: f'{v:.6g}'
    )
)
```

On our run this printed:

```text
Dissolved volatiles in the structure: 0.06 off the booked mass at a melt share of 1.0000 (0.9433 expected)
Dissolved volatiles in the structure: 3.4e-08 off the booked mass at a melt share of 1.0000 (1.0000 expected)
Dissolved volatiles in the structure: 2.6e-07 off the booked mass at a melt share of 1.0000 (1.0000 expected)
Dissolved volatiles in the structure: 0.0082 off the booked mass at a melt share of 0.9320 (0.9398 expected)
structure after the impact, solve 1: temperature differs from the re-melted planet by 0.0099 in the mantle (mean) and 0.0019 in the core
Dissolved volatiles in the structure: 4.1e-05 off the booked mass at a melt share of 0.9378 (0.9378 expected)
structure after the impact, solve 2: temperature differs from the re-melted planet by 0.00099 in the mantle (mean) and 0.00012 in the core
Dissolved volatiles in the structure: 0.0011 off the booked mass at a melt share of 0.9370 (0.9381 expected)
Dissolved volatiles in the structure: 0.0015 off the booked mass at a melt share of 0.9367 (0.9381 expected)
Dissolved volatiles in the structure: 0.001 off the booked mass at a melt share of 0.9367 (0.9376 expected)
Dissolved volatiles in the structure: 0.0019 off the booked mass at a melt share of 0.9341 (0.9359 expected)
      Time       M_int       R_int  H2O_kg_liquid  Phi_global
24 988.036   5.958e+24 6.72559e+06    3.47505e+22    0.944734
25    1000 6.55451e+24 6.92695e+06    3.49256e+22    0.938994
26 1010.01 6.55001e+24 6.92695e+06    3.49234e+22    0.939328
```

The first 3 lines belong to the impact itself, whose solves take a fully molten mantle.
Before a solve, PROTEUS estimates the molten share of the mantle.
Where it hands a temperature to the solve, the estimate comes from this temperature and the last structure.
The first solve of the impact computes its own temperature, so the estimate is the melt fraction of the planet just before the impact: 0.9433.
The solve had a molten share of 1, so its mantle held 1/0.9433 = 1.06 times the booked mass, and the limit is 1 %.
PROTEUS then solved again with the molten share of that solve, and the difference is only a rounding error.
All later solves, with the temperature of the re-melted mantle, agree within 1 % at once: the 2 after the impact and the 4 updates while the planet cools.

The planet of this step has another mass of volatiles and another outgassing module than that of Step 7, so do not read the difference between the 2 radii as the effect of the water alone.

## Summary

- Set `accretion.remelt = "computed"` and give each impact an `f_melt` between 0 and 1, or use `"full"` for a whole-mantle re-melt.
- On the impact row, `f_remelt` gives the melt fraction applied and, on Aragog, `step_dE_impact_J` the heat the re-melt added (0 on the dummy interior).
- A partial re-melt can lower `Phi_global` when the re-melted top was already molten; read the temperature and the heat as well.
- Accretion runs need the Aragog or the dummy interior, and a structure module other than SPIDER.
- With the Zalmoxis structure and Aragog, the radius after an impact is that of the re-melted mantle.
- With `dry_mantle = false`, the solved mantle holds the booked mass of the dissolved volatiles within 1 %, also after an impact.

The validation cases are on the pages [partial giant-impact re-melt](../Validation/interior_energetics/remelt.md) and [structure after a giant impact](../Validation/interior_energetics/impact_structure.md).

## Next steps

- Start from a mantle that is partly solid at the impact, for example a lower `tsurf_init`, and compare `Phi_global` at the impact row with and without the re-melt.
- Run an accretion case with the Morrigan module, which reports $f$ for each merger, instead of a timeline file.
- Use `planet.temperature_mode = "liquidus_super"`, so that the re-melted cells are fully molten for any mantle.
