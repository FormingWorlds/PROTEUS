# Giant impacts with a partial re-melt

This tutorial shows how a giant impact re-melts part of the mantle in a PROTEUS run.
You will write an impact timeline with a melt fraction and run the same planet with a full, a partial and no re-melt.
Then you read what the impact does to the mantle temperature, the liquid fraction of the mantle and the energy budget.

The **melt fraction** $f$ of the impact sets the share of the mantle mass that receives heat. Some of this mass can already be liquid.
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
Keep the session open during Step 3. Steps 4 to 6 use `t_impact` from Step 1.
Step 4 also uses `out` and `runs`, and Step 6 uses `write_config`. Steps 5 and 6 read `tables` from Step 4.
Run the commands of Step 3 in a second terminal, with the same environment and from the PROTEUS folder.
Our 4 runs took 23 minutes on a single core with the initial pressure and entropy tables in the cache (Step 3).
Allow extra time on the first run with an empty cache.

## Step 1: write an impact timeline with a melt fraction

The `timeline` accretion module reads its impacts from a file with one row per impact.
At 4100 yr an impactor of 0.1 Earth masses hits a planet of 1 Earth mass.
The partial re-melt targets the outer 30 % of the mantle by mass ($f = 0.3$).
We choose 4100 yr because some of this rock has frozen by then, so the 3 choices give different liquid fractions (Step 5).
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

t_impact = 4100.0  # yr
header = (
    'time,M_target_before,M_impactor,M_merged_after,v_impact,v_esc,impact_parameter,'
    'R_target_before,R_impactor,rho_target,rho_impactor,a_before,a_after,e_before,'
    'e_after,id_target,id_impactor,f_melt'
)
impact = (
    f'{t_impact},5.972e+24,5.972e+23,6.569200000000001e+24,11493.277490259983,'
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
impact 0 at t = 4.1000e+03 yr: f_melt must be finite and in [0, 1], got nan
```

## Step 2: write the configurations

The configurations start from `input/dummy.toml` and change the interior to Aragog ([model description](../Explanations/model.md)).
The block writes 4 configuration files:

| File | `accretion.remelt` | $f$ applied | Interior |
|---|---|---|---|
| `full.toml` | `"full"` | 1 | Aragog |
| `f03.toml` | `"computed"` | 0.3 | Aragog |
| `f00.toml` | `"computed"` | 0 | Aragog |
| `dummy_f03.toml` | `"computed"` | 0.3 | dummy |

The `full` run reads the $f = 0.3$ timeline but ignores its `f_melt` value.

**The mantle at the start.** Aragog divides the mantle into cells, thin spherical shells, each with its own entropy.
The `dummy` interior, used in the fourth run, is a fast stand-in with one mantle temperature and no cells.
On Aragog, `planet.temperature_mode = "isothermal"` with `tsurf_init = 4000` sets a nearly uniform entropy, not one temperature.
With one entropy, the temperature rises with depth by compression.
Each run writes its state at every time step as one row of the output table `runtime_helpfile.csv`.
Its first row in our run has `T_magma`, the temperature at the top of the mantle, at 4000 K, and `T_cmb`, the temperature at the core-mantle boundary, at 7088 K.
Its column `Phi_global`, the liquid fraction of the mantle (Step 4), is 1: the mantle starts fully molten.

**The length of the run.** Each run stops at 4600 yr, 500 yr after the impact; the stop at solidification is off, so none ends earlier.
`params.dt.minimum` and `params.dt.maximum` (10 and 100 yr here) set the scale of the time step. A step can be longer than 100 yr, because PROTEUS adds the model time multiplied by `params.dt.maximum_rel` to the maximum.

**The structure and the tables.** The structure module stays `dummy` (`interior_struct.module`, set in `input/dummy.toml`); it gives the planet radius and the core size from scaling laws.
PALEOS is the set of equation-of-state (EOS) tables of the mantle material.
Even with a dummy structure, Aragog uses `interior_struct.zalmoxis.mantle_eos`. We keep its default, `"PALEOS:MgSiO3"`.
Here `lookup_nP` and `lookup_nS` give Aragog a grid of 150 pressures and 60 entropies to keep the runs short.
The solid table gets [more entropy points](../Reference/config/interior.md#zalmoxis-interior_structzalmoxis) below 300 K.

**The melting curves.** With the `dummy` structure, the configuration check requires `interior_struct.melting_dir` for Aragog.
The block therefore sets `melting_dir = "Monteux-600"`.
PROTEUS passes the paths of the solidus and liquidus files in this folder to Aragog but warns that the choice of folder does not change the solution.
For this mantle composition, PROTEUS calls the Zalmoxis table generator to build the PALEOS tables.
Aragog uses the melting curves from those tables.

**The mesh.** Aragog runs on the uniform mesh here (`interior_energetics.aragog.cmb_cell_thickness = 0`), not on the default mesh with its 3000 m cell at the core-mantle boundary; [Next steps](#next-steps) compares the two.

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
    cfg['params']['stop']['time']['maximum'] = t_impact + 500.0
    cfg['params']['stop']['solid']['enabled'] = False
    cfg['params']['dt'].update(minimum=10.0, maximum=100.0)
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

In the second terminal, download the interior data once.
This command reads `f03.toml` from Step 2.

```console
proteus get interiordata --config-path output/tutorial_remelt/f03.toml
```

Set a shared folder for the pressure and entropy tables and run the 4 configurations in sequence.
With an empty cache, `f00` builds the tables for the initial planet and for the larger planet after the impact.
Each run writes its output table `runtime_helpfile.csv` (the helpfile) into its output folder, and the last command shows how each run ended.

```console
export PROTEUS_PS_CACHE_DIR="$PWD/output/tutorial_remelt/tables"
proteus start --offline -c output/tutorial_remelt/f00.toml
proteus start --offline -c output/tutorial_remelt/f03.toml
proteus start --offline -c output/tutorial_remelt/full.toml
proteus start --offline -c output/tutorial_remelt/dummy_f03.toml
cat output/tutorial_remelt/*/status
```

Our 4 runs took 23 minutes in total on 1 core of a Linux cluster, including startup.
The full re-melt took 7 minutes, the partial re-melt 6 minutes, the run without re-melt 7 minutes and the dummy run 3 minutes.
This total excludes a separate run that built the initial pressure and entropy tables. All 3 Aragog runs reused them.
With the empty folder above, your first run must build them.
We ran `f00` first to build the tables for the larger planet. Both `full` and `f03` reused those tables.
Allow more time if each run builds its own tables.

Each Aragog run warns that an isothermal initial condition is not guaranteed to be fully molten.
Only `planet.temperature_mode = "liquidus_super"` starts above the liquidus, the temperature above which the mantle is fully molten, for any mantle.
Here the mantle starts fully molten (liquid fraction `Phi_global` 1, defined in Step 4) and crystallises before the impact (0.704 at 4083 yr).
On our run all 4 ended with the status `Completed (target time)`, as the last command shows.

## Step 4: read the impact row

The impact row is the row at `Time` = 4100 yr.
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
    tables[name] = pd.read_csv(os.path.join(out, name, 'runtime_helpfile.csv'), sep='\t')
for name in ('full', 'f03', 'f00'):
    t = tables[name]
    i = int(t.index[t['Time'] == t_impact][0])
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
0        0         0           1     4000 7088.38                 0
61 4082.72         0    0.704191  2314.84 5502.94                 0
62    4100         1           1  4000.01 7012.53       1.72426e+31
63 4113.82         0           1   3999.3 7046.97                 0
76    4600         0           1  3625.12 6404.53                 0
--- f03
      Time  f_remelt  Phi_global  T_magma   T_cmb  step_dE_impact_J
0        0         0           1     4000 7088.38                 0
61 4082.72         0    0.704191  2314.84 5502.94                 0
62    4100       0.3     0.75661  4000.01 5500.76       4.66157e+30
63 4113.82         0    0.754758   3941.2 5560.64                 0
97    4600         0    0.744645  2854.11 5600.33                 0
--- f00
      Time  f_remelt  Phi_global  T_magma   T_cmb  step_dE_impact_J
0        0         0           1     4000 7088.38                 0
61 4082.72         0    0.704191  2314.84 5502.94                 0
62    4100         0    0.703214  2312.46 5500.76                 0
63 4127.65         0    0.697589  2304.56 5558.04                 0
68    4600         0     0.66863  2246.15 5565.51                 0
```

The 3 Aragog runs give the same temperatures and melt fractions up to the row before the impact.
The table compares the impact rows at 4100 yr on the uniform mesh.
We used Aragog and Zalmoxis 26.12.28. CALLIOPE 26.12.28 was installed, but these runs use dummy outgassing.

| Run | Mantle that rises to the initial condition | `Phi_global` | `T_magma` (K) | `T_cmb` (K) | Heat added (J) |
|---|---|---|---|---|---|
| `full` | all of it | 1.0000 | 4000 | 7013 | $1.72 \times 10^{31}$ |
| `f03` | outer 30 % by mass | 0.7566 | 4000 | 5501 | $4.66 \times 10^{30}$ |
| `f00` | none | 0.7032 | 2312 | 5501 | 0 |

### What the impact changes

`T_cmb` is the same in the $f = 0.3$ and $f = 0$ runs, because the deeper mantle keeps its entropy.
In the next step, `T_cmb` rises by 60 K over 13.8 yr with $f = 0.3$ and by 57 K over 27.6 yr with $f = 0$.
The impact row uses the mantle mesh from before the impact.
In the next step Aragog transfers the entropy profile to the mesh of the larger planet.
The higher pressure at depth can raise the temperature even at fixed entropy.
These runs do not separate that effect from heat transport.
The partial re-melt targets 30 % of the mantle mass before the impact and adds 27 % of the heat of the full re-melt.
The 2 shares differ because a kilogram near the surface and a kilogram deeper down do not take the same heat. The cell-by-cell check gives the numbers.

### Plot the three runs

![Temperature at the top of the mantle and liquid fraction of the mantle for three re-melt fractions](../assets/tutorials/remelt_runs.avif#only-light){ width="100%" }
![Temperature at the top of the mantle and liquid fraction of the mantle for three re-melt fractions](../assets/tutorials/remelt_runs_dark.avif#only-dark){ width="100%" }

**How to read the plot.** Both panels show time (yr) on the horizontal axis. Panel (a) shows the temperature at the top of the mantle, `T_magma` (K). Panel (b) shows the liquid mass fraction of the mantle.
The solid, dashed and dash-dotted lines show full, partial and no re-melt, respectively.
The curves coincide until the impact at 4100 yr (dotted line).
In panel (a), the temperature at the top of the mantle returns to 4000 K for both the full and the partial re-melt.
Only the full re-melt makes the whole mantle liquid.
Without re-melt, the planet continues to cool.

To draw both versions of this figure from your runs, use the second terminal from Step 3.
The command needs the `develop` extra and a version of Pillow with AVIF support.
It writes `remelt_runs.avif` and `remelt_runs_dark.avif` in `output/docs/assets/tutorials/`.

```console
python tools/make_docs_figures.py --runs output --only remelt_runs --out output
```

??? info "Cell-by-cell check of the heat (outside this tutorial)"
    A separate check of this case recomputed the heat of each cell from its mass and from its entropy before and after the re-melt; its script is not part of PROTEUS. The sum over the cells agrees with `step_dE_impact_J`.
    With $f = 0.3$, PROTEUS restores the initial entropy in the 16 outermost of 79 cells. In the next cell it applies 5.93 % of the full entropy increase.
    The heat of a cell is its mass times the integral of the temperature over the rise in entropy. The table gives this heat for the full re-melt:

    | Part of the mantle | Share of the mass | Share of the heat | Heat (MJ/kg) | Rise in entropy (J/kg/K) | Mean temperature along the path (K) |
    |---|---|---|---|---|---|
    | 16 outermost cells | 29.9 % | 27.0 % | 4.06 | 1126 | 3604 |
    | Deeper mantle | 70.1 % | 73.0 % | 4.69 | 923 | 5082 |

## Step 5: how much solid turns to liquid?

Compare `Phi_global` on the impact row of the runs with $f = 0.3$ and $f = 0$.

```python
phi = {
    name: float(tables[name].loc[tables[name]['Time'] == t_impact, 'Phi_global'].iloc[0])
    for name in ('f03', 'f00')
}
print(f'Phi_global at the impact: f = 0.3 {phi["f03"]:.6f}, f = 0 {phi["f00"]:.6f}')
```

On our run this printed:

```text
Phi_global at the impact: f = 0.3 0.756610, f = 0 0.703214
```

At 4100 yr the partial re-melt raises `Phi_global` by 0.0534 relative to the run without re-melt.
This is the fraction of the mantle mass that changes from solid to liquid.
Just before the impact, the outer 30 % of the mantle mass was 82 % molten. The solid in this layer accounted for 0.0530 of the whole mantle mass.
After the impact the outermost 16 cells are fully liquid. The next cell straddles the 30 % mass boundary.
The code raises the entropy throughout that cell, so the increase in liquid mass differs slightly from the solid mass in the outer 30 %.
By 4600 yr the planet with the partial re-melt is still more molten: `Phi_global` is 0.745 against 0.669 (Step 4).

**An early impact can leave `Phi_global` unchanged.**
We ran the same planet with the impact at 1000 yr, when the mantle was still 98.8 % molten.
On the impact row, `Phi_global` was 0.987728 with $f = 0.3$ and also with $f = 0$.
At that time the outer 30 % of the mantle was already fully molten, and all the solid was deeper.
Each cell counts in `Phi_global` with its mass in the structure model. A re-melt does not change this mass, so hotter liquid leaves `Phi_global` as it is.
On the impact row, `T_magma` was 3293 K without re-melt and 4000 K with partial re-melt.
The partial re-melt added $2.2 \times 10^{30}$ J to liquid rock.
So do not take an unchanged `Phi_global` as a sign that the re-melt failed. Read `f_remelt`, `T_magma` and `step_dE_impact_J` as well.

## Step 6: other interiors

The dummy interior has one mantle temperature and no cells.
At an impact it moves that temperature the share $f$ of the way from its value just before the impact to the initial temperature `planet.tsurf_init`, so two impacts compound.
The dummy run keeps the default `tsurf_init` of 4000 K, because Step 2 changes the temperature settings only for Aragog.
The rule never cools the mantle: a mantle hotter than `tsurf_init` keeps its temperature.
The scalar interiors book no re-melt heat, so `step_dE_impact_J` is 0 on the impact row of the dummy run.
The row before the impact in the dummy run is at 3972.8 yr.
The mantle evolves further until the impact at 4100 yr, so the table does not show the value that the rule starts from.

```python
t = tables['dummy_f03']
i = int(t.index[t['Time'] == t_impact][0])
print(
    t.loc[[i - 1, i, i + 1], ['Time', 'f_remelt', 'T_magma', 'Phi_global']].to_string(
        float_format=lambda v: f'{v:.6g}'
    )
)
```

On our run this printed:

```text
      Time  f_remelt  T_magma  Phi_global
46 3972.83         0  2717.99           1
47    4100       0.3  3088.97           1
48 4201.73         0  3064.03           1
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

## Summary

- Set `accretion.remelt = "computed"` and give each impact an `f_melt` between 0 and 1, or use `"full"` for a whole-mantle re-melt.
- On the impact row, `f_remelt` gives the melt fraction applied and, on Aragog, `step_dE_impact_J` the heat the re-melt added (0 on the dummy interior).
- A partial re-melt raises `Phi_global` only by the solid that it finds in the outer mantle. Where this part is already molten, the impact shows in `T_magma` and `step_dE_impact_J`.
- Accretion runs need the Aragog or the dummy interior, and a structure module other than SPIDER.

The validation cases of the rule are on the [re-melt validation page](../Validation/interior_energetics/remelt.md).

## Next steps

- Compare the uniform mesh with the default mesh, which has a 3000 m cell at the core-mantle boundary.

    In a copy of `f03.toml`, remove `cmb_cell_thickness` and replace the final `f03` in the absolute path `params.out.path` with `mesh_f03`.
    Save the copy as `output/tutorial_remelt/mesh_f03.toml` and run it as in Step 3.
    This keeps the uniform mesh results for Steps 4 to 6.

    At 4600 yr the default mesh gave `Phi_global` 0.747 (0.745 on the uniform mesh) and a `T_cmb` that is 9 K higher.

- Move the impact to 1000 yr: set `t_impact = 1000.0` in Step 1 and repeat Steps 1 to 5. The $f = 0.3$ and $f = 0$ runs then give the same `Phi_global` on the impact row (Step 5).
- Run an accretion case with the Morrigan module, which reports $f$ for each merger, instead of a timeline file.
- Use `planet.temperature_mode = "liquidus_super"`, so that the re-melted cells are fully molten for any mantle.
