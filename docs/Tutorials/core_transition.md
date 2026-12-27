# Follow the freezing of the mantle on the core

This tutorial shows how to follow the time in which the lowest part of the mantle freezes.
You will run the same planet with extra rows in this time, without them, and with short time steps.
Then you read the state of the mantle base from the output and find the time at which it reaches a melt fraction of your choice.

While the lowest mantle cell is molten, the mantle and the liquid core can exchange heat and elements.
When it freezes, this exchange becomes slow.
A long time step can jump over this change, so PROTEUS adds a row each time the lowest cell has lost another 1/32 of its melt.
The setting is `interior_energetics.aragog.cmb_transition_levels`, and it is on by default.
[Rows while the base of the mantle freezes](../Explanations/coupling_loop.md#rows-while-the-base-of-the-mantle-freezes) explains how it works.

## Prerequisites

- PROTEUS installed with `bash install.sh` (see the [installation guide](../How-to/installation.md)), with the Aragog interior, and its environment active (`conda activate proteus`).
- `FWL_DATA` set (Step 2 downloads the interior data).
- `tomlkit` for Step 1; it comes with `pip install -e ".[develop]"`.

Run the Python blocks from the PROTEUS folder in one Python session, in the order of the steps.
Run the commands of Step 2 in a second terminal, with the same environment and from the PROTEUS folder.

## Step 1: write the configurations

The 3 configurations start from `input/dummy.toml` and change the interior to Aragog, which divides the mantle into cells.
The planet has 0.7 Earth masses and starts fully molten.
The time step is fixed (`params.dt.method = "maximum"`):

- `levels` has steps of 1000 yr, which is long on purpose, and keeps the default of 32 melt levels.
- `none` has the same steps and 0 melt levels.
- `short` has steps of 50 yr and 0 melt levels. It is the reference and ends at 4000 yr.

The equation-of-state table is small (`lookup_nP`, `lookup_nS`) to keep the runs short.

```python
import copy
import os
import tomllib

import tomlkit

out = os.path.abspath(os.path.join('output', 'tutorial_core_transition'))
os.makedirs(out, exist_ok=True)
with open(os.path.join('input', 'dummy.toml'), 'rb') as file:
    base = tomllib.load(file)


def write_config(name, step, end, **aragog):
    """Write <out>/<name>.toml with Aragog: time step and end time [yr], Aragog settings."""
    cfg = copy.deepcopy(base)
    cfg['params']['out'].update(path=os.path.join(out, name), write_mod=1, plot_mod=0)
    cfg['params']['out']['archive_mod'] = 'none'
    cfg['params']['stop']['time']['maximum'] = end
    cfg['params']['stop']['solid']['enabled'] = False
    cfg['params']['dt'].update(method='maximum', maximum=step)
    cfg['planet'].update(mass_tot=0.7, temperature_mode='isothermal', tsurf_init=4000.0)
    cfg['interior_struct']['melting_dir'] = 'Monteux-600'
    cfg['interior_struct'].setdefault('zalmoxis', {}).update(lookup_nP=150, lookup_nS=60)
    cfg['interior_energetics'].update(module='aragog', heat_tidal=False)
    cfg['interior_energetics'].setdefault('aragog', {}).update(aragog)
    with open(os.path.join(out, f'{name}.toml'), 'w') as file:
        file.write(tomlkit.dumps(cfg))


write_config('levels', 1000.0, 1.0e4)
write_config('none', 1000.0, 1.0e4, cmb_transition_levels=0)
write_config('short', 50.0, 4000.0, cmb_transition_levels=0)
print(sorted(name for name in os.listdir(out) if name.endswith('.toml')))
```

On our run this printed:

```text
['levels.toml', 'none.toml', 'short.toml']
```

## Step 2: run the planet

Download the interior data once, then run the 3 configurations.
Each run takes less than a minute on a workstation.

```console
proteus get interiordata --config-path output/tutorial_core_transition/levels.toml
proteus start --offline -c output/tutorial_core_transition/levels.toml
proteus start --offline -c output/tutorial_core_transition/none.toml
proteus start --offline -c output/tutorial_core_transition/short.toml
```

The runs warn that an isothermal initial condition is not guaranteed to be fully molten.
Here it is: the melt fraction of the mantle, `Phi_global`, is 1 on the first row.

## Step 3: compare the rows

Each time step is one row of `runtime_helpfile.csv`.
These columns describe the base of the mantle:

| Column | Meaning | Unit |
|---|---|---|
| `phi_cmb` | melt fraction of the lowest mantle cell | 1 |
| `T_cmb_liquidus`, `T_cmb_solidus` | temperatures at which the mantle material starts to freeze and is fully frozen at the core-mantle boundary | K |
| `cmb_bed_thickness` | thickness of the layer above the core in which every cell has less melt than `interior_energetics.rfront_loc` (default 0.4) | m |
| `F_cmb` | heat flux from the core into the mantle, the mean since the row before | W/m$^2$ |
| `cmb_cut_step_end` | on a row at a melt level, the time at which the cut step was to end; 0 on every other row | yr |

```python
import pandas as pd

tables = {
    name: pd.read_csv(os.path.join(out, name, 'runtime_helpfile.csv'), sep=r'\s+')
    for name in ('levels', 'none', 'short')
}
cols = ['Time', 'phi_cmb', 'F_cmb', 'cmb_bed_thickness', 'cmb_cut_step_end']
for name in ('levels', 'none'):
    table = tables[name]
    freezing = table[(table['Time'] > 200.0) & (table['Time'] < 2500.0)]
    print(f'--- {name}: {len(table)} rows')
    print(freezing[cols].to_string(index=False, float_format=lambda v: f'{v:.5g}'))
```

On our run this printed:

```text
--- levels: 40 rows
  Time  phi_cmb      F_cmb  cmb_bed_thickness  cmb_cut_step_end
   202        1 3.5269e+05                  0                 0
 564.5        1 3.0865e+05                  0              1202
707.23  0.96875      44840                  0              1202
 845.8   0.9375      46343                  0              1202
989.61  0.90625      44571                  0              1202
1143.8    0.875      41576                  0              1202
  1202  0.86439      37392                  0                 0
1317.6  0.84375      36621                  0              2202
1503.4   0.8125      34494                  0              2202
1709.3  0.78125      31123                  0              2202
1937.8     0.75      28055                  0              2202
2192.1  0.71875      25204                  0              2202
  2202  0.71768      22336                  0                 0
2477.4   0.6875      22477                  0              3202
--- none: 17 rows
 Time  phi_cmb      F_cmb  cmb_bed_thickness  cmb_cut_step_end
  202        1 3.5269e+05                  0                 0
 1202  0.70331 1.7274e+05                  0                 0
 2202  0.59703      21800                  0                 0
```

In the run `none` one step takes the lowest cell from fully molten to a melt fraction of 0.70.
The flux on its row at 1202 yr is a mean over the molten and the freezing part of this step, so it describes neither.
The run `levels` has rows at the melt fractions 1, 31/32, 30/32 and so on; the last column marks them.
The rows at 1202 yr and 2202 yr, with 0 in the last column, are the ends of the ordinary steps.
Only the levels add rows, and the ordinary steps end at the same times in both runs.
`cmb_bed_thickness` is still 0, because the lowest cell has more melt than 0.4.

## Step 4: plot the change of the heat flux

```python
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
runs = (('levels', '32 levels', 'o-'), ('none', 'no levels', 's--'), ('short', '50 yr steps', '-'))
for name, label, style in runs:
    table = tables[name][tables[name]['Time'] > 200.0]
    axes[0].plot(table['Time'], table['phi_cmb'], style, label=label)
    axes[1].plot(table['phi_cmb'], table['F_cmb'], style, label=label)
axes[0].set_xlabel('Time [yr]')
axes[0].set_ylabel('melt fraction of the lowest cell')
axes[1].set_xlabel('melt fraction of the lowest cell')
axes[1].set_ylabel('heat flux out of the core [W/m$^2$]')
axes[1].set_yscale('log')
axes[1].invert_xaxis()
axes[0].legend()
fig.tight_layout()
fig.savefig(os.path.join(out, 'core_transition.png'))
```

The block draws the plot into `output/tutorial_core_transition/core_transition.png`; the page does not show it.
The left panel shows the melt fraction of the lowest cell against time, and the right panel the heat flux out of the core while this melt fraction falls.
With levels the heat flux falls from $3.1 \times 10^5$ to $4.5 \times 10^4\ \mathrm{W\,m^{-2}}$ while the lowest cell goes from its liquidus to a melt fraction of 0.97.
The run with short steps has the same fall at the same place.
In this run the core cools together with the lowest cell (`core_bc = "energy_balance"`), and the latent heat of the freezing rock slows this cooling as soon as the cell starts to freeze.
The run without levels shows this fall only between the melt fractions 0.70 and 0.60.

## Step 5: find the time of a melt fraction

PROTEUS sets no time at which the mantle closes off the core, because we know no source that gives the melt fraction for it.
Choose a criterion for your question and apply it to `phi_cmb`.
This function gives the first time at which the lowest cell has a given melt fraction, with a straight line between 2 rows:

```python
def time_of_melt_fraction(table, phi):
    """First time [yr] at which the lowest cell falls to the melt fraction phi; None if never."""
    below = table.index[table['phi_cmb'] <= phi]
    if len(below) == 0 or below[0] == table.index[0]:
        return None
    a, b = table.loc[below[0] - 1], table.loc[below[0]]
    share = (a['phi_cmb'] - phi) / (a['phi_cmb'] - b['phi_cmb'])
    return a['Time'] + share * (b['Time'] - a['Time'])


for phi in (0.9, 0.8, 0.7):
    times = [f'{name} {time_of_melt_fraction(tables[name], phi):.0f} yr' for name in tables]
    print(f'melt fraction {phi}:', ', '.join(times))
```

On our run this printed:

```text
melt fraction 0.9: levels 1020 yr, none 539 yr, short 1094 yr
melt fraction 0.8: levels 1586 yr, none 876 yr, short 1669 yr
melt fraction 0.7: levels 2363 yr, none 1233 yr, short 2477 yr
```

With levels the times are 5 to 7 % earlier than with short steps, and without levels 48 to 51 % earlier.
The atmosphere is solved again at each level, so the heat loss at the surface follows the cooling more closely than in the run without levels.
The part of the error that stays comes mainly from the step before the first level: it keeps the surface flux of 202 yr until the lowest cell reaches its liquidus at 564.5 yr.

**Known limit.** The levels add rows, but they do not replace time steps that are short enough for the cooling of the surface.
The default step control (`params.dt.method = "adaptive"`) shortens the step when the surface flux changes fast.

## Step 6: change the number of rows

- `cmb_transition_levels = 64` gives twice as many rows in the same time. The largest value is 200.
- `cmb_transition_levels = 0` gives no extra rows.
- Each extra row needs a solve of every module, so a run with an expensive atmosphere takes longer. A planet that freezes once from the liquidus to the solidus at its base has about $n + 1$ extra rows.

## Next steps

- Read the state of the whole mantle at a level from its snapshot file in the `data` folder of the run: each row at a level has one, for any `params.out.write_mod`.
- Use the core model of [Core evolution](../How-to/usage_core_evolution.md), in which the temperature of the core changes with the heat that leaves it.
