# The interior grid between two structure updates

This tutorial shows what `slide_between_updates` does to a planet that freezes.
You run the same planet 3 times: with an interior grid that moves between the structure updates, with a grid that stays as it is, and with a structure solve in each step as the reference.
Then you compare how the radius of the planet and the pressure and temperature at the core-mantle boundary (CMB) change from row to row.

Zalmoxis solves the structure of the planet only now and then. Between two solves the mantle freezes and contracts, and the pressure in it rises.
A grid that stays gets this change all at once, at the next solve.
A grid that moves gets it in small parts: it repeats the change of the last interval, with the melt fraction as its clock.
[The interior grid between two structure updates](../Explanations/structure_slide.md) explains the rule.

## Prerequisites

- PROTEUS installed with `bash install.sh` (see the [installation guide](../How-to/installation.md)), with the Aragog interior and the Zalmoxis structure, and its environment active (`conda activate proteus`).
- `FWL_DATA` set, and the interior data on disk: the equation of state (EOS) tables and the melting curves. The runs below use `--offline`, which downloads nothing, so get the data first with `proteus get interiordata --config-path input/tutorials/tutorial_structure_slide.toml`.
- `tomlkit` and `pandas`; both come with `pip install -e ".[develop]"`.

Run the commands from the PROTEUS folder. Run the Python blocks in one Python session, in the order of the steps.
The first 2 runs took 11 minutes each on 1 core of a workstation, and the third 26 minutes.

## Step 1: the configuration

The configuration is `input/tutorials/tutorial_structure_slide.toml`.
An Earth-mass planet starts partly molten, on an adiabat with a surface temperature of 2700 K. A planet that is molten throughout would not show the effect: its melt fraction does not change, so the grid has no clock.
Zalmoxis solves the structure, Aragog evolves the interior, and CALLIOPE the outgassing; the star, orbit, atmosphere, escape and chemistry are dummy modules.
The run takes steps of at most 25 yr and stops at 1500 yr.

```toml
[interior_struct.zalmoxis]
update_interval = 300.0
slide_between_updates = true
```

`update_interval` is the time after which a new structure update is due, in yr. The configuration sets the other triggers so high that only this one starts an update. PROTEUS checks it once per time step, so an update falls at the first step that ends 300 yr or more after the last one: in this run at 322, 622, 947 and 1272 yr.

## Step 2: run the planet

```console
proteus start --offline -c input/tutorials/tutorial_structure_slide.toml
```

The output goes to `output/tutorial_structure_slide/`.

## Step 3: two runs to compare with

The block writes 2 copies of the configuration with their own output folders.
In the first one the grid stays between the updates. In the second one PROTEUS solves the structure after every step, so its grid is never old; this run is the reference.

```python
import tomlkit

for name, interval in (('held', 300.0), ('reference', 1.0)):
    cfg = tomlkit.parse(open('input/tutorials/tutorial_structure_slide.toml').read())
    cfg['params']['out']['path'] = f'tutorial_structure_slide_{name}'
    cfg['interior_struct']['zalmoxis']['slide_between_updates'] = False
    cfg['interior_struct']['zalmoxis']['update_interval'] = interval
    open(f'input/tutorials/tutorial_structure_slide_{name}.toml', 'w').write(tomlkit.dumps(cfg))
```

```console
proteus start --offline -c input/tutorials/tutorial_structure_slide_held.toml
proteus start --offline -c input/tutorials/tutorial_structure_slide_reference.toml
```

## Step 4: read the grid around a structure update

`struct_slide_q` is the position $q$ of the grid: 0 at a solve, and 1 when the melt fraction has changed again by as much as in the last interval.
`struct_ref_time` is the time of the last structure update. No update fails in these runs, so a row whose `Time` is equal to it holds a solve.
The block prints the rows around the third update.

```python
import pandas as pd

runs = {
    name: pd.read_csv(f'output/tutorial_structure_slide{name}/runtime_helpfile.csv', sep=r'\s+')
    for name in ('', '_held', '_reference')
}
for name in ('', '_held'):
    h = runs[name]
    print(f'tutorial_structure_slide{name}')
    print(f'{"t [yr]":>7} {"q":>5} {"R_int [km]":>11} {"P_cmb [GPa]":>12} {"T_cmb [K]":>10}')
    for _, row in h[h['Time'].between(880, 1000)].iterrows():
        solve = '  solve' if row['struct_ref_time'] == row['Time'] else ''
        print(
            f'{row["Time"]:7.0f} {row["struct_slide_q"]:5.2f} {row["R_int"] / 1e3:11.1f} '
            f'{row["P_cmb"] / 1e9:12.3f} {row["T_cmb"]:10.1f}{solve}'
        )
```

```text
tutorial_structure_slide
 t [yr]     q  R_int [km]  P_cmb [GPa]  T_cmb [K]
    897  0.86      6071.3       98.634     5031.0
    922  0.94      6070.9       98.660     5029.2
    947  0.00      6067.0       98.685     5027.3  solve
    972  0.07      6066.3       98.719     5025.6
    997  0.17      6065.5       98.747     5023.8
tutorial_structure_slide_held
 t [yr]     q  R_int [km]  P_cmb [GPa]  T_cmb [K]
    897  0.00      6075.0       98.333     5027.6
    922  0.00      6075.0       98.333     5025.5
    947  0.00      6067.5       98.682     5023.3  solve
    972  0.00      6067.5       98.682     5025.2
    997  0.00      6067.5       98.682     5023.1
```

With the moved grid, the CMB pressure rises by 0.025 to 0.034 GPa in each row and the CMB temperature falls by 1.7 to 1.9 K, also through the update.

With the grid that stays, the pressure does not change for 325 yr and then rises by 0.35 GPa at the solve.
The interior takes the new grid in the step after the solve, and a layer whose pressure rises gets hotter.
The heating of the whole interval therefore comes in 1 row: the CMB temperature rises by 1.9 K at 972 yr, while it falls by 2.1 to 2.2 K in the rows before and after.

## Step 5: compare with a solve in each step

The block prints the largest difference of each run from the reference and its time, for the rows between the first two updates and for all rows after the second one.

```python
import numpy as np

reference = runs['_reference'].query('Time > 0')
units = {'P_cmb': ('GPa', 1e9), 'T_cmb': ('K', 1.0), 'R_int': ('km', 1e3), 'T_surf': ('K', 1.0)}
for start, end in ((325, 620), (625, 1501)):
    title = f'{start} to {end} yr'
    print(f'{title:15}{"moved":>7}{"held":>18}')
    for key, (unit, scale) in units.items():
        line = f'{key + " [" + unit + "]":15}'
        for name in ('', '_held'):
            h = runs[name].query('@start < Time < @end')
            expected = np.interp(h['Time'], reference['Time'], reference[key])
            far = (h[key] - expected) / scale
            i = far.abs().idxmax()
            line += f'{far[i]:+7.2f} at {h["Time"][i]:4.0f} yr'
        print(line)
```

```text
325 to 620 yr    moved              held
P_cmb [GPa]      -0.23 at  597 yr  -0.32 at  597 yr
T_cmb [K]        -2.36 at  597 yr  -3.45 at  597 yr
R_int [km]       +7.50 at  597 yr  +6.53 at  597 yr
T_surf [K]       +0.55 at  597 yr  -1.16 at  597 yr
625 to 1501 yr   moved              held
P_cmb [GPa]      +0.02 at 1172 yr  -0.32 at  922 yr
T_cmb [K]        +0.33 at 1047 yr  -3.82 at  947 yr
R_int [km]       +3.58 at  922 yr  +7.69 at  922 yr
T_surf [K]       -1.17 at 1222 yr  -4.16 at 1500 yr
```

After the second update, the moved grid stays within 0.02 GPa and 0.33 K of the reference at the CMB; the grid that stays is up to 0.32 GPa and 3.8 K away.
The surface of the held run is 4.2 K too cold at the end. The top of the mantle starts to freeze at about 1400 yr, and its freezing temperature depends on the surface pressure, which the held grid still has from the last solve.

The first table shows a limit of the method. Before the second update the moved grid is little better than the one that stays: at 597 yr it is 0.23 GPa and 2.4 K away from the reference, against 0.32 GPa and 3.5 K, and its radius is 7.5 km too large, against 6.5 km.
The interval before the first update holds the start of the run, in which the planet still grew, and the grid repeats this growth until the next solve.
Do not read a result from the first 2 intervals of a run.

## Where to go next

- [The interior grid between two structure updates](../Explanations/structure_slide.md): the rule and its limits.
- [How often the structure must be solved](../Explanations/structure_slide.md#how-often-the-structure-must-be-solved): the value of `update_dw_comp_abs` for your own runs. This tutorial sets it to 0.999. With the other settings of step 1, only the time since the last solve then starts a new one.
- [Checks of the moved grid](../Validation/interior_struct/slide.md): a surface load and an even contraction with a known answer, and coupled runs of 2 planets.
- [Structure-interior coupling](../Explanations/model.md#structure-interior-coupling): the triggers of a structure update.
