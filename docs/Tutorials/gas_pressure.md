# A mantle that feels the new gas at once

This tutorial shows what the gas of a magma ocean does to the temperature of the ground.
You run the same planet twice: once with a mantle that keeps its pressures between 2 structure solves, and once with a mantle that follows the gas.
Then you read the ground temperature and the cooling time of both runs, and check the temperature change with the output table.

A magma ocean releases gas while it freezes, because the crystals hold much less gas than the melt.
The gas lies on the mantle and presses it, and pressed rock gets hotter.
[The gas between 2 structure solves](../Explanations/model.md#the-gas-between-2-structure-solves) explains the rule.

## Prerequisites

- PROTEUS installed with `bash install.sh` (see the [installation guide](../How-to/installation.md)), with the Aragog interior and the Zalmoxis structure, and its environment active (`conda activate proteus`).
- `FWL_DATA` set, and the interior data on disk: the equation of state (EOS) tables and the melting curves. Both runs below use `--offline`, which downloads nothing, so get the data first with `proteus get interiordata --config-path input/tutorials/tutorial_gas_pressure.toml`.
- `tomlkit` and `pandas`; both come with `pip install -e ".[develop]"`.

Run the commands from the PROTEUS folder. Run the Python blocks in one Python session, in the order of the steps.
The 2 runs took 10 and 16 minutes on 1 core of a workstation.

## Step 1: the configuration

The configuration is `input/tutorials/tutorial_gas_pressure.toml`.
An Earth-mass planet with 100 Earth oceans of water starts fully molten.
Zalmoxis solves the structure, Aragog evolves the interior, and CALLIOPE computes the gas. The star, orbit, atmosphere and escape are dummy modules, and no gas escapes.
The run stops at 40 % melt.

```toml
[interior_struct.zalmoxis]
update_interval = 1.0e9          # [yr]; longer than the run, so other changes start the solves
update_dphi_abs = 0.10           # change of the melt fraction that starts a structure solve
update_dtmagma_frac = 0.9        # so large that the ground temperature starts no solve
gas_pressure    = "last_solve"   # the tutorial also runs "follow"
```

A change of the melt fraction by 0.10 starts a structure solve. The default is 0.05, and by default a change of the ground temperature by 5 % starts one too.
A change of the dissolved water by 5 % also starts a solve (`update_dw_comp_abs`). In both runs the melt fraction starts the first 4 solves, and the dissolved water the last 2.
Few solves and much water make the effect easy to see: the gas grows from 2,400 to 8,000 bar, by up to 1,100 bar between 2 solves.

## Step 2: run the planet with the pressures of the last solve

```console
proteus start --offline -c input/tutorials/tutorial_gas_pressure.toml
```

The output goes to `output/tutorial_gas_pressure/`.

## Step 3: run the same planet with pressures that follow the gas

The block writes a copy of the configuration with the other setting and its own output folder:

```python
import tomlkit

cfg = tomlkit.parse(open('input/tutorials/tutorial_gas_pressure.toml').read())
cfg['params']['out']['path'] = 'tutorial_gas_pressure_follow'
cfg['interior_struct']['zalmoxis']['gas_pressure'] = 'follow'
open('input/tutorials/tutorial_gas_pressure_follow.toml', 'w').write(tomlkit.dumps(cfg))
```

```console
proteus start --offline -c input/tutorials/tutorial_gas_pressure_follow.toml
```

## Step 4: compare the temperatures of the ground

How much hotter is the ground when the mantle follows the gas?
The ground is the top of the mantle, and its temperature is the column `T_magma`.
The block takes the temperatures of both runs at the same time and subtracts them.
For each structure solve of the first run it prints the gas that came out since the solve before, the largest difference in that time, and the difference 2 rows after the solve.

```python
import numpy as np
import pandas as pd

names = ('tutorial_gas_pressure', 'tutorial_gas_pressure_follow')
last, follow = (pd.read_csv(f'output/{n}/runtime_helpfile.csv', sep=r'\s+') for n in names)
warmer = np.interp(last['Time'], follow['Time'], follow['T_magma']) - last['T_magma']

print(f'{"t [yr]":>8} {"melt":>6} {"new gas [bar]":>14} {"largest [K]":>12} {"after [K]":>10}')
with open(f'output/{names[0]}/data/0p000_zalmoxis.dat') as file:
    used = float(file.readlines()[-1].split('=')[1]) / 1e5  # the gas of the first solve [bar]
start = 0
for i in last.index[last['R_int'].diff().fillna(0) != 0]:  # the rows with a structure solve
    gas = last['P_surf'][i - 1]  # the solve takes the gas of the row before
    print(
        f'{last["Time"][i]:8.0f} {last["Phi_global"][i]:6.3f} {gas - used:14.0f} '
        f'{warmer[start : i + 1].max():12.1f} {warmer[i + 2]:10.1f}'
    )
    start, used = i + 2, gas
```

```text
  t [yr]   melt  new gas [bar]  largest [K]  after [K]
   55454  0.898            366          0.9        0.2
   94336  0.795            564          1.2       -0.1
  150018  0.693            735          1.2       -0.0
  231582  0.588           1019          1.5       -0.4
  315704  0.512           1006          6.1        0.7
  413239  0.439           1093          8.3        1.0
```

Between 2 solves the ground of the run with `"follow"` gets hotter than that of the other run, because its rock feels the new gas.
At each solve the other mantle takes the same gas in 1 step, and the difference falls back to about 1 K or less.
The ground can still cool in that step, because it also loses heat. In the first run it cools in 4 of the 6 steps after a solve.

Why is the difference so much larger at the last 2 solves, with about the same new gas?
At first the ground is fully molten. In the tables of this run it then warms by 3 to 4 K when the pressure rises by 1000 bar at the same entropy. The difference stays below that, because the hotter ground also loses heat faster.

At the end the ground starts to freeze. Rock with some crystals stays close to the temperature at which it freezes, and this temperature rises by 12 K per 1000 bar. The rock therefore warms more, by 5.7 K per 1000 bar with 7 % of crystals.
This gives about 6 of the 8.3 K before the last solve. The rest comes from the entropy of the uppermost cell (`entropy_s` in the files `data/*_int.nc`), which is then higher by 4 J/kg/K in the run with `"follow"`.

## Step 5: compare the cooling times

A hotter ground radiates more heat. Does the planet then freeze earlier?
This block reads the time at which each run reaches a melt fraction:

```python
def time_to(run, melt):
    """Time [yr] when the melt fraction falls below ``melt``, on a line between 2 rows."""
    i = (run['Phi_global'] < melt).idxmax()
    return np.interp(-melt, -run['Phi_global'][[i - 1, i]], run['Time'][[i - 1, i]])


print(f'{"melt":>5} {"last_solve [yr]":>16} {"follow [yr]":>12} {"difference":>11}')
for melt in (0.9, 0.8, 0.7, 0.6, 0.5, 0.4):
    t1, t2 = time_to(last, melt), time_to(follow, melt)
    print(f'{melt:5.1f} {t1:16.0f} {t2:12.0f} {100 * (t2 / t1 - 1):9.2f} %')
```

```text
 melt  last_solve [yr]  follow [yr]  difference
  0.9            54747        54694     -0.10 %
  0.8            91961        91761     -0.22 %
  0.7           145082       144646     -0.30 %
  0.6           220746       219715     -0.47 %
  0.5           327989       327339     -0.20 %
  0.4           467492       464583     -0.62 %
```

The planet with `"follow"` freezes earlier, here by up to 0.6 %.
The simple atmosphere of this tutorial radiates a fixed part of the heat of the ground. With a computed atmosphere the numbers are others.

## Where to go next

- [The gas between 2 structure solves](../Explanations/model.md#the-gas-between-2-structure-solves): the formula and its limits.
- [Pressure of the gas on the mantle](../Validation/interior_struct/gas_pressure.md): the checks against new structure solves and a coupled run.
- [The core temperature of the structure solve](core_table.md): what the structure solve does with the core.
