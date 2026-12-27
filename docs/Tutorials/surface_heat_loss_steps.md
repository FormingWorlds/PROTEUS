# Long time steps without a swing

This tutorial shows how to take long time steps without a swing.
In a swing, the temperature jumps up and down from one output row to the next.
The heat loss inside a step decides whether a run swings.
You run the same planet twice: once with a heat loss that follows the magma temperature, and once with a heat loss that PROTEUS holds over each step.
Then you count the swings, read the law from the output, and compare the 2 runs.
[Heat loss of the mantle during a step](../Explanations/surface_heat_loss.md) explains the law and its terms.

## Prerequisites

- PROTEUS installed with `bash install.sh` (see the [installation guide](../How-to/installation.md)), with Aragog and AGNI, and its environment active (`conda activate proteus`).
- `FWL_DATA` set to a directory with the interior data. Fetch them with `proteus get interiordata --config-path input/tutorials/tutorial_heat_loss.toml` before the offline runs.
- `tomlkit` and `matplotlib`; both come with `pip install -e ".[develop]"`.

The atmosphere is a real AGNI column with 1 grey opacity, so it needs no spectral file. Each run took 15 minutes on a cluster node. The start alone took 10 of these minutes.
Run the commands from the PROTEUS folder. Run the Python blocks in one Python session, in the order of the steps.

## Step 1: the configuration

`input/tutorials/tutorial_heat_loss.toml` holds an Earth-mass planet at 0.3 AU with a partly molten mantle. It loses its heat fast, freezes at the surface, and then cools slowly in steps of up to 3200 yr. PROTEUS limits a step to `params.dt.maximum` plus `params.dt.maximum_rel` (1 by default) times the model time. So a step can be longer than `maximum`. These settings matter here:

```toml
[params.dt]
    minimum = 100.0              # [yr]
    maximum = 3000.0             # [yr]

[interior_energetics]
    surface_flux_law = "follow"
```

## Step 2: run with the heat loss that follows the magma temperature

```console
proteus start --offline -c input/tutorials/tutorial_heat_loss.toml
```

The output goes to `output/tutorial_heat_loss/`. Its helpfile has the slope of the heat loss in the column `F_atm_slope`.

## Step 3: run the same planet with a held heat loss

The block writes a copy of the configuration with the other law and its own output folder:

```python
import tomlkit

cfg = tomlkit.parse(open('input/tutorials/tutorial_heat_loss.toml').read())
cfg['params']['out']['path'] = 'tutorial_heat_loss_held'
cfg['interior_energetics']['surface_flux_law'] = 'held'
open('output/tutorial_heat_loss_held.toml', 'w').write(tomlkit.dumps(cfg))
```

```console
proteus start --offline -c output/tutorial_heat_loss_held.toml
```

## Step 4: count the swings

The magma of this planet cools, so its temperature must fall from row to row. In a swing it turns back. The code counts the turns that are larger than 1 K:

```python
import numpy as np
import pandas as pd

follow, held = (
    pd.read_csv(f'output/tutorial_heat_loss{name}/runtime_helpfile.csv', sep=r'\s+').query('Time > 0')
    for name in ('', '_held')
)
for label, run in {'follow': follow, 'held': held}.items():
    step = np.diff(run['T_magma'])
    small = np.minimum(abs(step[1:]), abs(step[:-1]))
    turns = np.sum((step[1:] * step[:-1] < 0) & (small > 1))
    print(f'{label:6s} {len(run)} rows, {turns:2d} turns, largest rise {step.max():5.1f} K')
```

```text
follow 58 rows,  0 turns, largest rise  -1.5 K
held   58 rows, 19 turns, largest rise  43.9 K
```

A negative rise means that the magma cooled in each step.

The planet with the held loss turns back in 1 of 3 rows. Its surface cools for too long at the flux of the start of the step, lands below its balance, and warms again.

## Step 5: read the law from the output

`F_int` of a row is the mean heat loss of the step that ends there. The law starts from the flux, the slope and the magma temperature of the row before:

```python
old, new = follow.iloc[-2], follow.iloc[-1]
end = old['F_atm'] + old['F_atm_slope'] * (new['T_magma'] - old['F_atm_T_magma'])
print(f"step of {new['Time'] - old['Time']:.0f} yr, T_magma falls by {old['T_magma'] - new['T_magma']:.1f} K")
print(f"start {old['F_atm']:.0f}, mean {new['F_int']:.0f}, end {end:.0f} W m-2")
print(f"AGNI at the end of the step: {new['F_atm']:.0f} W m-2")
```

```text
step of 2537 yr, T_magma falls by 5.4 K
start 2687, mean 2638, end 2591 W m-2
AGNI at the end of the step: 2591 W m-2
```

The mean lies between the start and the end of the law. AGNI then solves the atmosphere for the new magma temperature, and its flux is close to the end value of the law.

## Step 6: compare the 2 planets

`np.interp` finds the values between 2 rows. The heat that left the mantle is the sum of `F_int` times the length of each step:

```python
def lost(run):
    return np.cumsum(run['F_int'] * np.diff(run['Time'], prepend=0)) * 3.156e7  # [J m-2]

for t in (5e3, 1e4, 2e4, 3e4):
    T = [np.interp(t, run['Time'], run['T_magma']) for run in (follow, held)]
    Q = [np.interp(t, run['Time'], lost(run)) for run in (follow, held)]
    print(f'{t / 1e3:3.0f} kyr: T_magma {T[0]:.0f} and {T[1]:.0f} K, heat {Q[0]:.3g} and {Q[1]:.3g} J m-2')

late = held[held['Time'].between(1e4, follow['Time'].iloc[-1])]
gap = late['T_magma'] - np.interp(late['Time'], follow['Time'], follow['T_magma'])
print(f'largest gap after 10 kyr: {abs(gap).max():.0f} K')
```

```text
  5 kyr: T_magma 1693 and 1684 K, heat 3.85e+15 and 3.93e+15 J m-2
 10 kyr: T_magma 1250 and 1231 K, heat 5.43e+15 and 5.45e+15 J m-2
 20 kyr: T_magma 1163 and 1157 K, heat 6.81e+15 and 6.81e+15 J m-2
 30 kyr: T_magma 1128 and 1102 K, heat 7.81e+15 and 7.77e+15 J m-2
largest gap after 10 kyr: 87 K
```

The heat agrees within about 2 %. The largest gap in magma temperature lies between the printed times, because the rows of the held run swing. Here the swings cancel in the mean, because a step that cools too much is followed by one that cools too little. This is not a rule: near the radiative balance a swing can [cool the planet much too fast](../Explanations/surface_heat_loss.md#why-can-the-heat-loss-stay-near-zero-for-a-long-time).

## Step 7: plot both runs

```python
import matplotlib.pyplot as plt

fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.5, 6), sharex=True, layout='constrained')
for label, run in {'follow': follow, 'held': held}.items():
    ax.plot(run['Time'] / 1e3, run['T_magma'], '.-', label=label)
    ax2.plot(run['Time'] / 1e3, run['F_atm'] / 1e3, '.-')
ax.set_ylabel('Magma temperature [K]')
ax2.set_yscale('log')
ax2.set_yticks([2, 5, 10, 20, 50], ['2', '5', '10', '20', '50'])
ax2.set_ylabel('Heat loss F_atm [kW m$^{-2}$]')
ax2.set_xlabel('Time [kyr]')
fig.legend(loc='outside upper center', ncol=2)
fig.savefig('output/surface_heat_loss_steps.png', dpi=150)
```

The figure `output/surface_heat_loss_steps.png` shows the magma temperature (top) and `F_atm` (bottom) of both runs against time.

## Step 8: try it yourself

Change one setting at a time in the `cfg` of Step 3 and run it again:

- Give the held run short steps: set `params.dt.minimum` and `params.dt.maximum` to 100 yr, `params.dt.maximum_rel` to 0, and `params.stop.iters.maximum` to 210. It then reaches 20 kyr without a turn. After 10 kyr its magma temperature differs by less than 3 K from the run of Step 2, which needs only a quarter of the rows.
- Set `atmos_clim.surface_d` to `"convection"`, so that the layer on top of the magma gets thinner when the heat loss is large. The [surface layer tutorial](surface_layer.md) explains this layer.
