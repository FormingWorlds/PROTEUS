# Find the base of a sulfur cloud

This tutorial shows how to read from AGNI at which temperature S$_2$ gas rains out, and how to find the base of the sulfur cloud in a simple atmosphere.
You also learn which line of a run log tells you the gas data that the run used.

[Where sulfur rains out](../Explanations/sulfur_condensation.md) explains the physics.

## Prerequisites

- PROTEUS installed with AGNI (see the [installation guide](../How-to/installation.md)), and its environment active (`conda activate proteus`).
- Run the Python blocks from the PROTEUS folder, in one Python session, in the order of the steps. All blocks together take less than 1 minute.

## Step 1: load S$_2$ as AGNI does

```python
from juliacall import Main as jl

jl.seval('using Pkg')
jl.Pkg.activate('AGNI')
jl.seval('import AGNI')

species = jl.AGNI.species
folder = jl.AGNI.paths.get_dir('thermodynamics')  # the folder that a run reads
S2 = species.load_gas(folder, 'S2', True, True)
assert not (S2.fail or S2.no_sat), f'no usable S2.nc in {folder}'
print(f'S2 condenses up to {S2.T_crit:.0f} K')
```

```text
S2 condenses up to 1313 K
```

The file `S2.nc` itself ends at 717 K. AGNI continues the curve when it loads the file.

## Step 2: the temperature at which a layer starts to lose S$_2$

`get_Psat` gives the highest S$_2$ pressure [Pa] that AGNI allows at a temperature [K].
Turn the question around: at which temperature is this limit equal to the S$_2$ pressure of a layer?

```python
import numpy as np

temperature = np.arange(450.0, 1313.5, 0.5)  # [K]
limit = np.array([species.get_Psat(S2, float(T)) for T in temperature]) / 1e5  # [bar]

for pressure in (0.01, 0.1, 1.0, 10.0, 50.0):  # [bar] of S2 in the layer
    base = np.interp(np.log(pressure), np.log(limit), temperature)
    print(f'{pressure:6.2f} bar of S2: clear above {base:4.0f} K')
```

```text
  0.01 bar of S2: clear above  676 K
  0.10 bar of S2: clear above  763 K
  1.00 bar of S2: clear above  882 K
 10.00 bar of S2: clear above 1052 K
 50.00 bar of S2: clear above 1224 K
```

## Step 3: the cloud base in an atmosphere

Take an atmosphere of 1000 bar above a surface at 1600 K, with 2 % of S$_2$. Let the temperature fall with pressure as $T \propto p^{0.2}$, a simple adiabat.
`get_Psat` returns a very large number above the critical temperature, so nothing condenses there.
The cloud base is the deepest layer with more S$_2$ than the limit:

```python
p_surf, T_surf, x_S2 = 1000.0, 1600.0, 0.02  # [bar], [K], mixing ratio of S2
pressure = np.logspace(3, -2, 200)  # [bar], from the surface up
profile = T_surf * (pressure / p_surf) ** 0.2  # [K]

allowed = np.array([species.get_Psat(S2, float(T)) for T in profile]) / 1e5  # [bar]
cloud = x_S2 * pressure > allowed
if cloud.any():
    base = np.argmax(cloud)  # the first layer from the surface up
    print(f'Cloud base: {pressure[base]:.0f} bar, {profile[base]:.0f} K, S2 {x_S2 * pressure[base]:.1f} bar')
else:
    print('No layer condenses S2')
```

```text
Cloud base: 49 bar, 877 K, S2 1.0 bar
```

The surface holds 20 bar of S$_2$, but this gas is too hot to condense. The cloud starts where the atmosphere has cooled to 877 K, at 49 bar.
Change `x_S2` to 0.2 and run the block again: with more sulfur, the cloud base moves down into hotter gas.

## Step 4: which gas data did my run use?

Each run with AGNI writes the folder and the date of its gas data to the log when it sets up the atmosphere. Search the log of your own run, here in `output/my_run`:

```console
grep "AGNI gas data" output/my_run/proteus_00.log
```

```text
AGNI gas data: /path/to/PROTEUS/AGNI/res/thermodynamics, created: 20261016, critical temperature of S2: 1313.00 K
```

- More than 1 date after `created` means that the folder holds files of different downloads.
- AGNI stops at the start if a file is older than the version it needs. Download the files again with `bash AGNI/src/get_data.sh thermodynamics`.
- A critical temperature of 717.15 K means that S$_2$ could not condense in layers above 717 K in that run.
