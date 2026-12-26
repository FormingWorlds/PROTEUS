# Surface layer from convection

This tutorial shows how the thin conductive layer on top of a magma ocean changes the cooling of a planet.
You run the same planet twice, once with a layer of 1 cm and once with a layer whose thickness follows from the heat loss.
Then you read the thickness from the output, check it against the law, and compare the 2 cooling times.
A third run takes a melt whose viscosity follows its temperature.
[Surface layer of the magma ocean](../Explanations/surface_layer.md) explains the law.

## Prerequisites

- PROTEUS installed (see the [installation guide](../How-to/installation.md)) and its environment active (`conda activate proteus`).
- `tomlkit` and `matplotlib`; both come with `pip install -e ".[develop]"`.

Every module is its dummy version, so the runs need no data and take about 1 minute each.
Run the commands from the PROTEUS folder, and the Python blocks in one Python session.

## Step 1: write the 2 configurations

Both start from `input/dummy.toml`. They differ in `surface_d` only:

```python
from pathlib import Path

import tomlkit

Path('output').mkdir(exist_ok=True)
for name, surface_d in {'fixed': 0.01, 'convection': 'convection'}.items():
    cfg = tomlkit.parse(Path('input/dummy.toml').read_text())
    cfg['params']['out']['path'] = f'surface_layer_{name}'
    cfg['interior_energetics']['melt_log10visc'] = -1.0  # 0.1 Pa s
    cfg['atmos_clim'].update(surf_state='skin', surface_d=surface_d)
    Path(f'output/surface_layer_{name}.toml').write_text(tomlkit.dumps(cfg))
```

`surf_state = "skin"` puts the layer between the magma and the atmosphere. `melt_log10visc` is the log10 of the melt viscosity in Pa s. The dummy interior does not read it, so here it changes the layer only; Aragog and SPIDER use it for the mantle too.

## Step 2: run both

```console
proteus start --offline -c output/surface_layer_fixed.toml
proteus start --offline -c output/surface_layer_convection.toml
```

The log of the second run has a line `Surface skin from convection` in each iteration, with the thickness, the heat loss and the viscosity that gave it.

## Step 3: read the thickness

The first 3 rows of the output are the start of the run at time 0. The code prints the row after them and the last row:

```python
import pandas as pd

fixed, layer = (
    pd.read_csv(f'output/surface_layer_{name}/runtime_helpfile.csv', sep=r'\s+')
    for name in ('fixed', 'convection')
)
for label, run in {'fixed': fixed, 'convection': layer}.items():
    for row in (run.iloc[3], run.iloc[-1]):
        print(
            f"{label:10s} {row['Time']:6.0f} yr  d = {1e3 * row['boundary_layer_thickness']:5.2f} mm"
            f"  F = {row['F_atm']:.2e} W m-2  T_surf = {row['T_surf']:.0f} K"
        )
```

```text
fixed           1 yr  d = 10.00 mm  F = 2.31e+05 W m-2  T_surf = 2845 K
fixed       38419 yr  d = 10.00 mm  F = 2.21e+04 W m-2  T_surf = 1598 K
convection      1 yr  d =  3.46 mm  F = 4.12e+05 W m-2  T_surf = 3286 K
convection  31019 yr  d =  7.06 mm  F = 2.36e+04 W m-2  T_surf = 1623 K
```

At the start the layer is 3 times thinner than 1 cm, so the surface is hotter and the planet loses more heat.
The layer grows as the planet cools and the heat loss falls.

## Step 4: check the thickness against the law

Each row takes the heat loss of the row before. The settings come from the file that the run saves:

```python
from proteus.atmos_clim.surface_skin import convective_layer_thickness

saved = tomlkit.parse(Path('output/surface_layer_convection/init_coupler.toml').read_text())
now, before = layer.iloc[10], layer.iloc[9]
d = convective_layer_thickness(
    flux=before['F_atm'],  # [W m-2]
    viscosity=10 ** saved['interior_energetics']['melt_log10visc'],  # [Pa s]
    gravity=now['gravity'],  # [m s-2]
    conductivity=saved['atmos_clim']['surface_k'],  # [W m-1 K-1]
    coefficient=saved['atmos_clim']['surface_convection_coefficient'],
)
print(f"law {1e3 * d:.4f} mm, output {1e3 * now['boundary_layer_thickness']:.4f} mm")
```

```text
law 3.6352 mm, output 3.6352 mm
```

## Step 5: compare the cooling times

When does each planet reach the same melt fraction? `Phi_global` is the molten part of the mantle, and it falls as the planet cools. `np.interp` finds the time between 2 rows, but it needs values that rise, so we change the sign. A melt fraction that the run never has gives `nan`.

```python
import numpy as np

nan = {'left': np.nan, 'right': np.nan}
for melt in (0.9, 0.5, 0.1):
    t = [np.interp(-melt, -run['Phi_global'], run['Time'], **nan) for run in (fixed, layer)]
    print(f'{100 * melt:.0f} % melt: fixed {t[0] / 1e3:.1f} kyr, convection {t[1] / 1e3:.1f} kyr')
```

```text
90 % melt: fixed 12.4 kyr, convection 8.3 kyr
50 % melt: fixed 20.1 kyr, convection 14.6 kyr
10 % melt: fixed 33.7 kyr, convection 26.5 kyr
```

The planet with the thinner layer cools faster. The relative difference is largest early on, when the heat loss is high.
In a run with a thick steam atmosphere and AGNI the heat loss is smaller, and the layer matters less.

## Step 6: plot both runs

```python
import matplotlib.pyplot as plt

fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.5, 6), sharex=True, layout='constrained')
for label, run in {'1 cm': fixed, 'convection': layer}.items():
    ax.plot(run['Time'] / 1e3, run['T_surf'], label=label)
    ax2.plot(run['Time'] / 1e3, 1e3 * run['boundary_layer_thickness'])
ax.set_ylabel('Surface temperature [K]')
ax2.set_ylabel('Layer thickness [mm]')
ax2.set_xlabel('Time [kyr]')
fig.legend(loc='outside upper center', ncol=2)
fig.savefig('output/surface_layer.png', dpi=150)
```

## Step 7: let the viscosity follow the temperature

Both runs above hold the melt at 0.1 Pa s. A real melt is thinner when it is hot and stiffer when it is cold. The setting `melt_viscosity = "mgsio3"` follows [a law for liquid MgSiO$_3$](../Explanations/model.md#the-viscosity-of-the-melt):

```python
cfg = tomlkit.parse(Path('output/surface_layer_convection.toml').read_text())
cfg['params']['out']['path'] = 'surface_layer_law'
cfg['interior_energetics']['melt_viscosity'] = 'mgsio3'
Path('output/surface_layer_law.toml').write_text(tomlkit.dumps(cfg))
```

```console
proteus start --offline -c output/surface_layer_law.toml
```

Compare the first cooling step and the last step of this run with those of the run with the constant:

```python
from aragog.rheology_melt import log10_melt_viscosity

law = pd.read_csv('output/surface_layer_law/runtime_helpfile.csv', sep=r'\s+')
for i in (3, -1):
    row = law.iloc[i]
    eta = 10 ** log10_melt_viscosity(row['T_magma'], 1e5 * row['P_surf'])  # P_surf is in bar
    print(
        f"T_magma = {row['T_magma']:.0f} K  viscosity {eta:.4f} Pa s"
        f"  d = {1e3 * row['boundary_layer_thickness']:5.2f} mm with the law,"
        f" {1e3 * layer.iloc[i]['boundary_layer_thickness']:.2f} mm at 0.1 Pa s"
    )
```

```text
T_magma = 4000 K  viscosity 0.0023 Pa s  d =  1.22 mm with the law, 3.46 mm at 0.1 Pa s
T_magma = 1703 K  viscosity 1.7195 Pa s  d = 14.98 mm with the law, 7.06 mm at 0.1 Pa s
```

The hot melt is 44 times thinner than 0.1 Pa s, and its layer is 2.8 times thinner. The viscosity gives a factor of $44^{1/4}$ = 2.6 of this, and the larger heat loss the rest. The cold melt at the end is 17 times stiffer, and its layer is 2 times thicker. The last steps of the 2 runs are at different times, so do not read a cooling time from them. For that, run the code of Step 5 with `law` in place of `fixed`: the planet with the law reaches 90 % melt after 6.5 kyr and 50 % melt after 12.1 kyr, 2 kyr before the planet with 0.1 Pa s.

With the dummy interior the law acts only in the layer. With Aragog it also changes the flow of melt in the mantle. Compare the times at the same melt fraction to measure the change in cooling time. Measure elapsed computer time separately to compare the cost of the runs.

## Step 8: try it yourself

Change one setting at a time in the `cfg` of Step 1 and run the steps again:

- Set `melt_log10visc` to 2, its default. PROTEUS now warns that 100 Pa s is far stiffer than a hot melt. The layer is $1000^{1/4}$ = 5.6 times thicker at the same heat loss, and thicker than 1 cm.
- Set `atmos_clim.surface_convection_coefficient` to 0.156, the value measured in cooled water. The layer is 0.66 times as thick at the same heat loss.
- Set `atmos_clim.dummy.gamma` to 0.7 for a more opaque atmosphere. The heat loss is smaller, so the layer matters less: the planet with the layer from convection reaches 90 % melt 8 % earlier, not 33 % earlier as in Step 5.

## Add another law

The law is one function, but the settings and the flux check also use the name `"convection"`. For another law:

1. Write a function that returns the thickness in metres, next to `convective_layer_thickness` in `src/proteus/atmos_clim/surface_skin.py`.
2. Allow its name for `surface_d` in `valid_surface_skin` in `src/proteus/config/_atmos_clim.py`.
3. Search for `'convection'` in `src/proteus/config/_config.py`, and decide for each rule there if it holds for your law too.
4. Call your function in `update_surface_skin`, which writes the thickness and the conductivity into the output row.
5. Add the name to the flux check at the end of `run_atmosphere` in `src/proteus/atmos_clim/wrapper.py`.
6. Test the law against a published result, as the [validation page](../Validation/atmos_clim/surface_layer.md) does.

The [API reference](../Reference/api/atmos_clim_surface_skin.md) lists the inputs and units of these functions.

A law for the viscosity of the melt is a function in Aragog. The [Aragog tutorial](https://github.com/FormingWorlds/aragog/blob/tl/melt-viscosity-law/docs/Tutorials/melt_viscosity.md) shows how to add one. Then allow its name for `melt_viscosity` in `src/proteus/config/_interior.py`; the surface layer, the trapping and the tides call the function of that name.
