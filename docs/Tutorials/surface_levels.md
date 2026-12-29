# Levels at the surface of a thin atmosphere

This tutorial shows how the place of the atmosphere levels changes the heat loss of a planet with a thin atmosphere above magma.
You run the same planet twice, with 72 levels concentrated at the surface and with 50 evenly spaced levels, and compare the heat loss and the temperature just above the ground.
[Where AGNI puts its levels](../Explanations/model.md#where-agni-puts-its-levels) explains the spacing.

## Prerequisites

- PROTEUS installed with `bash install.sh` (see the [installation guide](../How-to/installation.md)), with AGNI and SOCRATES, and its environment active (`conda activate proteus`).
- `FWL_DATA` and `RAD_DIR` set. The first run downloads the spectral file and the stellar spectra it needs.

Run the commands from the PROTEUS folder. Each run took 16 to 18 minutes with 1 core of a Linux server.

## Step 1: the configuration

The configuration is `input/tutorials/tutorial_surface_levels.toml`.
A molten planet of 1 Earth mass at 2640 K has an atmosphere of sulfur dioxide and steam with 63 bar at the ground.
It orbits a Sun-like star at 0.03 AU, so the star heats it almost as fast as it cools.
AGNI solves the atmosphere; the interior, the structure and the outgassing are [dummy modules](../Explanations/dummy_modules.md).
The run ends at its first row after 1000 yr (`params.stop.time.minimum`).

```toml
[atmos_clim]
    module             = "agni"
    num_levels         = 72
    surf_level_density = 5.5         # Step 3 compares with 50 even levels
    surf_state         = "fixed"     # the ground has the temperature of the magma
```

With `surf_level_density = 5.5` the levels just above the ground are 5.5 times as dense in the logarithm of pressure as those at the top. The 2 lowest layers are thinner still, with every setting.
The 22 extra levels keep the upper atmosphere as fine as with 50 even levels.

## Step 2: run the planet

```console
proteus start -c input/tutorials/tutorial_surface_levels.toml
```

The output goes to `output/tutorial_surface_levels/`.
The configuration allows 2 iterations and asks for 1000 yr, so the log repeats the message "Maximum number of iterations reached" and the warning "Minimum integration time has not been reached" until the run gets there. Both are expected.

## Step 3: run the same planet with even levels

This script writes a copy of the configuration with 50 even levels and its own output folder. Run it with Python, then start the second run.

```python
from pathlib import Path

import tomlkit

folder = Path('input/tutorials')
cfg = tomlkit.parse((folder / 'tutorial_surface_levels.toml').read_text())
cfg['params']['out']['path'] = 'tutorial_surface_levels_even'
cfg['atmos_clim'].update(num_levels=50, surf_level_density=1.0)
(folder / 'tutorial_surface_levels_even.toml').write_text(tomlkit.dumps(cfg))
```

```console
proteus start -c input/tutorials/tutorial_surface_levels_even.toml
```

## Step 4: compare the 2 runs

The block reads the first stored atmosphere of each run, at 1 yr, and the row of the output table at the same time. There both runs have the same ground temperature.
`pl` holds the pressures of the levels and `tmpl` their temperatures, from the top of the atmosphere to the ground.

```python
from pathlib import Path

import netCDF4
import pandas as pd

for name in ('tutorial_surface_levels', 'tutorial_surface_levels_even'):
    run = Path('output') / name
    rows = pd.read_csv(run / 'runtime_helpfile.csv', sep=r'\s+')
    row = rows[rows['Time'] >= 1].iloc[0]  # the start rows before it have the time 0
    with netCDF4.Dataset(run / 'data' / '1p000_atm.nc') as ds:  # the atmosphere at 1 yr
        x, t = ds['pl'][:] / ds['pl'][-1], ds['tmpl'][:]
    print(f'{name}: ground {row["T_surf"]:.0f} K, heat loss {row["F_atm"]:.0f} W m-2')
    print('  pressure / ground:', ' '.join(f'{v:7.3f}' for v in x[x > 0.4]))
    print('  temperature [K]:  ', ' '.join(f'{v:7.1f}' for v in t[x > 0.4]))
```

```text
tutorial_surface_levels: ground 2640 K, heat loss 2764 W m-2
  pressure / ground:   0.423   0.471   0.522   0.579   0.641   0.709   0.784   0.867   0.959   0.998   1.000
  temperature [K]:    2481.7  2496.4  2511.0  2525.6  2540.4  2555.9  2572.6  2591.8  2617.0  2638.0  2639.2
tutorial_surface_levels_even: ground 2640 K, heat loss 1759 W m-2
  pressure / ground:   0.456   0.800   0.998   1.000
  temperature [K]:    2490.5  2572.8  2638.8  2639.5
```

The ground and the gas are the same, but the even levels give only 64 % of the heat loss.
The grid makes the difference. Between 0.8 and 0.998 of the ground pressure, the even run has 1 layer, in which the gas cools by 66 K.
The dense run has 2 more levels there, and they show that the gas cools fastest next to the ground.

The heat loss sets how fast the magma cools. In the last row of each output table, at 1062 yr, the ground is 4.2 K cooler than at the start with the dense levels, and 2.7 K with the even ones.
At 1 yr, where both grounds have the same temperature, the heat losses differ by about 1000 W m$^{-2}$. This is large next to the net loss because the planet is near the balance with its star.

## Where to go next

- [Where AGNI puts its levels](../Explanations/model.md#where-agni-puts-its-levels): the formula and when to use it.
- [Levels at the surface](../Validation/atmos_clim/agni.md#levels-at-the-surface): the same comparison against a finer grid.
- [Atmosphere configuration](../Reference/config/atmosphere.md): the other settings of `[atmos_clim]`.
