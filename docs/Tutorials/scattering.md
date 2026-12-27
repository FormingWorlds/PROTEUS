# Ultraviolet light from a hot ground

This tutorial shows how a dense atmosphere holds back the ultraviolet light of a magma ocean.
You run the same planet twice, with and without Rayleigh scattering, and read how much light of each wavelength band leaves the planet.
The second run has no scattering at any wavelength, not only in the 4 ultraviolet bands where PROTEUS sets the coefficients itself.
[Scattering of ultraviolet light](../Explanations/model.md#scattering-of-ultraviolet-light) explains the physics.

## Prerequisites

- PROTEUS installed with `bash install.sh` (see the [installation guide](../How-to/installation.md)), with AGNI and SOCRATES, and its environment active (`conda activate proteus`).
- `FWL_DATA` and `RAD_DIR` set. The first run downloads the spectral file and the stellar spectra it needs.

Run the commands from the PROTEUS folder. Each run took 10 to 17 minutes with 1 core of a Linux server.

## Step 1: the configuration

The configuration is `input/tutorials/tutorial_scattering.toml`.
A molten planet of 1 Earth mass at 3500 K has an atmosphere of steam with 1054 bar at the ground.
It orbits a red dwarf of 0.4 solar masses at 0.1 AU.
AGNI solves the atmosphere; the interior, the structure and the outgassing are [dummy modules](../Explanations/dummy_modules.md).
The run ends at its first row after 1000 yr (`params.stop.time.minimum`), because the tutorial needs only the first atmosphere. These are 12 rows with scattering and 17 rows without it.

```toml
[star.mors]
    spectrum_source = "phoenix"  # model spectra; they start at 300 nm

[atmos_clim]
    module     = "agni"
    rayleigh   = true                # Step 3 compares with false
    surf_state = "fixed"             # the ground has the temperature of the magma
```

## Step 2: run the planet

```console
proteus start -c input/tutorials/tutorial_scattering.toml
```

The output goes to `output/tutorial_scattering/`.
The log `output/tutorial_scattering/proteus_00.log` holds the line

```text
[ INFO  ] Rayleigh scattering uses Planck weights at 3544 K in bands 1, 2, 3, 4
```

The spectrum of the star holds no light in the 4 bands below 290 nm, so PROTEUS sets their scattering coefficients with the black-body spectrum of the star.

## Step 3: run the same planet without scattering

This script writes a copy of the configuration with `rayleigh = false` and its own output folder. Run it with Python, then start the second run.

```python
import tomlkit

cfg = tomlkit.parse(open('input/tutorials/tutorial_scattering.toml').read())
cfg['params']['out']['path'] = 'tutorial_scattering_off'
cfg['atmos_clim']['rayleigh'] = False
open('input/tutorials/tutorial_scattering_off.toml', 'w').write(tomlkit.dumps(cfg))
```

```console
proteus start -c input/tutorials/tutorial_scattering_off.toml
```

## Step 4: read the light per band

The block reads the first atmosphere of each run, where both have the same ground temperature.
`ba_U_LW` is the upward heat radiation per band, from the top of the atmosphere (first row) to the ground (last row).

```python
from pathlib import Path

import netCDF4
import pandas as pd

for name in ('tutorial_scattering', 'tutorial_scattering_off'):
    run = Path('output') / name
    row = pd.read_csv(run / 'runtime_helpfile.csv', sep=r'\s+').iloc[0]
    print(f'{name}: ground {row["T_surf"]:.0f} K, heat loss {row["F_atm"]:.0f} W m-2')
    snapshot = min(
        (run / 'data').glob('*_atm.nc'),
        key=lambda f: float(f.name.split('_')[0].replace('p', '.')),
    )
    with netCDF4.Dataset(snapshot) as ds:
        short, long, up = ds['bandmin'][:] * 1e9, ds['bandmax'][:] * 1e9, ds['ba_U_LW'][:]
    print(f'{"band [nm]":>12} {"ground":>10} {"leaves":>10}  [W m-2]')
    for b in short.argsort()[:10]:
        print(f'{short[b]:7.0f}-{long[b]:4.0f} {up[-1, b]:10.1f} {up[0, b]:10.1f}')
```

```text
tutorial_scattering: ground 3500 K, heat loss 4238 W m-2
   band [nm]     ground     leaves  [W m-2]
    200- 219       58.9        0.0
    219- 241      227.7        0.1
    241- 264      756.8        0.3
    264- 290     2190.8        1.3
    290- 318     5590.7        5.3
    318- 349    12715.5       15.7
    349- 383    26035.5       46.6
    383- 421    48429.0       86.1
    421- 462    82541.1       43.1
    462- 507   129904.0        8.7
tutorial_scattering_off: ground 3500 K, heat loss 160407 W m-2
   band [nm]     ground     leaves  [W m-2]
    200- 219       53.0       53.0
    219- 241      204.9      204.9
    241- 264      681.1      681.1
    264- 290     1971.9     1971.9
    290- 318     5032.1     5032.1
    318- 349    11445.6    11445.2
    349- 383    23437.4    23430.7
    383- 421    43646.1    43124.1
    421- 462    77093.8    45381.2
    462- 507   128488.2     6562.9
```

## Step 5: compare the 2 runs

- **The ground** emits the same light in both runs, because it has the same temperature. The column `ground` also holds the light that the ground reflects: 10 % of the light that comes down (`surf_greyalbedo = 0.1`). Without scattering almost no light comes down below 383 nm, so the values there are 10 % lower than in the first run.
- **Without scattering**, almost all light below 383 nm leaves the planet. In the opacity tables, steam absorbs almost nothing there. From 383 to 507 nm it absorbs more and more.
- **With scattering**, about 1 part in 1000 or less of the light below 349 nm leaves. The gas sends the rest back to the ground.

At 3500 K the planet loses 4238 W m$^{-2}$ with scattering and 160407 W m$^{-2}$ without it, 38 times as much.
The heat loss is the thermal light that leaves (`F_olr`: 5000 and 161184 W m$^{-2}$) minus the absorbed starlight (761 and 777 W m$^{-2}$), so the ratio depends on the star. The thermal light alone differs by a factor of 32.
This is the ratio of the heat loss at 1 ground temperature, not the ratio of 2 cooling times.
The column `T_surf` of `runtime_helpfile.csv` shows why: without scattering the ground is at 3266 K after 1062 yr, and the heat loss is down to 75116 W m$^{-2}$.

Without scattering, the 4 bands below 290 nm, where the star spectrum holds no light, carry 2911 W m$^{-2}$. Most of the difference between the 2 runs therefore comes from longer wavelengths.
The page [Rayleigh scattering in AGNI](../Validation/atmos_clim/rayleigh.md#heat-loss-of-a-hot-planet-with-a-dense-atmosphere) shows the effect of these 4 bands alone, for a planet with 150,000 bar of gas.

## Where to go next

- [Scattering of ultraviolet light](../Explanations/model.md#scattering-of-ultraviolet-light): how the coefficients are set.
- [Atmosphere configuration](../Reference/config/atmosphere.md): the other settings of `[atmos_clim]`.
