# Ultraviolet light from a hot ground

This tutorial shows how a dense atmosphere holds back the light of a magma ocean, most of all its ultraviolet light.
This light is part of the heat loss of the planet, so scattering changes how fast the planet cools.
In steps 1 to 5 you run a planet with a steam atmosphere twice, with and without Rayleigh scattering.
You then read how much light of each wavelength band leaves the planet.
The run without Rayleigh scattering has none at any wavelength, not only in the 4 ultraviolet bands where PROTEUS sets the coefficients itself.
In step 6 you run a planet with a carbon monoxide atmosphere twice, without and with the option that lets CO scatter light.
In step 7 you add 2 options for the light in dense gas.
[Scattering of ultraviolet light](../Explanations/model.md#scattering-of-ultraviolet-light) explains the physics.

## Prerequisites

- PROTEUS installed with `bash install.sh` (see the [installation guide](../How-to/installation.md)), with AGNI and SOCRATES, and its environment active (`conda activate proteus`).
- `FWL_DATA` and `RAD_DIR` set. The first run downloads the spectral file and the stellar spectra it needs.

Run the commands from the PROTEUS folder. Each run took 10 to 17 minutes with 1 core of a Linux server.

## Step 1: the configuration

The configuration is `input/tutorials/tutorial_scattering.toml`.
A molten planet of 1 Earth mass at 3500 K has an atmosphere of steam with 954 bar at the ground (950 bar without scattering).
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

The block reads the first stored atmosphere of each run, at 1 yr, and the row of the output table at the same time. There both runs have the same ground temperature.
`ba_U_LW` is the upward heat radiation per band, from the top of the atmosphere (first row) to the ground (last row).

```python
from pathlib import Path

import netCDF4
import pandas as pd

for name in ('tutorial_scattering', 'tutorial_scattering_off'):
    run = Path('output') / name
    rows = pd.read_csv(run / 'runtime_helpfile.csv', sep=r'\s+')
    row = rows[rows['Time'] >= 1].iloc[0]  # the start rows before it have the time 0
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
tutorial_scattering: ground 3500 K, heat loss 4657 W m-2
   band [nm]     ground     leaves  [W m-2]
    200- 219       58.9        0.0
    219- 241      227.7        0.1
    241- 264      756.8        0.3
    264- 290     2190.8        1.5
    290- 318     5590.6        5.8
    318- 349    12715.3       17.4
    349- 383    26035.0       51.7
    383- 421    48427.4      100.1
    421- 462    82536.9       55.3
    462- 507   129895.1       12.2
tutorial_scattering_off: ground 3500 K, heat loss 163307 W m-2
   band [nm]     ground     leaves  [W m-2]
    200- 219       53.0       53.0
    219- 241      204.9      204.9
    241- 264      681.1      681.1
    264- 290     1971.9     1971.9
    290- 318     5032.1     5032.1
    318- 349    11445.6    11445.2
    349- 383    23437.4    23431.1
    383- 421    43642.7    43159.3
    421- 462    76938.8    46939.0
    462- 507   128410.3     6998.2
```

## Step 5: compare the 2 runs

- **The ground** emits the same light in both runs, because it has the same temperature. The column `ground` also holds the light that the ground reflects: 10 % of the light that comes down (`surf_greyalbedo = 0.1`). Without scattering almost no light comes down below 383 nm, so the values there are 10 % lower than in the first run.
- **Without scattering**, almost all light below 383 nm leaves the planet. In the opacity tables, steam absorbs almost nothing there. From 383 to 507 nm it absorbs more and more.
- **With scattering**, about 1 part in 1000 or less of the light below 349 nm leaves. The gas sends the rest back to the ground.

At 3500 K the planet loses 4657 W m$^{-2}$ with scattering and 163307 W m$^{-2}$ without it, 35 times as much.
The heat loss is the thermal light that leaves (`F_olr`: 5419 and 164083 W m$^{-2}$) minus the absorbed starlight (762 and 777 W m$^{-2}$), so the ratio depends on the star. The thermal light alone differs by a factor of 30.
This is the ratio of the heat loss at 1 ground temperature, not the ratio of 2 cooling times.
The column `T_surf` of `runtime_helpfile.csv` shows why: without scattering the ground is at 3263 K after 1062 yr, and the heat loss is down to 75709 W m$^{-2}$.

Without scattering, the 4 bands below 290 nm, where the star spectrum holds no light, carry 2911 W m$^{-2}$. Most of the difference between the 2 runs therefore comes from longer wavelengths.
The page [Rayleigh scattering in AGNI](../Validation/atmos_clim/rayleigh.md#heat-loss-of-a-hot-planet-with-a-dense-atmosphere) shows the effect of these 4 bands alone, for a planet with 150,000 bar of gas.

## Step 6: an atmosphere of carbon monoxide

Which gas scatters the light when the planet has almost no steam?
With little hydrogen and little oxygen in the mantle, the atmosphere is almost pure CO.
By default AGNI lets CO absorb light but not scatter it.
The option `atmos_clim.agni.scatter_missing_gases = true` [adds the scattering of CO and 4 other gases](../Explanations/model.md#scattering-by-carbon-monoxide-and-sulphur-gases) and corrects that of methane.

### Estimate the size of the effect

The scattering optical depth is the scattering coefficient times the mass of gas above 1 m$^2$ of ground, which is the pressure divided by the gravity.
This block calculates it for 1 bar of pure CO and a gravity of 10 m s$^{-2}$:

```python
from proteus.atmos_clim.rayleigh import mass_scattering

column_mass = 1e5 / 10  # kg per square metre
for wavelength_nm in (500, 1000):
    coefficient = mass_scattering('CO', wavelength_nm * 1e-9)
    print(wavelength_nm, round(float(coefficient * column_mass), 3))
```

It prints 0.183 at 500 nm and 0.011 at 1000 nm. The value at 1000 nm lies outside the wavelengths of the measurements.
A gas with a pressure of 600 bar thus has an optical depth of about 110 at 500 nm, and almost no light crosses it without a change of direction.

### Run the planet without and with the option

This script writes both configurations. CALLIOPE calculates the gas from the hydrogen (2 ppm of the mantle mass), the carbon (400 ppm) and an oxygen fugacity 2 log units below the iron-wüstite buffer.

```python
import tomlkit

cfg = tomlkit.parse(open('input/tutorials/tutorial_scattering.toml').read())
cfg['outgas'].update(module='calliope', fO2_shift_IW=-2)  # gas with little oxygen
cfg['planet']['elements'].update(H_budget=2.0, C_mode='ppmw', C_budget=400.0)
for name, scatter in (('tutorial_co_absorbs', False), ('tutorial_co_scatters', True)):
    cfg['params']['out']['path'] = name
    cfg['atmos_clim']['agni']['scatter_missing_gases'] = scatter
    open(f'input/tutorials/{name}.toml', 'w').write(tomlkit.dumps(cfg))
```

```console
proteus start -c input/tutorials/tutorial_co_absorbs.toml
proteus start -c input/tutorials/tutorial_co_scatters.toml
```

### Read the light per band

This block prints the light in the first 12 bands, as in step 4, and the last row of each run.

```python
from pathlib import Path

import netCDF4
import pandas as pd

for name in ('tutorial_co_absorbs', 'tutorial_co_scatters'):
    run = Path('output') / name
    rows = pd.read_csv(run / 'runtime_helpfile.csv', sep=r'\s+')
    row = rows[rows['Time'] >= 1].iloc[0]
    print(f'{name}: {row["P_surf"]:.0f} bar, {100 * row["CO_vmr"]:.0f} % CO')
    print(f'ground {row["T_surf"]:.0f} K, heat loss {row["F_atm"]:.0f} W m-2')
    last = rows.iloc[-1]
    print(f'after {last["Time"]:.0f} yr: ground {last["T_surf"]:.0f} K')
    snapshot = min(
        (run / 'data').glob('*_atm.nc'),
        key=lambda f: float(f.name.split('_')[0].replace('p', '.')),
    )
    with netCDF4.Dataset(snapshot) as ds:
        short, long, up = ds['bandmin'][:] * 1e9, ds['bandmax'][:] * 1e9, ds['ba_U_LW'][:]
    print(f'{"band [nm]":>12} {"ground":>10} {"leaves":>10}  [W m-2]')
    for b in short.argsort()[:12]:
        print(f'{short[b]:7.0f}-{long[b]:4.0f} {up[-1, b]:10.1f} {up[0, b]:10.1f}')
```

```text
tutorial_co_absorbs: 619 bar, 99 % CO
ground 3500 K, heat loss 2213680 W m-2
after 1045 yr: ground 2281 K
   band [nm]     ground     leaves  [W m-2]
    200- 219       58.2        0.0
    219- 241      225.2        0.0
    241- 264      748.7        0.1
    264- 290     2150.8        3.2
    290- 318     5477.3       73.5
    318- 349    12567.6      654.2
    349- 383    25740.6     2344.5
    383- 421    47711.4     6485.2
    421- 462    80896.0    15109.3
    462- 507   126514.3    31207.2
    507- 556   183534.2    60349.8
    556- 610   249128.2   103090.3
tutorial_co_scatters: 620 bar, 99 % CO
ground 3500 K, heat loss 387101 W m-2
after 1062 yr: ground 2931 K
   band [nm]     ground     leaves  [W m-2]
    200- 219       58.6        0.0
    219- 241      226.8        0.0
    241- 264      754.8        0.0
    264- 290     2187.7        0.0
    290- 318     5584.9        0.4
    318- 349    12704.5        4.1
    349- 383    26016.3       32.8
    383- 421    48411.0      171.1
    421- 462    82517.7      474.4
    462- 507   129855.8     1119.6
    507- 556   189966.0     2457.5
    556- 610   260044.5     4838.5
```

### Compare the 2 runs

- **Visible light.** The gases absorb almost none of the light between 383 and 610 nm. Without the option, only the 1 % of CO$_2$ in the gas scatters it, and 41 % of the light between 556 and 610 nm leaves the planet. With the option CO scatters it too, and 2 % leaves.
- **Heat loss.** With the option it is 387101 W m$^{-2}$ instead of 2213680 W m$^{-2}$, about 1/6.
- **Cooling.** With the option the planet cools more slowly: after about 1050 yr the ground is at 2931 K, and at 2281 K without the option.
- **Light below 383 nm.** CO$_2$ scatters short wavelengths more strongly than long ones, and hot CO also absorbs them. So even without the option, less than 10 % of this light leaves.

The page [Rayleigh scattering in AGNI](../Validation/atmos_clim/rayleigh.md#carbon-monoxide-sulphur-dioxide-and-3-more-gases) compares the coefficients with measurements.

## Step 7: light in dense gas

In dense gas the molecules keep a distance from each other, so the density is more even. Their light waves then partly cancel, and the gas often scatters less light per kilogram. The refractive index also rises above 1. How much more heat does the steam planet of step 1 lose?

Two options of `[atmos_clim.agni]` include this: `dense_scattering` and `refraction`. Both are off by default. [Scattering and refraction in dense gas](../Explanations/model.md#scattering-and-refraction-in-dense-gas) explains them. An AGNI without these options stops the run with the message `need a newer AGNI`.
This script writes the configuration with both options:

```python
import tomlkit

cfg = tomlkit.parse(open('input/tutorials/tutorial_scattering.toml').read())
cfg['params']['out']['path'] = 'tutorial_scattering_dense'
cfg['atmos_clim']['agni'].update(dense_scattering=True, refraction=True)
open('input/tutorials/tutorial_scattering_dense.toml', 'w').write(tomlkit.dumps(cfg))
```

```console
proteus start -c input/tutorials/tutorial_scattering_dense.toml
```

This block compares the run with the one of step 2. It also prints the 2 numbers that AGNI uses in each layer: the factor on the scattering and the squared refractive index.

```python
from pathlib import Path

import netCDF4
import pandas as pd

for name in ('tutorial_scattering', 'tutorial_scattering_dense'):
    rows = pd.read_csv(Path('output') / name / 'runtime_helpfile.csv', sep=r'\s+')
    row = rows[rows['Time'] >= 1].iloc[0]
    print(f'{name}: ground {row["T_surf"]:.0f} K, heat loss {row["F_atm"]:.0f} W m-2')
snapshot = min(
    Path('output/tutorial_scattering_dense/data').glob('*_atm.nc'),
    key=lambda f: float(f.name.split('_')[0].replace('p', '.')),
)
print('pressure [bar]  temperature [K]  scattering factor  squared index')
with netCDF4.Dataset(snapshot) as ds:
    p, tmp = ds['p'][:] / 1e5, ds['tmp'][:]
    f, n2 = ds['scatter_fac'][:], ds['refract_sq'][:]
for target in (1, 10, 100, 300, 1000):
    i = abs(p - target).argmin()
    print(f'{p[i]:14.1f} {tmp[i]:16.0f} {f[i]:18.3f} {n2[i]:14.3f}')
```

```text
tutorial_scattering: ground 3500 K, heat loss 4657 W m-2
tutorial_scattering_dense: ground 3500 K, heat loss 4780 W m-2
pressure [bar]  temperature [K]  scattering factor  squared index
           1.1             1263              1.000          1.000
           7.3             1753              1.001          1.001
          85.9             2599              1.000          1.005
         295.5             3072              0.993          1.013
         953.2             3500              0.965          1.036
```

- **Heat loss.** It rises from 4657 to 4780 W m$^{-2}$, by 2.6 %.
- **Scattering.** At the ground the gas scatters 3.5 % less light than thin gas would.
- **Refraction.** The squared index at the ground is 1.036. In gas that is thick to light, this raises the heat flow of light by 3.6 % at the same temperatures.

The effect is small, as 954 bar of gas at 3500 K is not very dense. Denser gas shows a larger effect. Take N$_2$ with 10,000 bar at the ground, all at 3500 K. Below 290 nm this gas only scatters. With the 2 options, 1.7 times more light of the ground crosses it than without them: see [Light from thin to dense nitrogen](../Validation/atmos_clim/dense_gas.md#light-from-thin-to-dense-nitrogen).

## Where to go next

- [Scattering of ultraviolet light](../Explanations/model.md#scattering-of-ultraviolet-light): how the coefficients are set.
- [Scattering and refraction in dense gas](../Explanations/model.md#scattering-and-refraction-in-dense-gas): the equations and the limits of step 7.
- [Atmosphere configuration](../Reference/config/atmosphere.md): the other settings of `[atmos_clim]`.
