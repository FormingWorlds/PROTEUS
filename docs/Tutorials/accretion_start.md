# Start at the temperature after accretion

How hot is a planet when its growth ends, and how do you start a run from there? The start temperature sets how long the magma ocean lives. This tutorial runs a planet of 1 Earth mass that starts as hot as its growth made it. You read where the start heat comes from, check that it adds up, and follow the first 450 years of cooling. Step 6 shows a planet that is too large for the tables, where the run stops with an error message that names the mass and the temperature.

With `planet.temperature_mode = "accretion"`, the planet keeps a share of the heat of its growth and of its core formation.
This heat warms the rock and the iron from the temperature of star light, and melts the rock.
[Start at the temperature after accretion](../Explanations/accretion_start.md) explains the 3 steps.

## Prerequisites

- PROTEUS installed with `bash install.sh` (see the [installation guide](../How-to/installation.md)), with the Aragog interior and the Zalmoxis structure, and its environment active (`conda activate proteus`).
- `FWL_DATA` set, and the interior data on disk. The commands below use `--offline`, which downloads nothing, so get the data first:

    ```console
    proteus get interiordata --config-path input/tutorials/tutorial_accretion_start.toml
    ```

- `tomlkit`, `pandas` and `matplotlib`; all come with `pip install -e ".[develop]"`.

Run the commands from the PROTEUS folder, and run the Python blocks in one Python session in the order of the steps.

## Step 1: the configuration

The configuration is `input/tutorials/tutorial_accretion_start.toml`.
Zalmoxis solves the structure, Aragog evolves the interior, and CALLIOPE the outgassing. The star, orbit, atmosphere, escape and chemistry are dummy modules.
These lines set the start:

```toml
[planet]
mass_tot = 1.0
temperature_mode = "accretion"
f_accretion = 0.04               # share of the accretion heat that the planet keeps
f_differentiation = 0.5          # share of the core formation heat that the planet keeps
```

`planet.tsurf_init` does not set the start temperature. It still sets the first guess of the heat flux.

## Step 2: run the planet

```console
proteus start --offline -c input/tutorials/tutorial_accretion_start.toml
```

This run took about 18 minutes. Open `proteus_00.log` in `output/tutorial_accretion_start/`.

PROTEUS computes the start 3 times. It first finds the structure of a dry planet. CALLIOPE then divides the volatiles between the mantle and the atmosphere. This changes the mass left in the interior. PROTEUS repeats the calculation twice, until the radius and surface pressure each change by less than 1 %.

Search for `Accretion start:`. The final calculation gives these temperatures.

```text
Accretion start: 1.44 MJ/kg of accretion and 1.03 MJ/kg of core formation warm 0.997 Earth masses from 271 K to 1901.1 K at 1 bar
Accretion start: 1901.1 K at 1 bar, 4834 K at the core-mantle boundary (136.8 GPa)
```

Zalmoxis solves for the radius, pressure and density along an isentrope, a profile of constant entropy. The 3 calculations need 4, 4 and 1 structure solves, respectively, to match the [temperature on the isentrope](../Explanations/accretion_start.md#step-3-the-temperature-at-depth) to within 1 K.

The log includes 2 checks of the initial structure.

- Zalmoxis can miss the target mass in an intermediate solve. PROTEUS stops if the relative mass error exceeds $10^{-6}$ at the end of a calculation. Here, the last `Newton converged` line before each reported temperature at the core-mantle boundary gives an error below that limit.
- Aragog compares the initial mantle profile with an adiabat from its pressure-temperature tables. The largest difference in the final comparison is 2.21 %, above the 1 % warning threshold. This check neither changes the profile nor stops the run. The 1 K test uses the pressure-entropy tables.

## Step 3: read the start

The columns of the first row hold the parts of the start temperature:

```python
import pandas as pd

run = pd.read_csv('output/tutorial_accretion_start/runtime_helpfile.csv', sep=r'\s+')
s = run.iloc[0]
star_light = s['T_surf_accr'] - s['DeltaT_accretion'] - s['DeltaT_differentiation']
print(f"star light               {star_light:6.0f} K")
print(f"warming, accretion       {s['DeltaT_accretion']:6.0f} K")
print(f"warming, core formation  {s['DeltaT_differentiation']:6.0f} K")
print(f"surface                  {s['T_surf_accr']:6.0f} K")
print(f"core-mantle boundary     {s['T_surf_accr'] + s['DeltaT_adiabat']:6.0f} K")
```

```text
star light                  271 K
warming, accretion          949 K
warming, core formation     681 K
surface                    1901 K
core-mantle boundary       4834 K
```

Here, `surface` means the temperature at 1 bar. The heat balance includes the heat that melts rock and iron. PROTEUS divides the temperature rise in proportion to the heat the planet keeps from accretion and from core formation.

The [equilibrium temperature](../Explanations/accretion_start.md#step-2-the-surface-temperature) from star light is 271 K here. The example on the Explanation page starts from 278 K. In this run, the orbit has an eccentricity of 0.1. The factor `orbit.s0_factor` times the cosine of the zenith angle, $0.375 \cos(48.19^\circ)$, gives about a quarter of the flux averaged over the orbit. The planetary albedo of 0.1 leaves 90 % of that light to heat the planet. The dummy atmosphere calculates reflection at the surface separately.

To recover the 271 K, subtract both temperature rises from `T_surf_accr`, as in the block above. In this example, the first row of `T_eqm` gives 278.68 K, the value for zero albedo. Multiply the unrounded value by $(1-0.1)^{1/4}$ to get 271.43 K. The last row of `T_eqm` gives this value.

## Step 4: check that the heat adds up

The columns `U_grav_undiff` and `U_grav_diff` hold the 2 energies in J, before and after the core forms.
The block compares the heat that the planet keeps with the heat that rock and iron take up between star light and the surface:

```python
import numpy as np
from proteus.config import read_config_object
from proteus.interior_energetics.accretion_start import heat_curve

config = read_config_object('input/tutorials/tutorial_accretion_start.toml')
formation = s['U_grav_diff'] - s['U_grav_undiff']
kept = (config.planet.f_accretion * s['U_grav_undiff'] + config.planet.f_differentiation * formation) / s['M_int']
temperature, heat = heat_curve(config, s['M_core'] / s['M_int'])
taken = np.interp(s['T_surf_accr'], temperature, heat) - np.interp(star_light, temperature, heat)
print(f'kept   {kept / 1e6:.4f} MJ/kg')
print(f'taken  {taken / 1e6:.4f} MJ/kg')
```

```text
kept   2.4768 MJ/kg
taken  2.4747 MJ/kg
```

The 2 values differ by about 0.08 %. The calculation above uses the masses in the first saved row. Zalmoxis supplies the core mass `M_core`. PROTEUS adds the mantle mass on the Aragog mesh to get `M_int`. This sum is about 0.07 % below the target mass of the structure solve. It changes both the heat per kilogram and the core mass fraction in the block above.

PROTEUS checks the heat balance at the start with the masses from the structure solve. It stops if the absolute difference exceeds $10^{-4}$ times the heat kept per kilogram plus 1 J/kg for round-off. This limit applies before PROTEUS calculates the mantle mass on the Aragog mesh.

## Step 5: follow the first cooling

```python
print(' time [yr]  T_magma [K]  T_cmb [K]  melt fraction')
for t in (0, 50, 100, 200, 300, 450):
    row = run.iloc[(run['Time'] - t).abs().argmin()]
    print(f"{row['Time']:10.0f} {row['T_magma']:12.0f} {row['T_cmb']:10.0f} {row['Phi_global']:14.3f}")
```

```text
 time [yr]  T_magma [K]  T_cmb [K]  melt fraction
         0         1905       4844          0.194
        52         1774       4843          0.188
       102         1756       4843          0.185
       200         1725       4844          0.178
       306         1710       4844          0.172
       450         1691       4844          0.165
```

Most of the early temperature drop occurs at the top of the mantle. The surface cools by 214 K in 450 years. The temperature at the core-mantle boundary first falls and then rises. Its final value is 0.45 K below its initial value.

Why do the first temperatures in this table differ from Step 3?

- At the top of the mantle, the temperature is 1905 K under about 1210 bar of atmosphere. Step 3 gives 1901 K at 1 bar. Temperature rises with pressure along the isentrope.
- At the core-mantle boundary, the first row gives 4844 K. Step 3 gives 4834 K on the isentrope. Aragog starts with an [entropy gradient](../Explanations/accretion_start.md#what-the-balance-leaves-out) set by `planet.ini_dsdr`.

The block plots the temperature against the pressure in the mantle, for the first and the last snapshot, and saves the figure as `output/tutorial_accretion_start/mantle.png`:

```python
import glob

import matplotlib.pyplot as plt
import netCDF4

def year(name):
    """Time of a snapshot in yr; 450p000_int.nc holds 450.000 yr."""
    return float(name.split('/')[-1].split('_')[0].replace('p', '.'))

files = sorted(glob.glob('output/tutorial_accretion_start/data/*_int.nc'), key=year)
fig, ax = plt.subplots(figsize=(6, 4.5))
for name in (files[0], files[-1]):
    with netCDF4.Dataset(name) as data:
        ax.plot(data['pres_s'][:], data['temp_s'][:], label=f'{year(name):.0f} yr')
ax.set(xlabel='Pressure [GPa]', ylabel='Temperature [K]')
ax.legend()
fig.savefig('output/tutorial_accretion_start/mantle.png', dpi=150)
```

## Step 6: a planet that is too large

The heat curve at 1 bar ends near 4870 K. With the same shares of heat, a planet of 6 Earth masses would start above this limit. The block writes a copy of the configuration for this planet.

```python
import tomlkit

cfg = tomlkit.parse(open('input/tutorials/tutorial_accretion_start.toml').read())
cfg['params']['out']['path'] = 'tutorial_accretion_large'
cfg['planet']['mass_tot'] = 6.0
open('output/tutorial_accretion_large.toml', 'w').write(tomlkit.dumps(cfg))
```

```console
proteus start --offline -c output/tutorial_accretion_large.toml
```

The run stops with an error before the first structure solve. The last line of the output gives the required temperature and the upper limit of the heat curve.

```text
proteus.interior_energetics.common.InitialConditionError: planet.temperature_mode = 'accretion' has no start for 6.000 Earth masses of rock and iron: 8.19 MJ/kg heat the planet to 5029 K, above the end of the tables at 4868 K
```

## Step 7: try it yourself

Start each experiment from the configuration in Step 1. Change one value at a time.

- Set `f_accretion = 0.08`. The planet now keeps 8 % of the heat of accretion instead of 4 %. The temperature at 1 bar rises to 2665 K.
- Set `orbit.semimajoraxis = 0.1` to move the planet to 0.1 au. The equilibrium temperature rises from 271 K to 858 K. The temperature at 1 bar rises by only 280 K, to 2181 K. Compare the slopes of the heat curve in Step 4 over these 2 temperature ranges. A steeper curve means that the same temperature rise takes more heat.

## Where to go next

- [Start at the temperature after accretion](../Explanations/accretion_start.md): the method, the comparison with published temperatures and the limits.
- [Validation of the start](../Validation/interior_energetics/accretion_start.md): the checks against other tables and against the paper.
- [Initial thermal conditions](../How-to/usage_initial_conditions.md): the other ways to start a run.
