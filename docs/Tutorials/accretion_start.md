# Start at the temperature after accretion

How hot is a planet when its growth ends, and how do you start a run from there? The start temperature sets how long the magma ocean lives. This tutorial runs a planet of 1 Earth mass that starts as hot as its growth made it. You read where the start heat comes from, check that it adds up, and follow the first 450 years of cooling. A last step shows a planet that is too large for the tables, where the run stops with an error message that names the mass and the temperature.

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

The run took 18 minutes on a workstation. Most of this time is the solve of the start.

The output goes to `output/tutorial_accretion_start/`. The log names the start:

```text
Accretion start: 1.44 MJ/kg of accretion and 1.03 MJ/kg of core formation warm 0.997 Earth masses from 300 K to 1911.2 K at 1 bar
Accretion start: 1911.2 K at 1 bar, 4843 K at the core-mantle boundary (136.7 GPa)
```

PROTEUS computes the start 3 times: once for the dry planet, and then again each time the volatiles change the mass of the rock. Each time takes several solves of the structure.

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
star light                  300 K
warming, accretion          938 K
warming, core formation     673 K
surface                    1911 K
core-mantle boundary       4843 K
```

The heat of melting is in these numbers, and the 2 warmings share the total warming in the ratio of the 2 heats.
Star light gives this planet 300 K, and not the 278 K of the page that explains the start. This configuration has an albedo of 0.1, an eccentricity of 0.1 and the default `orbit.s0_factor` of 0.375.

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
kept   2.4767 MJ/kg
taken  2.4747 MJ/kg
```

The 2 values agree to 0.1 %. They are not equal here because `M_int` and `M_core` in the file come from the mesh of Aragog, which holds 0.07 % less rock than the structure solve. PROTEUS makes the same check at the start of each run with the masses of the structure solve. It stops the run when the 2 heats differ by more than $10^{-4}$ of the kept heat.

## Step 5: follow the first cooling

```python
print(' time [yr]  T_magma [K]  T_cmb [K]  melt fraction')
for t in (0, 50, 100, 200, 300, 450):
    row = run.iloc[(run['Time'] - t).abs().argmin()]
    print(f"{row['Time']:10.0f} {row['T_magma']:12.0f} {row['T_cmb']:10.0f} {row['Phi_global']:14.3f}")
```

```text
 time [yr]  T_magma [K]  T_cmb [K]  melt fraction
         0         1915       4854          0.204
        52         1780       4853          0.198
       102         1762       4853          0.194
       200         1731       4853          0.187
       306         1715       4853          0.181
       450         1699       4853          0.175
```

The surface cools by 216 K in 450 years, and the core-mantle boundary by 1 K: the mantle loses its heat from the top. The first row is slightly hotter than the start of step 3 at both ends of the mantle:

- At the surface, 1915 K against 1911 K. The planet now lies under an atmosphere of about 1150 bar, and the temperature rises with pressure along the isentrope.
- At the core-mantle boundary, 4854 K against 4843 K. `planet.ini_dsdr` makes the start of Aragog 11 K hotter ([what the balance leaves out](../Explanations/accretion_start.md#what-the-balance-leaves-out)).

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

The rock tables end near 4870 K at 1 bar. A planet of 6 Earth masses keeps more heat than that.
The block writes a copy of the configuration for this planet:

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

The run stops after about 1 minute, before the first structure solve. The last line of its output is:

```text
proteus.interior_energetics.common.InitialConditionError: planet.temperature_mode = 'accretion' has no start for 6.000 Earth masses of rock and iron: 8.19 MJ/kg heat the planet to 5039 K, above the end of the tables at 4868 K
```

## Step 7: try it yourself

- Set `f_accretion = 0.08`: the planet keeps twice the heat of accretion, and the surface starts at about 2680 K.
- Set `orbit.semimajoraxis = 0.1`: star light then warms the planet to 948 K instead of 300 K, but the surface starts only 320 K hotter. Molten rock takes up more heat per kelvin than cold rock.

## Where to go next

- [Start at the temperature after accretion](../Explanations/accretion_start.md): the method, the comparison with published temperatures and the limits.
- [Validation of the start](../Validation/interior_energetics/accretion_start.md): the checks against other tables and against the paper.
- [Initial thermal conditions](../How-to/usage_initial_conditions.md): the other ways to start a run.
