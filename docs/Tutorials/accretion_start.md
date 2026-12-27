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

The model reported a runtime of 18 minutes on 1 CPU core.

The output goes to `output/tutorial_accretion_start/`. These 2 messages from the final start calculation give the temperatures after the exchange of volatiles with the atmosphere.

```text
Accretion start: 1.44 MJ/kg of accretion and 1.03 MJ/kg of core formation warm 0.997 Earth masses from 271 K to 1901.1 K at 1 bar
Accretion start: 1901.1 K at 1 bar, 4834 K at the core-mantle boundary (136.8 GPa)
```

PROTEUS computes the start 3 times in this run. It first solves for a dry planet, then repeats the calculation twice as the mass of the rock changes. The 3 calculations take 4, 4 and 1 structure solves on the isentrope, respectively.

Zalmoxis can warn about the mass error in an intermediate solve. Check the last `Newton converged` line before each reported start. Here the relative mass error is below $10^{-6}$ in all 3 cases.

Aragog also compares the initial mantle profile with an adiabat from the pressure-temperature tables. The largest relative difference in the final comparison is 2.21 %, above the 1 % warning threshold. This comparison uses a different set of tables from the [check on the isentrope](../Explanations/accretion_start.md).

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

Some of the retained heat melts rock and iron. PROTEUS divides the temperature rise between accretion and core formation in proportion to the heat retained from each process.
The absorbed starlight gives an equilibrium temperature of 271 K. The calculation uses the planetary albedo of 0.1. The dummy atmosphere treats reflection at the surface separately. The orbital eccentricity is 0.1, the zenith angle is 48.19 degrees and `orbit.s0_factor` is 0.375.

Use the difference in the block above to recover the temperature that enters the heat balance. The column `T_eqm` records the stellar update during the run, which can differ from the value at the start.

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

The 2 values agree to 0.1 %. The file gives `M_int` and `M_core` on the Aragog mesh. Its interior mass is about 0.07 % below the target of the structure solve. PROTEUS makes the same check at the start of each run with the masses of the structure solve. It stops the run if the difference exceeds $10^{-4}$ of the retained heat plus 1 J/kg for round-off.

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

In 450 years the surface cools by 214 K. The core-mantle boundary cools by 0.45 K between the first and last rows. Both temperatures at the boundary round to 4844 K. The first row is slightly hotter than the start of step 3 at both ends of the mantle:

- At the surface, 1905 K against 1901 K. The planet now lies under an atmosphere of about 1210 bar, and the temperature rises with pressure along the isentrope.
- At the core-mantle boundary, 4844 K against 4834 K. The initial entropy gradient `planet.ini_dsdr` gives Aragog a temperature about 10 K higher ([what the balance leaves out](../Explanations/accretion_start.md#what-the-balance-leaves-out)).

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

The heat balance fails before the first structure solve. The last line gives the required temperature and the upper limit of the tables.

```text
proteus.interior_energetics.common.InitialConditionError: planet.temperature_mode = 'accretion' has no start for 6.000 Earth masses of rock and iron: 8.19 MJ/kg heat the planet to 5029 K, above the end of the tables at 4868 K
```

## Step 7: try it yourself

- Set `f_accretion = 0.08`: the planet retains twice the fraction of accretion heat. The temperature at 1 bar rises to 2665 K.
- Set `orbit.semimajoraxis = 0.1`: the equilibrium temperature rises from 271 K to 858 K. The temperature at 1 bar rises by only 280 K, to 2181 K. Molten rock takes up more heat per kelvin than cold rock.

## Where to go next

- [Start at the temperature after accretion](../Explanations/accretion_start.md): the method, the comparison with published temperatures and the limits.
- [Validation of the start](../Validation/interior_energetics/accretion_start.md): the checks against other tables and against the paper.
- [Initial thermal conditions](../How-to/usage_initial_conditions.md): the other ways to start a run.
