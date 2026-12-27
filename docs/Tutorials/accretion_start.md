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

The example took about 18 minutes with 1 CPU allocated. Open `output/tutorial_accretion_start/proteus_00.log`.

In this example, PROTEUS first computes the start for 1 Earth mass of rock and iron. It then accounts for the volatile inventory. With `interior_struct.zalmoxis.dry_mantle = true`, the structure calculation excludes all volatiles, including those dissolved in the mantle. That leaves 0.997 Earth masses of rock and iron.

In each of 2 further calculations, CALLIOPE divides the volatiles between the mantle and the atmosphere, then Zalmoxis recomputes the structure. After the second, the radius and surface pressure each change by less than 1 %.

Search for `Accretion start:`. Here are 2 lines from the final calculation, with the intervening messages omitted.

```text
Accretion start: 1.44 MJ/kg of accretion and 1.03 MJ/kg of core formation warm 0.997 Earth masses from 271 K to 1901.1 K at 1 bar
Accretion start: 1901.1 K at 1 bar, 4834 K at the core-mantle boundary (136.8 GPa)
```

After a preliminary structure solve, Zalmoxis adjusts the pressure and density until the temperature profile matches an [isentrope](../Explanations/accretion_start.md#step-3-the-temperature-at-depth), a profile of constant entropy, to within 1 K. Count the numbered solves in the log. The first calculation takes 4, the next takes 4 and the last takes 1.

Two warnings need care.

- **Mass.** Zalmoxis can warn about a mass error during a solve. Find the last `Newton converged` line before each reported temperature at the core-mantle boundary. In all 3 cases, the relative mass error `dM/M` is below $10^{-6}$. PROTEUS stops if the final error exceeds this limit.
- **Temperature.** The match within 1 K uses the same pressure-entropy tables as Aragog. PROTEUS also compares the initial Aragog profile with an adiabat that Zalmoxis computes from the PALEOS pressure-temperature tables. The largest relative temperature difference in the final comparison is 2.21 %, above the 1 % warning threshold. This comparison checks agreement between the profiles. It neither changes the start nor stops the run.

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

Here, `surface` means 1 bar. The heat balance includes the heat needed to melt rock and iron. PROTEUS divides the rise from 271 K to 1901 K between accretion and core formation in proportion to the heat the planet keeps from each.

The [equilibrium temperature](../Explanations/accretion_start.md#step-2-the-surface-temperature) depends on the stellar flux averaged over the orbit. In this example, the eccentricity is 0.1. The factor `orbit.s0_factor` times the cosine of the zenith angle is $0.375\cos(48.19^\circ) \simeq 0.25$. For the start, the planetary albedo of 0.1 leaves 90 % of this quarter of the flux. During the run, the dummy atmosphere also reflects 10 % of the remainder at the surface.

Use `star_light` above to recover the start value. In this run, the first stellar update in the time loop precedes the atmosphere step that sets the albedo. The first row therefore records `T_eqm` for zero albedo (278.68 K), even though the same row already lists `albedo_pl = 0.1`. The start calculation uses the configured albedo, as does the last row. Both give 271.43 K.

The dry example on the [Explanation page](../Explanations/accretion_start.md) prescribes 278 K and a core mass fraction of 0.32. This tutorial uses 0.325 and includes volatiles.

## Step 4: check that the heat adds up

The columns `U_grav_undiff` and `U_grav_diff` give the gravitational binding energies in J before and after the core forms. The heat curve gives the heat content per kilogram of rock and iron as a function of temperature at 1 bar. Use it to compare the heat the planet keeps with the heat needed to reach 1901 K.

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

The 0.08 % difference comes from the masses in this calculation. The energies belong to the target mass of the structure solve. The block divides them by `M_int` in the first saved row. This is the sum of the core mass `M_core` from Zalmoxis and the mantle mass that Aragog computes on its mesh. The sum is about 0.07 % below the target (`M_target` in the log). That changes both the heat per kilogram and the core mass fraction used for the heat curve.

PROTEUS checks the balance before this change of mass, with the masses from the structure solve. For a heat input $q$ in J/kg, the run stops if the absolute difference exceeds $(10^{-4} q + 1)$ J/kg. The extra 1 J/kg allows for round-off.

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

The top of the mantle (`T_magma`) cools by 214 K in 450 years. The temperature at the core-mantle boundary (`T_cmb`) first falls and then rises. Before rounding, its final value is 0.45 K below its initial value.

Compare the first row with the temperatures in Step 3.

- At the top of the mantle, the temperature is 1905 K under about 1210 bar of atmosphere. Step 3 gives 1901 K at 1 bar. Temperature rises with pressure along the isentrope.
- At the core-mantle boundary, the first row gives 4844 K against 4834 K on the isentrope. Aragog adds a small [entropy gradient](../Explanations/accretion_start.md#what-the-balance-leaves-out) set by `planet.ini_dsdr`. Here, entropy increases with depth, which raises the temperature of the deep mantle at a given pressure.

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

A planet of 6 Earth masses keeps enough heat to reach 5029 K at 1 bar. The heat curve in Step 4 covers this temperature, but the pressure-entropy tables for this planet end at 4868 K at 1 bar. PROTEUS cannot follow the isentrope from 5029 K into the mantle.

Write a copy of the configuration for this planet.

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

The run stops before the first structure solve. The last line of the output gives the required temperature and the limit of the pressure-entropy tables.

```text
proteus.interior_energetics.common.InitialConditionError: planet.temperature_mode = 'accretion' has no start for 6.000 Earth masses of rock and iron: 8.19 MJ/kg heat the planet to 5029 K, above the end of the tables at 4868 K
```

## Step 7: try it yourself

A new run clears its output folder. For each experiment, copy the configuration from Step 1 and give the copy a new `params.out.path`, as in Step 6. Change 1 physical setting in each copy. Run the command from Step 2 with the path to that copy.

- Set `planet.f_accretion = 0.08`. The planet now keeps 8 % of the heat of accretion instead of 4 %. The temperature at 1 bar rises to 2665 K.
- Set `orbit.semimajoraxis = 0.1` to move the planet to 0.1 au. The equilibrium temperature rises from 271 K to 858 K. The temperature at 1 bar rises by only 280 K, to 2181 K.

The closer orbit leaves the heat from growth and core formation nearly unchanged. The same extra heat gives a smaller temperature rise in the hot mixture. To check this with the arrays from Step 4, evaluate `np.interp([271, 858, 1901, 2181], temperature, heat)`. The first pair spans nearly as much heat per kilogram as the last pair, over a wider temperature interval.

## Where to go next

- [Start at the temperature after accretion](../Explanations/accretion_start.md): the method, the comparison with published temperatures and the limits.
- [Validation of the start](../Validation/interior_energetics/accretion_start.md): the checks against other tables and against the paper.
- [Initial thermal conditions](../How-to/usage_initial_conditions.md): the other ways to start a run.
