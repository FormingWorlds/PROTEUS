# The core temperature of the structure solve

This tutorial shows how the core temperature sets the core of the Zalmoxis structure.
You run the same planet twice: once with the core as part of the mantle energy balance, and once with its own energy budget.
Then you read which temperature each structure update gave the core, and how the core radius and the central pressure follow it.
A last section repeats the second run with a pressure law for pure liquid iron.

Each Zalmoxis solve with a mantle temperature profile takes the temperature of its core nodes from a core temperature table: pressure and temperature pairs on the core adiabat. At each structure update, the adiabat goes through one of 2 temperatures:

- `T_cmb`, the core-mantle boundary (CMB) temperature of the run, in the first run below;
- the temperature of the live core, in the second run, where the core has its own energy budget.

The solve at the start (the rows at 0 yr) uses the deepest mantle temperature instead.
A hotter core is less dense, so it is larger and the central pressure is lower.
[The core temperature in the structure solve](../Explanations/model.md#the-core-temperature-in-the-structure-solve) explains the rule.

!!! note "Settings of the example results"
    The numbers below are from the configurations of the steps as they are, so the oxygen fugacity follows from the oxygen budget (`planet.fO2_source = "from_O_budget"`, the default).
    The runs used Aragog, Zalmoxis and CALLIOPE 26.12.28 and the PALEOS v2 tables.

## Prerequisites

- PROTEUS installed with `bash install.sh` (see the [installation guide](../How-to/installation.md)), with the Aragog interior and the Zalmoxis structure, and its environment active (`conda activate proteus`).
- `FWL_DATA` set, and the interior data on disk: the equation of state (EOS) tables and the melting curves. Both runs below use `--offline`, which downloads nothing, so get the data first with `proteus get interiordata --config-path input/tutorials/tutorial_core_table.toml`.
- `tomlkit` and `pandas`; both come with `pip install -e ".[develop]"`.

Run the commands from the PROTEUS folder. Run the Python blocks in one Python session, in the order of the steps.
Allow several minutes per run on a workstation.

## Step 1: the configuration

The configuration is `input/tutorials/tutorial_core_table.toml`.
An Earth-mass planet starts fully molten, on the coolest adiabat above the liquidus (`temperature_mode = "liquidus_super"`).
Zalmoxis computes the structure of a PALEOS mantle and an iron core.
The core accounts for 32.5 % of the dry interior mass (`core_frac = 0.325`, `core_frac_mode = "mass"`).
Aragog evolves the interior and CALLIOPE computes the outgassing.
The star, orbit, atmosphere, escape and chemistry use dummy modules.
The run stops at 450 yr.
At 102 yr the adaptive step limit (`dt.maximum + dt.maximum_rel * Time`) is 152 yr, so the 80 yr step to 182 yr is allowed.
With `update_interval = 100.0`, PROTEUS checks at the end of each time step whether at least 100 yr have passed since the last structure update or failed attempt.
The other triggers (`update_dphi_abs`, `update_dtmagma_frac`, `update_dw_comp_abs`) are set to 0.999 and do not start an update here.
In the first run Zalmoxis updates the structure at 102, 246 and 371 yr ([Structure-interior coupling](../Explanations/model.md#structure-interior-coupling)).
The last row in Step 4 gives the temperature at 450 yr but the radius and pressure at the last update.

```toml
[interior_struct.zalmoxis]
update_interval = 100.0

[interior_energetics.aragog]
core_bc = "energy_balance"
```

With `core_bc = "energy_balance"` the core is part of the energy balance at the base of the mantle, and the table goes through the `T_cmb` of the run.

## Step 2: run the planet

```console
proteus start --offline -c input/tutorials/tutorial_core_table.toml
```

The output goes to `output/tutorial_core_table/`.

## Step 3: run the same planet with a core energy budget

With `core_bc = "core_module"` the core has its own energy budget, and the table goes through the temperature of that core.
The block writes a copy of the configuration with this setting and its own output folder:

```python
import tomlkit

cfg = tomlkit.parse(open('input/tutorials/tutorial_core_table.toml').read())
cfg['params']['out']['path'] = 'tutorial_core_table_cm'
cfg['interior_energetics']['aragog']['core_bc'] = 'core_module'
open('input/tutorials/tutorial_core_table_cm.toml', 'w').write(tomlkit.dumps(cfg))
```

```console
proteus start --offline -c input/tutorials/tutorial_core_table_cm.toml
```

## Step 4: read the structure updates

The block prints the start, each structure update and the last row of both runs.
`struct_core_T_used` is 1 when the solve took its core temperature from the table, and `struct_core_T_excess` is how far the core nodes lie past the pressures of the table, as a part of its pressure range.

```python
import pandas as pd

for name in ('tutorial_core_table', 'tutorial_core_table_cm'):
    h = pd.read_csv(f'output/{name}/runtime_helpfile.csv', sep=r'\s+')
    updates = h[h['R_core'].diff() != 0]
    print(name)
    print(f'{"t [yr]":>8} {"T_cmb [K]":>10} {"R_core [km]":>12} {"P_center [GPa]":>15} {"used":>5} {"excess":>7}')
    for _, row in pd.concat([updates, h.tail(1)]).drop_duplicates().iterrows():
        print(
            f'{row["Time"]:8.0f} {row["T_cmb"]:10.1f} {row["R_core"] / 1e3:12.1f} '
            f'{row["P_center"] / 1e9:15.2f} {row["struct_core_T_used"]:5.0f} {row["struct_core_T_excess"]:7.4f}'
        )
```

```text
tutorial_core_table
  t [yr]  T_cmb [K]  R_core [km]  P_center [GPa]  used  excess
       0     6247.1       3356.5          344.48     1  0.0000
     102     6064.0       3352.6          346.19     1  0.0074
     246     5866.7       3347.3          348.51     1  0.0101
     371     5725.0       3343.1          350.58     1  0.0090
     450     5717.2       3343.1          350.58     1  0.0090
tutorial_core_table_cm
  t [yr]  T_cmb [K]  R_core [km]  P_center [GPa]  used  excess
       0     6248.1       3356.5          344.48     1  0.0000
     102     6245.6       3356.3          345.04     1  0.0024
     220     6240.8       3355.2          345.91     1  0.0038
     347     6228.2       3353.5          347.20     1  0.0057
     450     6219.4       3352.4          348.07     1  0.0038
```

## Step 5: compare the 2 cores

Every recorded structure uses the core temperature table.
On the saved rows, the largest pressure excess is 0.0101 of the table range.
The initial iterations can give larger excesses in the log. PROTEUS stops a solve above 0.1.

At 450 yr the CMB is 502 K hotter with a separate core energy budget (6219.4 against 5717.2 K).
With `"energy_balance"` the core cools with the base of the mantle and shrinks by 13.3 km over the 3 updates.

The unrounded final rows give the hotter core a radius 9.2 km larger and a central pressure 2.5 GPa lower.
These differences also reflect the times of the last structure updates.
The run with a separate core budget updates the structure at 450 yr.
The first run still uses the structure at 371 yr.

## The pressure law for pure iron

The results above use the default `adiabat_mode = "exact"`, with a constant expansion coefficient.
With `"power_law"` the core temperature follows a power of the pressure plus a shift.
This block writes a copy of the configuration from Step 3 with that law and its own output folder:

```python
cfg = tomlkit.parse(open('input/tutorials/tutorial_core_table_cm.toml').read())
cfg['params']['out']['path'] = 'tutorial_core_table_power'
cfg['interior_energetics']['aragog']['core_module'] = {
    'adiabat_mode': 'power_law',
    'adiabat_exponent': 0.37,
    'adiabat_pressure_shift': 2.1e10,  # Pa
}
open('input/tutorials/tutorial_core_table_power.toml', 'w').write(tomlkit.dumps(cfg))
```

```console
proteus start --offline -c input/tutorials/tutorial_core_table_power.toml
```

The exponent and the shift in the block are the defaults, a fit to pure liquid iron.
The local exponent $d\ln T/d\ln P$, the slope of temperature against pressure on log scales, rises from 0.31 at the CMB of this planet (115 GPa) to 0.35 at its centre (342 GPa).
Because `core_bc = "core_module"`, the law sets both the structure table and the core energy budget ([temperature law](../Explanations/model.md#how-pressure-sets-the-core-temperature)).

To read the run, replace the names in the first line of the loop of Step 4 by `('tutorial_core_table_power',)`:

```text
tutorial_core_table_power
  t [yr]  T_cmb [K]  R_core [km]  P_center [GPa]  used  excess
       0     6242.8       3362.3          342.15     1  0.0000
     102     6240.4       3362.2          342.68     1  0.0024
     220     6239.9       3361.2          343.55     1  0.0038
     347     6231.9       3359.5          344.84     1  0.0057
     450     6229.3       3358.4          345.70     1  0.0038
```

Compare this with `tutorial_core_table_cm` in Step 4.

| Quantity | `"exact"` | `"power_law"` |
|---|---|---|
| Core radius at 0 yr [km] | 3356.5 | 3362.3 |
| Central pressure at 0 yr [GPa] | 344.48 | 342.15 |
| Cooling of the core from 0 to 450 yr [K] | 29 | 14 |
| Heating at the first 3 structure updates, sum [K] | 20 | 35 |

The pressure law gives a hotter centre for the same CMB temperature, so the core is less dense: its radius is larger and its central pressure lower.

Most of the difference in the cooling comes from the structure updates.
At each update the CMB pressure rises and compresses the core, which heats it.
The log gives this heating in the lines `core across the structure update`.
PROTEUS applies the heating at the next interior step, so the update at 450 yr does not show in `T_cmb`.

## Where to go next

- [The core temperature in the structure solve](../Explanations/model.md#the-core-temperature-in-the-structure-solve): the rule and its limits.
- [Core temperature in the structure solve](../Validation/interior_struct/core_temperature.md): the checks of the structure table and of the pressure law.
- [Core evolution](../How-to/usage_core_evolution.md): the settings of `core_bc = "core_module"`.
