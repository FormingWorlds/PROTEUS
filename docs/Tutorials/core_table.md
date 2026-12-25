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

!!! note "Oxygen in the example results"
    The numbers below are from runs with the oxygen fugacity held at IW+2 (2 log10 units above the iron-wüstite buffer).
    The tutorial configuration uses the oxygen budget, so the offset can change.
    To compare numbers, set `planet.fO2_source = "user_constant"` in the configuration before Step 2; the copies in the later steps keep it.
    The results are from Aragog 26.12.22 and the PALEOS v2 tables, with the [mixing flux](../Explanations/model.md#how-eddies-move-heat-through-a-mush) on. It is off by default: set `interior_energetics.trans_mixing = true` as well to compare numbers.

## Prerequisites

- PROTEUS installed with `bash install.sh` (see the [installation guide](../How-to/installation.md)), with the Aragog interior and the Zalmoxis structure, and its environment active (`conda activate proteus`).
- `FWL_DATA` set, and the interior data on disk: the equation of state (EOS) tables and the melting curves. Both runs below use `--offline`, which downloads nothing, so get the data first with `proteus get interiordata --config-path input/tutorials/tutorial_core_table.toml`.
- `tomlkit` and `pandas`; both come with `pip install -e ".[develop]"`.

Run the commands from the PROTEUS folder. Run the Python blocks in one Python session, in the order of the steps.
Each run took 6 to 8 minutes on a workstation.

## Step 1: the configuration

The configuration is `input/tutorials/tutorial_core_table.toml`.
An Earth-mass planet starts fully molten, on the coolest adiabat above the liquidus (`temperature_mode = "liquidus_super"`).
Zalmoxis solves the structure with a PALEOS mantle and an iron core, Aragog evolves the interior, and CALLIOPE the outgassing; the star, orbit, atmosphere, escape and chemistry are dummy modules.
The run stops at 450 yr. `update_interval = 100.0` is the ceiling of the structure update triggers ([Structure-interior coupling](../Explanations/model.md#structure-interior-coupling)). The configuration sets the other triggers (`update_dphi_abs`, `update_dtmagma_frac`, `update_dw_comp_abs`) to 0.999, so in this run only the ceiling starts an update. PROTEUS checks the triggers once per time step, so an update falls at the first step that ends 100 yr or more after the last structure update, or after a failed or rejected re-solve: in this run at 102, 220, 347 and 450 yr (Step 4).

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
       0     5848.8       4061.4          447.43     1  0.0000
     102     5665.7       4056.2          449.70     1  0.0063
     220     5498.3       4050.8          452.09     1  0.0066
     347     5341.3       4045.5          454.53     1  0.0067
     450     5324.3       4044.0          455.47     1  0.0026
tutorial_core_table_cm
  t [yr]  T_cmb [K]  R_core [km]  P_center [GPa]  used  excess
       0     5850.1       4061.4          447.43     1  0.0000
     102     5847.7       4061.0          447.94     1  0.0014
     220     5841.4       4059.9          448.71     1  0.0022
     338     5830.1       4058.4          449.72     1  0.0028
     450     5820.1       4057.3          450.44     1  0.0020
```

## Step 5: compare the 2 cores

Every solve used the table, and the core nodes lie at most 0.0067 of its pressure range past it; PROTEUS stops a solve above 0.1.

The core with its own energy budget cools slowly: after 450 yr it is 496 K hotter than the core in the mantle energy balance (5820.1 against 5324.3 K).
The hotter core is less dense, so its radius is 13.3 km larger and its central pressure 5.0 GPa lower.
With `"energy_balance"` the core cools with the base of the mantle, and the core shrinks by 17.4 km over the 4 updates.

The rows between updates keep the structure of the last update, so `R_core` and `P_center` change only at the update rows.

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
The local exponent $d\ln T/d\ln P$, the slope of temperature against pressure on log scales, rises from 0.30 at the CMB of this planet (88 GPa) to 0.35 at its centre (442 GPa).
Because `core_bc = "core_module"`, the law sets both the structure table and the core energy budget ([temperature law](../Explanations/model.md#how-pressure-sets-the-core-temperature)).

To read the run, replace the names in the first line of the loop of Step 4 by `('tutorial_core_table_power',)`:

```text
tutorial_core_table_power
  t [yr]  T_cmb [K]  R_core [km]  P_center [GPa]  used  excess
       0     5839.1       4074.1          442.03     1  0.0000
     102     5836.9       4073.7          442.51     1  0.0014
     220     5835.5       4072.7          443.27     1  0.0022
     338     5829.3       4071.2          444.30     1  0.0029
     450     5825.5       4070.1          445.00     1  0.0020
```

Compare this with `tutorial_core_table_cm` in Step 4.

| Quantity | `"exact"` | `"power_law"` |
|---|---|---|
| Core radius at 0 yr [km] | 4061.4 | 4074.1 |
| Central pressure at 0 yr [GPa] | 447.43 | 442.03 |
| Cooling of the core from 0 to 450 yr [K] | 30 | 14 |
| Heating at the first 3 structure updates, sum [K] | 14 | 29 |

The pressure law gives a hotter centre for the same CMB temperature, so the core is less dense: its radius is larger and its central pressure lower.

Most of the difference in the cooling comes from the structure updates.
At each update the CMB pressure rises and compresses the core, which heats it.
The log gives this heating in the lines `core across the structure update`.
PROTEUS applies the heating at the next interior step, so the update at 450 yr does not show in `T_cmb`.

## Where to go next

- [The core temperature in the structure solve](../Explanations/model.md#the-core-temperature-in-the-structure-solve): the rule and its limits.
- [Core temperature in the structure solve](../Validation/interior_struct/core_temperature.md): the checks of the structure table and of the pressure law.
- [Core evolution](../How-to/usage_core_evolution.md): the settings of `core_bc = "core_module"`.
