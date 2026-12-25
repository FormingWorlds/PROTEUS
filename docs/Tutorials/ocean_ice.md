# Ice below a deep ocean

This tutorial cools an Earth-mass planet with 120 Earth oceans of water until its ocean freezes from below.
You run the planet once, find the row on which the ice starts, and see how the ocean and the ice share the water.

After each atmosphere step PROTEUS splits the water that AGNI condensed at the surface into a liquid ocean and the high-pressure ice below it.
The split is a report: it changes no other result of the run.
[Ocean and high-pressure ice in condensed water](../Explanations/water_layer.md) explains why a deep ocean freezes at its base.

## Prerequisites

- PROTEUS installed with `bash install.sh` (see the [installation guide](../How-to/installation.md)), with AGNI, and its environment active (`conda activate proteus`).
- `FWL_DATA` set, with the PALEOS water table in it. The table has 240 MB. The structure module Zalmoxis uses it too, so it can be there already. This command fetches it if it is missing:

```console
fwl-io fetch --key interior.eos.paleos_h2o
```

- `pandas` and `matplotlib`; both come with PROTEUS.

Run the commands from the PROTEUS folder. Run the Python blocks in one Python session, in the order of the steps.
The numbers on this page come from a run with CALLIOPE 26.12.23.

## Step 1: the configuration

The configuration is `input/tutorials/tutorial_ocean_ice.toml`.
A solid Earth-mass planet at 5 AU starts at 420 K with 120 Earth oceans of water and $1.4 \times 10^{20}$ kg of carbon.
AGNI uses grey opacities and a prescribed temperature profile, so the run takes about 1 to 2 minutes.
Two settings matter for the ocean:

```toml
[outgas]
    fO2_shift_IW = 8           # oxidised, so that the carbon is CO2 and not CH4
    water_layer  = "report"    # the default: split the condensed water into ocean and ice
```

The dummy interior has 1 temperature for the whole planet, so the planet does not cool at the pace of a real one.

## Step 2: run the planet

```console
proteus start --offline -c input/tutorials/tutorial_ocean_ice.toml
```

The output goes to `output/tutorial_ocean_ice/`. On the first row with ice the log has this warning, and it does not come again in the same run:

```text
Ice would form below the ocean: 1.33e+22 kg, 17.3 km thick, from 3 GPa and 431 K. PROTEUS only reports this ice: the interior, the outgassing and the heat flow do not see it.
```

## Step 3: find the start of the ice

`water_state` is 2 for an ocean down to the rock and 3 for ice below an ocean.

```python
import pandas as pd

h = pd.read_csv('output/tutorial_ocean_ice/runtime_helpfile.csv', sep=r'\s+')
ice = h[h['water_state'] == 3]
liquid, end = h.loc[ice.index[0] - 1], h.iloc[-1]
print(f'last row without ice: {liquid["Time"] / 1e6:.2f} Myr, sea surface {liquid["T_surf"]:.1f} K')
for name, row in (('first row with ice', ice.iloc[0]), ('last row', end)):
    print(
        f'{name}: {row["Time"] / 1e6:.2f} Myr, sea surface {row["T_surf"]:.1f} K, '
        f'ice from {row["P_ice_top"] / 1e9:.2f} GPa and {row["T_ice_top"]:.0f} K, '
        f'{row["D_ice_layer"] / 1e3:.1f} km thick'
    )
```

```text
last row without ice: 0.65 Myr, sea surface 344.6 K
first row with ice: 0.74 Myr, sea surface 335.8 K, ice from 3.00 GPa and 431 K, 17.3 km thick
last row: 1.50 Myr, sea surface 279.1 K, ice from 1.16 GPa and 309 K, 144.5 km thick
```

The ice starts at the rock.
The pressure is highest there, and because the rows are up to 0.11 Myr apart, the first row with ice already has a thick layer.
When the sea surface cools, the top of the ice moves up to a lower pressure and the ice becomes thicker.

## Step 4: compare the ocean and the ice

The columns hold the hydrogen and the oxygen of each layer, so the water of a layer is the sum of 2 columns:

```python
ocean = h['H_kg_ocean'] + h['O_kg_ocean']
frozen = h['H_kg_ice'] + h['O_kg_ice']
earth_ocean = 1.39e21  # [kg]
print(f'last row: {ocean.iloc[-1] / earth_ocean:.1f} Earth oceans of liquid water, '
      f'{frozen.iloc[-1] / earth_ocean:.1f} of ice')
print(f'weight of the gas {end["P_gas"]:.0f} bar, of the gas, the ocean and the ice {end["P_surf"]:.0f} bar')
print(f'share of the water that is vapour: {1 - (ocean + frozen).iloc[-1] / end["H2O_kg_atm"]:.1e}')
```

```text
last row: 42.9 Earth oceans of liquid water, 76.6 of ice
weight of the gas 106 bar, of the gas, the ocean and the ice 33992 bar
share of the water that is vapour: 2.6e-07
```

The interior and the chemistry see only `P_surf`, the weight of the gas, the ocean and the ice.

## Step 5: plot the run

```python
import matplotlib.pyplot as plt

fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.5, 6), sharex=True)
ax.plot(h['Time'] / 1e6, h['T_surf'])
ax.set_ylabel('Sea surface [K]')
ax2.plot(h['Time'] / 1e6, ocean / earth_ocean, label='ocean')
ax2.plot(h['Time'] / 1e6, frozen / earth_ocean, '--', label='ice')
ax2.set_xlabel('Time [Myr]')
ax2.set_ylabel('Water [Earth oceans]')
ax2.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0))
fig.tight_layout()
fig.savefig('output/tutorial_ocean_ice/ice.png', dpi=150)
```

The upper panel shows the sea surface that cools.
The lower panel shows no ice at first, and then a layer of ice that grows. The condensed water stays at 119.5 Earth oceans in this run, so the ocean loses the mass that the ice gains.
The curves bend near 1.2 Myr, where the top of the ice changes from ice VII to ice VI at about 355 K.

## Step 6: try it yourself

- Set `H_budget` to 30 and run again. `water_state` stays 2, and the log has no warning: the pressure at the rock is too low for ice.
- Set `water_layer = "off"`. The 9 columns of the report are 0, and every other column keeps its value.
- Set `water_layer` back to `"report"` and `maximum` in `[params.stop.time]` to `2.5e6`, and find the row on which the sea surface itself freezes. `water_state` is 4 from that row on, and all the condensed water counts as ice.

## Where to go next

- [Ocean and high-pressure ice in condensed water](../Explanations/water_layer.md): the rule, the melting line and the limits.
- [Validation of the split](../Validation/outgas/water_layer.md): the checks against closed forms and published figures.
- [Output reference](../Reference/output.md): the units of the columns.
