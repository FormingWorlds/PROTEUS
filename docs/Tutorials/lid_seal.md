# Volatiles held under a closed crust

This tutorial shows how a crust that closes over the magma ocean holds the volatiles of the melt, and how they then leak out down to a floor.
You run the same planet twice, once with the lid seal and once without it.
Then you read when the seal closed, check when each volatile starts to leak, and compare the 2 atmospheres.
The last section needs no run: it builds helpfile rows by hand to show what the interior takes from the atmosphere under a sub-grid lid, and writes them to `output/tutorial_lid_slope/`.

When the seal closes, the volatiles dissolved in the melt move to the `{x}_kg_sealed` columns, and the chemistry stops.
While the seal holds, the held volatiles reach the atmosphere only by a leak with the relaxation time `tau_leak`, and by volcanism if `crust_rate` is above 0.
The leak stops at the floor `{x}_kg_eq`: the mass that the melt dissolves at the pressure of the atmosphere.
[Volatiles held under a closed crust](../Explanations/lid_seal.md) explains the rule.

## Prerequisites

- PROTEUS installed with `bash install.sh` (see the [installation guide](../How-to/installation.md)), with the Aragog interior, and its environment active (`conda activate proteus`).
- `FWL_DATA` set to a directory with the PALEOS v2 tables and the other interior data. Fetch the interior data with `proteus get interiordata --config-path input/tutorials/tutorial_lid_seal.toml` before the offline runs.
- `tomlkit` and `matplotlib`; both come with `pip install -e ".[develop]"`.

Run the commands from the PROTEUS folder. Run the Python blocks in one Python session, in the order of the steps.
The commands use PALEOS v2 with `interior_struct.zalmoxis.lowt_extension = false`. Use the same tables and settings for both runs so that only the seal changes.

The examples in steps 4 to 6 use the PALEOS v2 tables. The separate comparison in `tests/data/lid_seal/` uses `lowt_extension = true` and CALLIOPE 26.11.8. Its headers identify the code versions.
Use your own closing row and the first decrease in each sealed mass. The times and masses can differ from the example.

## Step 1: the configuration

The configuration is `input/tutorials/tutorial_lid_seal.toml`.
An Earth-mass planet at 1 AU cools from a magma ocean under a grey (dummy) atmosphere, with the Aragog interior and the CALLIOPE chemistry.
Its seal section is:

```toml
[outgas.lid_seal]
    enabled = true
    tau_leak = 1.0e5             # [yr]; delta_close stays at its default, 10 km
```

The seal closes when the crust is at least `delta_close` thick (default 10 km) and the top mesh cell holds less than `phi_close` of melt (default 0.3).
Here no sub-grid lid runs, so the crust is the top run of solid mesh cells.
The run stops at 140 kyr.

## Step 2: run the planet with the seal

```console
proteus start --offline -c input/tutorials/tutorial_lid_seal.toml
```

The output goes to `output/tutorial_lid_seal/`.

## Step 3: run the same planet without the seal

The block writes a copy of the configuration with the seal off and its own output folder:

```python
import tomlkit

cfg = tomlkit.parse(open('input/tutorials/tutorial_lid_seal.toml').read())
cfg['params']['out']['path'] = 'tutorial_lid_seal_off'
cfg['outgas']['lid_seal']['enabled'] = False
open('input/tutorials/tutorial_lid_seal_off.toml', 'w').write(tomlkit.dumps(cfg))
```

```console
proteus start --offline -c input/tutorials/tutorial_lid_seal_off.toml
```

## Step 4: when did the seal close?

```python
import numpy as np
import pandas as pd

on = pd.read_csv('output/tutorial_lid_seal/runtime_helpfile.csv', sep=r'\s+')
off = pd.read_csv('output/tutorial_lid_seal_off/runtime_helpfile.csv', sep=r'\s+')
k = int(np.flatnonzero(on['seal_active'].values > 0.5)[0])
close = on.iloc[k]
print(f"closed at {close['Time']:.0f} yr, crust {close['seal_delta'] / 1e3:.1f} km, "
      f"top-cell melt fraction {close['seal_phi_top']:.1e}, mantle melt fraction {close['Phi_global']:.3f}")
print(f"held: H2O {close['H2O_kg_sealed']:.3e} kg, CO2 {close['CO2_kg_sealed']:.3e} kg")
```

The PALEOS v2 runs give the following output.

```text
closed at 29287 yr, crust 65.6 km, top-cell melt fraction 0.0e+00, mantle melt fraction 0.220
held: H2O 6.925e+18 kg, CO2 4.032e+17 kg
```

The seal closes when the top mesh cell freezes.
The top cell of this mesh is 65.6 km thick, so the crust jumps from 0 to 65.6 km in one step, and any `delta_close` up to 65.6 km closes the seal at the same step.
About a fifth of the mantle is still molten, and its dissolved water and CO$_2$ are now held under the crust.

## Step 5: when does each volatile start to leak?

At closure the held mass of each volatile is the mass dissolved in the melt.
Without trapping, its floor counts the melt alone, so each held volatile starts on its floor.
When the global melt fraction $\Phi$ falls, the melt shrinks, the floor falls below the held mass, and the volatile leaks:

```python
held = on.iloc[k:]
print(f"floor / held water on the first held step: {held['H2O_kg_eq'].iloc[1] / held['H2O_kg_sealed'].iloc[1]:.6f}")
for s in ('CO2', 'H2O'):
    leaks = held[f'{s}_kg_sealed'].diff() < 0
    first = held[leaks].iloc[0]
    print(f"{s} first leaks at {first['Time']:.0f} yr, Phi = {first['Phi_global']:.5f}")
leaks = held['H2O_kg_sealed'].diff() < 0
print(f"held / floor of water on the rows where it leaks: at least {(held['H2O_kg_sealed'] / held['H2O_kg_eq'])[leaks].min():.6f}")
```

The PALEOS v2 runs give the following output.

```text
floor / held water on the first held step: 0.999481
CO2 first leaks at 29365 yr, Phi = 0.21947
H2O first leaks at 29365 yr, Phi = 0.21947
held / floor of water on the rows where it leaks: at least 1.000379
```

On the first held step $\Phi$ falls from 0.22005 to 0.21947, and water and CO$_2$ leak from that step on.
From then on the held water follows its floor down and stays above it.

## Step 6: compare the 2 atmospheres

```python
end_on, end_off = on.iloc[-1], off.iloc[-1]
print(f"H2O in the atmosphere at 140 kyr: seal {end_on['H2O_kg_atm']:.3e} kg, no seal {end_off['H2O_kg_atm']:.3e} kg")
print(f"surface pressure: seal {end_on['P_surf']:.3f} bar, no seal {end_off['P_surf']:.3f} bar")
print(f"held H2O: {end_on['H2O_kg_sealed']:.3e} kg, floor {end_on['H2O_kg_eq']:.3e} kg")
print(f"H2O in the melt without the seal: {end_off['H2O_kg_liquid']:.3e} kg")
print(f"mantle melt fraction without the seal: {end_off['Phi_global']:.3f}")
```

The PALEOS v2 runs give the following output.

```text
H2O in the atmosphere at 140 kyr: seal 1.264e+16 kg, no seal 1.227e+16 kg
surface pressure: seal 1.286 bar, no seal 1.364 bar
held H2O: 6.913e+18 kg, floor 6.882e+18 kg
H2O in the melt without the seal: 6.910e+18 kg
mantle melt fraction without the seal: 0.050
```

At 140 kyr the atmosphere with the seal holds 3.01 % more water than the atmosphere without it. Use the full precision of the output rows to calculate the difference.

### Separate comparison with the stored runs

The following values and the decomposition of the difference refer only to the stored comparison with `lowt_extension = true`.
Before the closing step the 2 stored runs agree to the last digit.
After it they part, but not by much.
The melt is still 14.0 % of the mantle at 140 kyr, and in both runs almost all the water stays in the mantle.
With the seal, the atmosphere holds 1.73 % more water than without the seal.
Replays of the held span of the stored seal run, with one term switched off at a time, split the 1.73 % into 3 terms, in percentage points of the water in the atmosphere of the open run:

- $+1.86$: the held gas keeps the species it had at closure, while the open run turns CO into CO$_2$ as the magma cools; the sealed atmosphere then holds less oxygen, the kept species lower its surface pressure by 1.77 %, and the water needs more mass in the atmosphere to reach the same partial pressure;
- $-0.07$: the finite leak time keeps this water held;
- $-0.07$: the rest.

At 140 kyr the stored runs give 1.036 bar with the seal and 1.063 bar without it. The seal lowers the pressure by 2.6 % in total. The kept species alone lower it by 1.77 %. The closing temperature that the seal keeps for the CO$_2$ law changes nothing here: near 1 bar that law does not depend on temperature.

The first term is a known limit of the frozen chemistry: at 140 kyr the sealed atmosphere holds 24.7 % more CO and 6.3 % less CO$_2$ than the open run ([Limits of the leak](../Explanations/lid_seal.md#limits-of-the-leak)).

Over the stored run and 5 starts whose initial superheat differs by up to $2.5 \times 10^{-9}$ K, the closing time varies by 2.5 yr and the water in the atmosphere at 140 kyr by $7.2 \times 10^{-4}$ % with the seal and by $9.6 \times 10^{-4}$ % without it.
The seal run and the open run of one start agree to the last digit before closure, so the seal effect is their difference at the same start: 1.730 % in each of the 6 starts.
These starts run on the default mesh, with a 3000 m CMB cell; the spread on other meshes was not measured.
`tests/data/lid_seal/tutorial_ensemble.csv` holds these end values.

### Plot the tutorial runs

Use the PALEOS v2 runs from step 6 to plot the water in the atmosphere and the ratio of held water to its floor.

```python
import matplotlib.pyplot as plt

fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.5, 6), sharex=True)
ax.plot(on['Time'] / 1e3, on['H2O_kg_atm'], label='seal')
ax.plot(off['Time'] / 1e3, off['H2O_kg_atm'], '--', label='no seal')
ax.set_ylabel('H$_2$O in the atmosphere [kg]')
ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0))
on_floor = held[held['H2O_kg_eq'] > 0]
ax2.plot(on_floor['Time'] / 1e3, on_floor['H2O_kg_sealed'] / on_floor['H2O_kg_eq'] - 1)
ax2.axhline(0.0, ls=':')
ax2.set_ylabel('held / floor - 1')
ax2.set_xlabel('Time [kyr]')
fig.tight_layout()
fig.savefig('output/tutorial_lid_seal/water.png', dpi=150)
```

## Step 7: try it yourself

- Set `tau_leak` to `1e2` and run again. Check whether the shorter leak time brings the held water closer to its floor. Measure the change in atmospheric water at 140 kyr.
- Set `crust_rate` above 0 to add the volcanic leak; the columns `{e}_kg_leak_volc` and `{e}_kg_leak_tau` show the 2 parts in each step, and `seal_volc_capped` shows the steps where the crust production was cut to the melt mass. Both parts stop at the same floor.
- Set `delta_close` to 0.3 m: on this mesh the seal closes at the same step, because a crust on the mesh is 0 or a whole cell. A thin crust closes the seal earlier only through the Aragog sub-grid lid.

## What the interior takes under a sub-grid lid

The runs above have no sub-grid lid. With `interior_energetics.aragog.lid_mush_base = true`, Aragog keeps a thin lid on top of its mesh, and the coupling passes more than one flux.
This section shows what the interior takes from the atmosphere step under a live lid, and which slope it uses.
It needs no run: the blocks build 4 helpfile rows by hand, and the last block adds a fifth.

A lid is live when its area fraction $w$ (`lid_weight`) and its conductance $G_\mathrm{lid}$ (`lid_conductance`) are both above 0.
The interior then takes `F_atm`, in W m$^{-2}$ per total area, as its outer boundary value, and 4 terms of the atmosphere call.
One term is $F'$, the slope of `F_atm` with `T_surf` in W m$^{-2}$ K$^{-1}$; `lid_flux_secant` takes it from the last 2 rows.
In the last row below, the surface moved by 0.005 K, less than the 0.01 K a secant needs, so the secant gives 0:

```python
import pandas as pd

from proteus.atmos_clim.common import (
    lid_fallback_slope,
    lid_flux_secant,
    lid_open_fields,
    lid_open_flux,
)

hf_all = pd.DataFrame(
    {
        'Time': [10.0, 20.0, 30.0, 40.0],  # [yr]
        'T_surf': [1150.0, 1160.0, 1170.0, 1170.005],  # [K]
        'F_atm': [14000.0, 14400.0, 14800.0, 14801.0],  # [W m-2]
    }
)
lid = {
    'lid_weight': 0.4,  # w
    'lid_conductance': 21.9,  # G_lid [W m-2 K-1]
    'lid_T_base': 1440.0,  # T_b [K]
    'lid_T_node': 1500.0,  # melt node under the open part [K]
    'boundary_layer_thickness': 0.01,  # skin d [m]
    'boundary_layer_conductivity': 2.0,  # skin k [W m-1 K-1]
}
row = {**hf_all.iloc[-1].to_dict(), **lid}

slope, T_other = lid_flux_secant(hf_all, row)
print(f'secant of the last 2 rows: {slope} W m-2 K-1 (T_surf before {T_other} K)')
slope, rows_back, code = lid_fallback_slope(hf_all, row)
print(f'fallback: {slope:.1f} W m-2 K-1, {rows_back} row back, code {code}')
grey, _, grey_code = lid_fallback_slope(hf_all.iloc[-1:], row)
print(f'without a usable secant in the run: {grey:.1f} W m-2 K-1, code {grey_code}')
```

The block printed:

```text
secant of the last 2 rows: 0.0 W m-2 K-1 (T_surf before 1170.0 K)
fallback: 40.0 W m-2 K-1, 1 row back, code 3
without a usable secant in the run: 363.3 W m-2 K-1, code 4
```

`lid_fallback_slope` takes the newest usable secant of 2 consecutive earlier rows: 40 W m$^{-2}$ K$^{-1}$ from the rows at 20 and 30 yr, 1 row back (code 3).
A run logs it as `Lid slope: last secant unusable, secant 40 W m-2 K-1 (1 row back)`.
A run with no usable secant takes the grey tangent $4 \sigma T_\mathrm{surf}^3$ (code 4), with $\sigma$ the Stefan-Boltzmann constant.
`lid_open_fields` then gives the 4 terms, and `lid_open_flux` the diagnostic `lid_F_open`:

```python
fields, cut = lid_open_fields(row, slope)
for name, value in fields.items():
    print(f'{name:22s} {value:10.2f}')
print(f'F_atm (outer boundary value) {row["F_atm"]:.1f} W m-2, cut code {cut}')
print(f'lid_F_open {lid_open_flux(row):.1f} W m-2 per open area')
```

The block printed:

```text
open_lid_flux             5912.89
open_surface_slope          40.00
open_skin_conductance      200.00
open_lid_conductance        21.90
F_atm (outer boundary value) 14801.0 W m-2, cut code 0
lid_F_open 20726.4 W m-2 per open area
```

- `open_lid_flux` is $L = G_\mathrm{lid}' (T_b - T_\mathrm{surf})$, the flux of the lid part, with $G_\mathrm{lid}' = \min(G_\mathrm{lid}, G_\mathrm{skin})$.
- `open_surface_slope` is $F'$, cut at the grey secant of the same 2 rows (cut code 2). The call above passes no other end, so the cut is the grey tangent, 363.3 W m$^{-2}$ K$^{-1}$; 40 lies below it, so no cut acts.
- `open_skin_conductance` is $G_\mathrm{skin} = k / d$ of the skin, and `open_lid_conductance` is $G_\mathrm{lid}'$.
- `lid_F_open` is $(F_\mathrm{atm} - w L) / (1 - w)$, the start flux of the open part per open area; Aragog does not read it.
- These rows are built by hand, not by an atmosphere call, so they do not close the skin balance: the skin of the open part conducts $G_\mathrm{skin} (T_m - T_\mathrm{surf})$ = 65999 W m$^{-2}$ per open area here, not 20726. A run records the residual of the atmosphere call per total area, $F_\mathrm{atm} - B$ with $B$ the skin balance of the call, in `lid_F_resid` (here -27163.6 W m$^{-2}$) and logs a warning where its size is above 1 W m$^{-2}$.

A run writes `lid_weight`, `lid_slope_guard` and `lid_F_open` on every row of `runtime_helpfile.csv`.
The block writes these rows and 1 more in that format, with the same lid columns on each row and the codes that a run gives them, and reads them back as you would read a run:

```python
import os

# a row records the code of the step that ends at it: the step from the first
# row has no slope (code 0), the steps from 20 and 30 yr take their secant as it
# is (code 0), the step from 40 yr the secant 1 row back (code 3, on the row at 50 yr)
steps = pd.concat([hf_all, pd.DataFrame({'Time': [50.0], 'T_surf': [1180.0], 'F_atm': [15200.0]})])
steps = steps.reset_index(drop=True)
rows = [{**steps.iloc[i].to_dict(), **lid} for i in range(len(steps))]
hf = steps.assign(
    lid_weight=lid['lid_weight'],
    lid_slope_guard=[0, 0, 0, 0, 3],
    lid_F_open=[lid_open_flux(r) for r in rows],
)
os.makedirs('output/tutorial_lid_slope', exist_ok=True)
hf.to_csv('output/tutorial_lid_slope/runtime_helpfile.csv', sep='\t', index=False)

run = pd.read_csv('output/tutorial_lid_slope/runtime_helpfile.csv', sep=r'\s+')
print(run[['Time', 'T_surf', 'lid_weight', 'lid_slope_guard', 'lid_F_open']].to_string(index=False))
print('rows with a fallback slope:', run.index[run['lid_slope_guard'] >= 3].tolist())
```

The block printed:

```text
 Time   T_surf  lid_weight  lid_slope_guard   lid_F_open
 10.0 1150.000         0.4                0 19099.333333
 20.0 1160.000         0.4                0 19912.000000
 30.0 1170.000         0.4                0 20724.666667
 40.0 1170.005         0.4                0 20726.406333
 50.0 1180.000         0.4                3 21537.333333
rows with a fallback slope: [4]
```

The code on a row belongs to the step that ends at that row: the fallback of the step from 40 yr is on the row at 50 yr.
The first row ends no step, and the first step of a new run starts without a slope, so the rows at 10 and 20 yr have code 0; code 0 also means that the secant of the last 2 rows was used as it is.
A code 3 slope above the grey tangent is cut for the cap and the open part and records code 5.
[Slope guard codes](../Reference/lid_coupling.md#slope-guard-codes) lists all 5 codes, and [What the interior takes](../Explanations/lid_coupling.md#what-the-interior-takes) explains why the open part starts from $F_\mathrm{atm} - w L$.
