# Start at a buffer offset and keep the oxygen

This tutorial shows the default fO$_2$ start mode: the run starts at a set offset from the iron-wüstite (IW) buffer, and then keeps the oxygen (O) that this start gives.
You run the same planet twice, once in the start mode and once at a fixed offset.
Then you read the seed, follow the offset as the magma ocean freezes, and check the O budget of both runs.

In the start mode, the first chemistry solve holds the oxygen fugacity (fO$_2$) at `outgas.fO2_shift_IW`.
The free O of that solve becomes the O budget `O_kg_seed`.
Every later solve keeps this budget, less the O that escapes, and finds the fO$_2$ that matches it.
The first output row can differ from the set offset, because the default seed is made at 2173 K and the planet starts hotter.
[Start at a buffer offset and keep the oxygen](../Explanations/fo2_start.md) explains the rule.

## Prerequisites

- PROTEUS installed with `bash install.sh` (see the [installation guide](../How-to/installation.md)), with the Aragog interior, and its environment active (`conda activate proteus`).
- `FWL_DATA` set, with the interior data in it. The commands below use `--offline`, which skips the check for missing data. If the data is not there yet, leave out `--offline` in Step 2, and PROTEUS downloads it.
- `tomlkit`, `pandas` and `matplotlib`; all come with `pip install -e ".[develop]"`.

Run the commands from the PROTEUS folder. Run the Python blocks in one Python session, in the order of the steps.
The numbers on this page come from runs with the PALEOS v2 tables, Aragog 26.12.28, Zalmoxis 26.12.28 and CALLIOPE 26.12.28.
The two runs took 25 minutes each on an Apple M1 Ultra. A run stops after 3 hours of wall time (`params.stop.clock.maximum`); raise this limit on a slow machine.

## Step 1: the configuration

The configuration is `input/tutorials/tutorial_fo2_start.toml`.
An Earth-mass planet at 1 AU cools from a magma ocean under a grey (dummy) atmosphere, with the Aragog interior and the CALLIOPE chemistry.
The run stops when the melt fraction of the mantle falls to 0.01.
The file states the two defaults for the oxygen source and inventory mode explicitly. It sets the start offset to IW$-$2.

```toml
[planet]
    fO2_source    = "from_O_budget"  # with O_mode = "ic_chemistry": the fO2 start mode
    [planet.elements]
        O_mode    = "ic_chemistry"
        O_seed_at = "reference"      # the default: the seed is made at O_seed_T, fully molten

[outgas]
    module       = "calliope"
    fO2_shift_IW = -2                # [log10 units]; the start offset that sets the O budget
```

The H budget is 1 Earth ocean and the C budget $2.73 \times 10^{18}$ kg; the run has no N or S.

The seed is made at `O_seed_T` = 2173 K, so the start offset holds at that temperature. The planet starts hotter, and row 0 can differ from the start offset ([Where the start offset holds](../Explanations/fo2_start.md#where-the-start-offset-holds)). With `O_seed_at = "start"` the seed is made at the start state instead.

## Step 2: run the planet in the start mode

```console
proteus start --offline -c input/tutorials/tutorial_fo2_start.toml
```

The output goes to `output/tutorial_fo2_start/`.

## Step 3: run the same planet at a fixed offset

The block writes a copy of the configuration with `fO2_source = "user_constant"` and its own output folder.
In this mode every solve holds fO$_2$ at IW$-$2:

```python
import tomlkit

cfg = tomlkit.parse(open('input/tutorials/tutorial_fo2_start.toml').read())
cfg['params']['out']['path'] = 'tutorial_fo2_fixed'
cfg['planet']['fO2_source'] = tomlkit.item('user_constant').comment(
    'the offset outgas.fO2_shift_IW at every solve'
)
open('output/tutorial_fo2_fixed.toml', 'w').write(tomlkit.dumps(cfg))
```

```console
proteus start --offline -c output/tutorial_fo2_fixed.toml
```

## Step 4: the seed

```python
import numpy as np
import pandas as pd

start = pd.read_csv('output/tutorial_fo2_start/runtime_helpfile.csv', sep=r'\s+')
fixed = pd.read_csv('output/tutorial_fo2_fixed/runtime_helpfile.csv', sep=r'\s+')
s0, f0 = start.iloc[0], fixed.iloc[0]
print(f"seed: {s0['O_kg_seed']:.4e} kg O, {s0['O_kg_atm'] / s0['O_kg_seed']:.1%} of it in the atmosphere")
print(f"first row: IW{s0['fO2_shift_IW_derived']:+.3f} (start mode), IW{f0['fO2_shift_IW_derived']:+.3f} (fixed offset)")
print(f"uncertainty of the derived offset: {s0['fO2_shift_uncertainty']:.1e} dex")
```

The run printed:

```text
seed: 1.1847e+21 kg O, 0.7% of it in the atmosphere
first row: IW-2.054 (start mode), IW-2.000 (fixed offset)
uncertainty of the derived offset: 2.7e-03 dex
```

The fixed-offset run starts at IW$-$2. The start mode starts 0.054 dex below it: its seed is the O of a solve at IW$-$2 and 2173 K, and the first row holds this O at 3712 K.
Almost all of this O is dissolved in the melt, mostly as water.
`fO2_shift_uncertainty` says how far the derived offset can move while the budgets stay inside the solver tolerance; here it is small, so the O budget fixes the offset well.

## Step 5: the offset as the melt freezes

```python
print(' melt fraction   time [yr]   start mode   fixed offset   P_surf start / fixed [bar]')
for phi in (0.9, 0.5, 0.2, 0.05):
    a = start[start['Phi_global'] <= phi].iloc[0]
    b = fixed[fixed['Phi_global'] <= phi].iloc[0]
    print(f"{phi:14.2f} {a['Time']:11.0f} {a['fO2_shift_IW_derived']:+12.2f} {b['fO2_shift_IW_derived']:+14.2f}"
          f" {a['P_surf']:12.1f} / {b['P_surf']:.1f}")
ea, eb = start.iloc[-1], fixed.iloc[-1]
print(f"end: t = {ea['Time']:.0f} yr, melt fraction {ea['Phi_global']:.3f}; IW{ea['fO2_shift_IW_derived']:+.2f} against IW{eb['fO2_shift_IW_derived']:+.2f}")
```

The run printed:

```text
 melt fraction   time [yr]   start mode   fixed offset   P_surf start / fixed [bar]
          0.90        3668        -1.92          -2.00          2.9 / 3.1
          0.50       13888        -1.02          -2.00          4.4 / 8.1
          0.20       26842        +0.48          -2.00         11.2 / 20.1
          0.05      115597        +2.60          -2.00         58.1 / 27.2
end: t = 217690 yr, melt fraction 0.010; IW+3.60 against IW-2.00
```

Each line is the first output row whose melt fraction is at or below the value in the first column. The time column is the time of the start-mode run.
As the melt freezes, the dissolved water leaves it, and its O goes to the atmosphere.
Over the start-mode run the atmosphere gains a factor of 103 in O and a factor of 17 in H, so the gas becomes more oxidised relative to the buffer: the offset rises by 5.7 dex.
The fO$_2$ itself falls on cooling, from about $10^{-3}$ to $10^{-25}$ bar, but the buffer falls more. Both ends lie outside the temperatures of the buffer fit, so these 2 values are extrapolations.
At the fixed offset the solver removes or adds O at each solve to keep the fO$_2$ 2 dex below the buffer, so the offset stays at IW$-$2.

## Step 6: the O budget of both runs

```python
budget = start['O_kg_total'] / start['O_kg_seed']
print(f"start mode: O budget / seed from {budget.max():.6f} to {budget.min():.6f}")
print(f"start mode: largest |O_res| / O_kg_seed = {np.max(np.abs(start['O_res']) / start['O_kg_seed']):.1e}")
print(f"fixed offset: O_kg_total from {fixed['O_kg_total'].iloc[0]:.4e} kg to {fixed['O_kg_total'].iloc[-1]:.4e} kg")
```

The run printed:

```text
start mode: O budget / seed from 1.000000 to 0.999708
start mode: largest |O_res| / O_kg_seed = 9.2e-10
fixed offset: O_kg_total from 1.1892e+21 kg to 6.0795e+19 kg
```

In the start mode the O budget falls by 0.03 %, the O that escapes.
`O_res` is the O mass-balance residual of each solve. The run warns when $|O_\mathrm{res}|$ is above 10 times the solver bound ([Warnings and errors](../Explanations/fo2_start.md#warnings-and-errors)); here that limit is $10^{-3}$ of the O budget, more than 1 million times the largest residual.
At the fixed offset the O total falls to 5.1 % of its start value: the solver removed almost all of that O to hold the offset, and no reservoir received it. Less than 0.1 % of the loss is escape.

The block plots the offset and the O total of both runs against the melt fraction:

```python
import matplotlib.pyplot as plt

fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.5, 6), sharex=True)
ax.plot(start['Phi_global'], start['fO2_shift_IW_derived'], label='start mode')
ax.plot(fixed['Phi_global'], fixed['fO2_shift_IW_derived'], '--', label='fixed offset')
ax.set_ylabel('IW offset [dex]')
ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0))
ax2.semilogy(start['Phi_global'], start['O_kg_total'])
ax2.semilogy(fixed['Phi_global'], fixed['O_kg_total'], '--')
ax2.set_ylabel('O total [kg]')
ax2.set_xlabel('Melt fraction')
ax2.invert_xaxis()
fig.tight_layout()
fig.savefig('output/tutorial_fo2_start/offset.png', dpi=150)
```

## Step 7: other start offsets and modules

The same pair of runs at other start offsets, with both outgassing modules, gave these results after $10^4$ yr, at a melt fraction of 0.617. Each pair used the configuration of Step 1 with `params.stop.time.maximum = 1e4`, `params.stop.solid.phi_crit = 0.5`, `params.stop.clock.maximum = 43200`, and `outgas.module` and `outgas.fO2_shift_IW` as listed; the fixed-offset run of each pair also set `fO2_source = "user_constant"`, as in Step 3.

| Module | Start offset | Offset in row 0 | Offset after $10^4$ yr | O total change, fixed offset |
|---|---|---|---|---|
| CALLIOPE | IW$-$4 | IW$-$4.05 | IW$-$3.24 | $-$27.87 % |
| CALLIOPE | IW+0 | IW$-$0.26 | IW+0.61 | $-$0.36 % |
| CALLIOPE | IW+2 | IW+0.35 | IW+2.09 | $-$6.45 % |
| atmodeller | IW$-$4 | IW$-$4.05 | IW$-$3.67 | $-$15.42 % |
| atmodeller | IW+0 | IW$-$0.06 | IW+0.07 | $-$1.11 % |
| atmodeller | IW+2 | IW+1.40 | IW+2.05 | $-$6.99 % |

The third and fourth columns are from the start-mode run. The last column is the change of `O_kg_total` over the fixed-offset run, the O that the solver removes or adds to hold the buffer.

- **Row 0** differs from the start offset because the seed is made at 2173 K and row 0 holds the same O at 3712 K.
- **The start-mode run** keeps its own seed, less the O that escapes (about 0.002 % or less here), so its offset moves instead.
- **A small O change** can move the offset by more than 0.5 dex, as for CALLIOPE at IW+0. There the O budget fixes the fO$_2$ only loosely: `fO2_shift_uncertainty` was 0.055 dex at the start, for an O tolerance of $10^{-4}$ of the budget.
- **With atmodeller** the same planet moves by 0.13 dex, because its melt also dissolves H$_2$.

[Why the 2 modules move differently on cooling](../Explanations/fo2_start.md#why-the-2-modules-move-differently-on-cooling) explains this for the same planets with `O_seed_at = "start"` and the PALEOS v1 tables, so its offsets differ from this table.

## Step 8: try it yourself

- Set `fO2_shift_IW` to `2` and run again: the seed holds more O, because the O budget rises with fO$_2$ at a fixed state.
- Set `outgas.iw_buffer = "oneill"`: the seed holds less O, because this [iron-wüstite buffer](../Explanations/model.md#the-iron-wustite-buffer-of-both-modules) lies 0.50 dex below the default at 2173 K, so the same offset is a lower fO$_2$.
- Set `outgas.module = "atmodeller"`: the seed differs, because the solubility laws of the 2 modules differ, and `fO2_shift_uncertainty` is 0, because atmodeller does not compute it.
- Set `O_mode = "kg"` and `O_budget` to the seed of Step 4: the run then takes that O budget as input, and `fO2_shift_IW` is only the first guess of the solver.
