# Two melting curves of the mantle

This tutorial shows how the melting curve of the mantle changes the cooling of a magma ocean.
You run the same planet twice, once with the published curve and once with the equilibrium curve, which is up to 942 K colder.
Then you compare the cooling time and the temperature at the same melt fraction, and look where in the mantle the melt is.
[Which melting curve does the mantle have?](../Explanations/model.md#which-melting-curve-does-the-mantle-have) explains the 2 curves and their limits.

## Prerequisites

- PROTEUS installed with `bash install.sh` (see the [installation guide](../How-to/installation.md)), with the Aragog interior and the Zalmoxis structure, and its environment active (`conda activate proteus`).
- `FWL_DATA` set, and the interior data on disk. Step 1 writes the configurations. After it, get the data with `proteus get interiordata --config-path output/melting_curve_equilibrium.toml`, because both runs use `--offline`, which downloads nothing.
- `tomlkit`, `pandas` and `matplotlib`; all come with `pip install -e ".[develop]"`.

Run the commands from the PROTEUS folder, and the Python blocks in one Python session.
Each run took about 6 minutes on a workstation.

## Step 1: write the 2 configurations

Both start from `input/tutorials/tutorial_core_table.toml`, a planet of 1 Earth mass that starts fully molten. They differ in `mantle_melting_curve` only:

```python
from pathlib import Path

import tomlkit

Path('output').mkdir(exist_ok=True)
for curve in ('paleos', 'equilibrium'):
    cfg = tomlkit.parse(Path('input/tutorials/tutorial_core_table.toml').read_text())
    cfg['params']['out']['path'] = f'melting_curve_{curve}'
    cfg['params']['stop']['solid'].update(enabled=True, phi_crit=0.6)  # stop at 60 % melt
    cfg['params']['stop']['time']['maximum'] = 1e4  # [yr]
    cfg['params']['dt'].update(initial=5.0, minimum=1.0, maximum=50.0)  # [yr]
    cfg['interior_struct']['zalmoxis'].update(
        mantle_eos='PALEOS-2phase:MgSiO3',
        brg_entropy='debye893',
        melt_heat='twostate',
        liquidus_curve='exact',
        mantle_melting_curve=curve,
        update_interval=1e9,
        update_dphi_abs=0.2,
    )
    Path(f'output/melting_curve_{curve}.toml').write_text(tomlkit.dumps(cfg))
```

The equilibrium curve belongs to the calculated melt (`melt_heat = "twostate"`), so it needs the first 4 settings of `interior_struct.zalmoxis`. The published curve does not need them. The first run has them too, so that the curve is the only difference.

## Step 2: run both

```console
proteus start --offline -c output/melting_curve_paleos.toml
proteus start --offline -c output/melting_curve_equilibrium.toml
```

The log of the second run has the line `The structure, the melt model, the rheology and the P-S tables follow the equilibrium melting curve`. PROTEUS writes it after it has compared the curve in all these places.

## Step 3: compare the 2 planets at the same melt fraction

`Phi_global` is the molten part of the mantle, and it falls as the planet cools. `np.interp` finds the value between 2 rows, but it needs values that rise, so we change the sign:

```python
import numpy as np
import pandas as pd

runs = {
    curve: pd.read_csv(f'output/melting_curve_{curve}/runtime_helpfile.csv', sep=r'\s+')
    for curve in ('paleos', 'equilibrium')
}


def at_melt(run, melt, column):
    """Value of a column when the mantle has cooled to a melt fraction."""
    return np.interp(-melt, -run['Phi_global'], run[column])


print('            time [yr]              T_magma [K]')
print('melt    paleos  equilibrium    paleos  equilibrium')
for melt in (0.9, 0.8, 0.7, 0.6):
    t, T = ([at_melt(run, melt, key) for run in runs.values()] for key in ('Time', 'T_magma'))
    print(f'{100 * melt:3.0f} %   {t[0]:6.0f}  {t[1]:11.0f}    {T[0]:6.0f}  {T[1]:11.0f}')
```

```text
            time [yr]              T_magma [K]
melt    paleos  equilibrium    paleos  equilibrium
 90 %      872         1435      2890         2597
 80 %     1351         2472      2576         2233
 70 %     1931         3202      2345         2053
 60 %     2827         4302      2095         1988
```

The planet with the equilibrium curve cools more slowly: it needs 83 % more time to 80 % melt, and 52 % more to 60 %.
At the same melt fraction its magma is colder, by 343 K at 80 % melt, so its surface radiates less heat.

These numbers belong to this planet and its dummy atmosphere. How much the curve matters depends on the heat that the atmosphere lets out, and on the planet mass: above 150 GPa the 2 curves are equal, so a heavier planet has a smaller part of its mantle where they differ.

## Step 4: where is the melt?

Each run has written its mantle profiles to `data/`. The block takes the last one of each run, at about 60 % melt:

```python
import matplotlib.pyplot as plt
import netCDF4

fig, axes = plt.subplots(1, 2, figsize=(7.5, 4.5), sharey=True, layout='constrained')
for curve in runs:
    folder = Path(f'output/melting_curve_{curve}/data')
    last = max(folder.glob('*_int.nc'), key=lambda f: float(f.name[:-7].replace('p', '.')))
    with netCDF4.Dataset(last) as data:
        # From the surface down: pressure [GPa], melt fraction and temperature [K]
        P, melt, T = (np.array(data[key][::-1]) for key in ('pres_s', 'phi_s', 'temp_s'))
    axes[0].plot(melt, P, label=curve)
    axes[1].plot(T, P)
    print(f'{curve:12s}', *(f'{np.interp(p, P, melt):.2f} at {p} GPa' for p in (3, 5, 25, 60, 90)), sep='  ')
axes[0].invert_yaxis()
axes[0].set(xlabel='Melt fraction', ylabel='Pressure [GPa]')
axes[1].set_xlabel('Temperature [K]')
fig.legend(loc='outside upper center', ncol=2)
fig.savefig('output/melting_curve.png', dpi=150)
```

```text
paleos        0.96 at 3 GPa  0.85 at 5 GPa  0.59 at 25 GPa  0.52 at 60 GPa  0.51 at 90 GPa
equilibrium   0.87 at 3 GPa  0.84 at 5 GPa  0.70 at 25 GPa  0.44 at 60 GPa  0.40 at 90 GPa
```

The mantle has the same amount of melt in both runs, but in different places. With the equilibrium curve there is more melt between 5 and 36 GPa, and less in the deep mantle and in the top 5 GPa. The 2 curves differ most at 21.6 GPa, where the rock melts at a much lower temperature than with the published curve. In the figure the line of the equilibrium run changes its slope at this pressure, because there the curve changes from a fit of measured melting points to the calculated part.

## Step 5: what PROTEUS refuses

Change one setting at a time and look at the message:

- Set `melt_heat = "paleos"` in the equilibrium configuration, with another output path. PROTEUS stops before the first step and names the settings that the curve needs.
- Set `mantle_melting_curve = "paleos"` in the equilibrium configuration, keep its output path, and resume the finished run with `proteus start -r --offline -c output/melting_curve_equilibrium.toml`. PROTEUS stops, because a run keeps the melting curve that it started with.

## Where to go next

- [Which melting curve does the mantle have?](../Explanations/model.md#which-melting-curve-does-the-mantle-have): the 2 curves and what the equilibrium curve is not.
- [One melting curve in the whole run](../Validation/interior_struct/zalmoxis.md#one-melting-curve-in-the-whole-run): the check that every part of a run reads the same curve.
- [The Zalmoxis tutorial](https://proteus-framework.org/Zalmoxis/Tutorials/spider_tables.html#step-8-a-colder-melting-curve): the tables of both curves.
