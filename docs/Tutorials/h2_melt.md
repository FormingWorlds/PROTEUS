# Dissolve hydrogen in the magma ocean

This tutorial shows how the melt of a hydrogen-rich planet takes up molecular hydrogen (H$_2$), and what that does to its atmosphere.
You run the same planet twice, once with a solubility law for H$_2$ and once without one.
Then you check the hydrogen budget, follow the dissolved H$_2$ as the planet cools, and compare the 2 atmospheres.

By default the outgassing module CALLIOPE keeps all H$_2$ in the gas.
The setting `outgas.calliope.solubility_H2` names a law that dissolves H$_2$ in the melt.
[Hydrogen dissolved in the melt](../Explanations/h2_melt.md) explains the laws and their limits.

## Prerequisites

- PROTEUS installed with `bash install.sh` (see the [installation guide](../How-to/installation.md)), with the Aragog interior, and its environment active (`conda activate proteus`).
- CALLIOPE 26.12.23 or newer. `pip show fwl-calliope` prints the version.
- `FWL_DATA` set, with the interior data in it. The commands below use `--offline`, which skips the check for missing data. If the data is not there yet, leave out `--offline` in Step 2, and PROTEUS downloads it.
- `tomlkit`, `pandas` and `matplotlib`; all come with `pip install -e ".[develop]"`.

Run the commands from the PROTEUS folder. Run the Python blocks in one Python session, in the order of the steps.
The printed numbers on this page come from runs with CALLIOPE 26.12.23. From 26.12.28 on, the melt dissolves more H$_2$O and CO, and the pressures are lower: by 7 % for the molten planet at 4000 K.
Each of the 2 runs takes about 1 hour on 1 core, and up to 2 hours on a busy computer.

## Step 1: the configuration

The configuration is `input/tutorials/tutorial_h2_melt.toml`.
An Earth-mass planet at 1 AU cools from a magma ocean under a grey (dummy) atmosphere, with the Aragog interior and the CALLIOPE chemistry.
The mantle holds 5000 ppmw (parts per million by weight) of H, about 130 times the H of the Earth's oceans.
The run stops when the melt fraction of the mantle falls to 0.01.

```toml
[outgas]
    module       = "calliope"
    fO2_shift_IW = -2                # [log10 units]; the start offset that sets the O budget
    [outgas.calliope]
        solubility_H2 = "basalt_gilmore26"  # none | basalt_chaudhari25 | basalt_gilmore26
```

The structure is solved once, at the start (`update_interval = 0`), because it gives the dissolved H$_2$ no volume.

## Step 2: run the planet with the law

```console
proteus start --offline -c input/tutorials/tutorial_h2_melt.toml
```

The output goes to `output/tutorial_h2_melt/`.

## Step 3: run the same planet without the law

The block writes a copy of the configuration with `solubility_H2 = "none"` and its own output folder:

```python
import tomlkit

cfg = tomlkit.parse(open('input/tutorials/tutorial_h2_melt.toml').read())
cfg['params']['out']['path'] = 'tutorial_h2_gas'
cfg['outgas']['calliope']['solubility_H2'] = 'none'
open('output/tutorial_h2_gas.toml', 'w').write(tomlkit.dumps(cfg))
```

```console
proteus start --offline -c output/tutorial_h2_gas.toml
```

## Step 4: check the hydrogen budget

```python
import pandas as pd

melt = pd.read_csv('output/tutorial_h2_melt/runtime_helpfile.csv', sep=r'\s+')
gas = pd.read_csv('output/tutorial_h2_gas/runtime_helpfile.csv', sep=r'\s+')
for name, run in (('with the law', melt), ('without it', gas)):
    held = run['H_kg_atm'] + run['H_kg_liquid'] + run['H_kg_solid']
    error = (held / run['H_kg_total'] - 1).abs().max(skipna=False)
    lost = 1 - run['H_kg_total'].iloc[-1] / run['H_kg_total'].iloc[0]
    print(f"{name}: largest H error of a row {error:.1e}, H lost to space {lost:.1e} of the budget")
print('rows in which H2 and melt are 1 fluid:', int(melt['H2_miscible'].sum()))
```

The run printed:

```text
with the law: largest H error of a row 8.1e-09, H lost to space 9.5e-06 of the budget
without it: largest H error of a row 9.7e-09, H lost to space 9.0e-06 of the budget
rows in which H2 and melt are 1 fluid: 0
```

In each row gas, melt and solid together hold the H that the planet has. The planet loses about 10 ppm of its H to space. `H2_miscible` stays 0, because the surface pressure never reaches the 20 000 bar (2 GPa) from which H$_2$ and melt can mix in any proportion.

## Step 5: follow the dissolved H$_2$

The IW offset compares the oxygen fugacity of the gas with the iron-wüstite (IW) buffer, in powers of 10 (dex). A higher offset is a more oxidised gas. The column of H in dissolved H$_2$ leaves out the H that is dissolved as water.

The block first checks that both runs reached the melt fraction of 0.01 at which the configuration stops them. It then compares the first saved state at or below each melt fraction. The 2 runs reach a melt fraction at different temperatures, so the block prints both states:

```python
for name, run in (('with', melt), ('none', gas)):
    end = run.iloc[-1]
    assert end['Phi_global'] <= 0.01, f'{name}: the run stopped before the mantle was solid'
    print(f"{name:>5}: melt fraction {end['Phi_global']:.4f} after {end['Time']:.0f} yr")
print('  law  melt fraction  T_magma [K]  H in dissolved H2  P_surf [bar]  IW offset')
for phi in (1.0, 0.9, 0.5, 0.2, 0.05):
    for name, run in (('with', melt), ('none', gas)):
        row = run[run['Phi_global'] <= phi].iloc[0]
        print(f"{name:>5} {row['Phi_global']:14.3f} {row['T_magma']:12.0f}"
              f" {row['H2_kg_liquid'] / row['H_kg_total']:18.1%} {row['P_surf']:13.0f}"
              f" {row['fO2_shift_IW_derived']:+10.2f}")
```

The run printed:

```text
 with: melt fraction 0.0100 after 263672 yr
 none: melt fraction 0.0099 after 263641 yr
  law  melt fraction  T_magma [K]  H in dissolved H2  P_surf [bar]  IW offset
 with          1.000         3722              51.7%          2041      -1.34
 none          1.000         3732               0.0%          4167      -2.05
 with          0.899         2798              27.3%          3225      -1.78
 none          0.900         2809               0.0%          4376      -1.97
 with          0.499         1863               4.0%          5285      -1.48
 none          0.499         1881               0.0%          5712      -1.41
 with          0.200         1137               0.1%          7394      -0.70
 none          0.200         1140               0.0%          7846      -0.59
 with          0.050          840               0.0%          9103      -0.04
 none          0.050          842               0.0%          9702      +0.08
```

At the start the melt holds half of all H as dissolved H$_2$. The surface pressure is half of the pressure without the law, and the gas is 0.7 dex more oxidised, because the H$_2$ that dissolves takes H out of the gas and no O.

As the planet cools, the melt releases the H$_2$. At a melt fraction of 0.5 only 4 % of the H is still dissolved H$_2$, and the gas is now a little more reduced than without the law. The oxygen budget explains this. PROTEUS makes it once, for a fully molten mantle at 2173 K, and the melt now holds [less H$_2$ than in that state](../Explanations/h2_melt.md#what-happens-to-the-oxygen).

Both mantles freeze in almost the same time. The dummy atmosphere has a fixed opacity, so this run does not show the effect of the thinner atmosphere on cooling.

## Step 6: plot both runs

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharex=True, layout='constrained')
for run, label in ((melt, 'with the law'), (gas, 'without it')):
    axes[0].plot(run['T_magma'], 100 * run['H2_kg_liquid'] / run['H_kg_total'], label=label)
    axes[1].plot(run['T_magma'], run['fO2_shift_IW_derived'])
    axes[2].semilogy(run['T_magma'], run['P_surf'])
for ax, title in zip(axes, ('H in dissolved H$_2$ [%]', 'IW offset [dex]', 'Surface pressure [bar]')):
    ax.set_title(title)
    ax.set_xlabel('Magma temperature [K]')
axes[0].invert_xaxis()
fig.legend(loc='outside upper center', ncols=2)
fig.savefig('output/tutorial_h2_melt/h2_melt.png', dpi=150)
```

## Step 7: try it yourself

Start each experiment from the original configuration, change the values in `input/tutorials/tutorial_h2_melt.toml`, and repeat Steps 2 to 6. Step 3 then makes the run without the law for the same planet. A new run empties its output folder, so rename `output/tutorial_h2_melt` and `output/tutorial_h2_gas` first if you want to keep them.

- **Another law.** Set `outgas.calliope.solubility_H2 = "basalt_chaudhari25"`. This law rests on basalt melt at 1673 K and does not change with temperature, so the hot melt holds much less H$_2$.
- **Less hydrogen.** Set `planet.elements.H_mode = "oceans"` and `H_budget = 1.0`. Carbon gases then carry the pressure, and the law changes mainly the IW offset.
- **More hydrogen.** Set `planet.elements.H_budget = 50000`, still in ppmw. If the surface pressure passes 20 000 bar while the melt is above the critical temperature, `H2_miscible` is 1 and the split into gas and melt is a convention.

## How to add another law

1. Add the law to CALLIOPE: its equation in `SolubilityH2` and its name in `H2_LAWS` in `calliope/solubility.py`, and the pressures and temperatures of its data in `H2_RANGES` in `calliope/solve.py`. Test it against the data.
2. Raise the lowest CALLIOPE version in `pyproject.toml` to the release with the law.
3. Add the name to the choices of `solubility_H2` in `src/proteus/config/_outgas.py`, describe the law there, and run `python tools/generate_config_reference.py`.
4. Add the name with a label and a marker to `LAWS` in `tests/outgas/test_h2_law_validation.py`, and make the plots again with `pytest tests/outgas/test_h2_law_validation.py --validation-plots`. [Validation: hydrogen dissolved in the melt](../Validation/outgas/h2_melt.md) shows what the test checks.
