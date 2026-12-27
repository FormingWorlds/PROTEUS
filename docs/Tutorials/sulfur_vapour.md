# Sulfur vapour with S$_2$ to S$_8$

This tutorial shows how the larger molecules of sulfur change the cooling of a planet with a sulfur-rich atmosphere.
You run the same planet twice, with and without the setting `outgas.sulfur_vapour`.
Then you read which molecules the gas holds, compare the 2 atmospheres, and see how much faster the planet loses its heat.

In hot, thin gas, sulfur vapour is S$_2$.
In dense or cool gas, S$_2$ joins into molecules of 3 to 8 atoms and releases heat.
[Sulfur vapour S$_2$ to S$_8$](../Explanations/sulfur_vapour.md) explains the reactions and the terms *model gas* and *true gas*.

## Prerequisites

- PROTEUS installed with `bash install.sh` (see the [installation guide](../How-to/installation.md)), with the AGNI atmosphere, and its environment active (`conda activate proteus`).
- `FWL_DATA` and `RAD_DIR` set; the first run downloads the spectral data.
- `tomlkit`, `pandas` and `matplotlib`; all come with `pip install -e ".[develop]"`.

Run the commands from the PROTEUS folder. Run the Python blocks in one Python session, in the order of the steps.

## Step 1: the configuration

The configuration is `input/tutorials/tutorial_sulfur_vapour.toml`.
It is a planet of 1 Earth mass at 0.5 AU from a Sun-like star.
It has 3000 ppm of sulfur, 30 ppm of hydrogen, 30 ppm of carbon and 100 ppm of nitrogen, by mass of the mantle.
The oxygen follows from `outgas.fO2_shift_IW = 3`: a molten mantle at 2173 K would have an oxygen fugacity 3 log10 units above that of the iron-wüstite (IW) buffer.
The mantle has 1 temperature (the dummy interior) and starts at 1600 K with a third of it molten, so a run takes 10 to 20 minutes.

The setting that this tutorial is about is:

```toml
[outgas]
    module        = "calliope"
    sulfur_vapour = true
```

The setting needs CALLIOPE for the chemistry and AGNI for the atmosphere. PROTEUS stops with an error message for other modules.

!!! note "This planet shows an effect and is no prediction"
    The melt of this planet holds more sulfur than a real melt can: 0.65 % by mass at 1600 K, against a limit of 0.26 %.
    A real mantle would form a separate liquid of iron sulfide, which CALLIOPE leaves out.
    You see a warning about this in the log. The [limits](../Explanations/sulfur_vapour.md#limits) say more.

## Step 2: run the planet with the larger molecules

```console
proteus start -c input/tutorials/tutorial_sulfur_vapour.toml
```

The output goes to `output/tutorial_sulfur_vapour/`.
The run stops when the melt fraction of the mantle falls below 0.17, at a magma temperature of 1502 K. The last row can lie a little below it.

## Step 3: run the same planet with S$_2$ alone

The block writes a copy of the configuration with the setting off and its own output folder:

```python
import tomlkit

cfg = tomlkit.parse(open('input/tutorials/tutorial_sulfur_vapour.toml').read())
cfg['params']['out']['path'] = 'tutorial_sulfur_vapour_off'
cfg['outgas']['sulfur_vapour'] = False
open('input/tutorials/tutorial_sulfur_vapour_off.toml', 'w').write(tomlkit.dumps(cfg))
```

```console
proteus start --offline -c input/tutorials/tutorial_sulfur_vapour_off.toml
```

The 2 planets hold the same mass of hydrogen, carbon, nitrogen and sulfur.
Their oxygen differs by 0.05 %, because both start from the same offset to the IW buffer and the gas with S$_3$ to S$_8$ has other molecules.

## Step 4: which molecules does the gas hold?

`S2_bar` is the pressure of S$_2$ at the ground, and `S3_S8_bar` the pressure of the larger molecules together:

```python
import pandas as pd

runs = {
    name: pd.read_csv(f'output/{path}/runtime_helpfile.csv', sep=r'\s+').query('P_surf > 0')
    for name, path in (
        ('S2 to S8', 'tutorial_sulfur_vapour'),
        ('S2 alone', 'tutorial_sulfur_vapour_off'),
    )
}
for name, df in runs.items():
    print(name)
    for T in (1600, 1550, 1500):
        row = df.iloc[(df['T_magma'] - T).abs().argmin()]
        print(f"  {row['T_magma']:.0f} K: P_surf {row['P_surf']:.0f} bar, "
              f"S2 {row['S2_bar']:.0f} bar, S3 to S8 {row['S3_S8_bar']:.0f} bar")
```

The output is:

```text
S2 to S8
  1600 K: P_surf 935 bar, S2 222 bar, S3 to S8 58 bar
  1547 K: P_surf 1186 bar, S2 318 bar, S3 to S8 146 bar
  1501 K: P_surf 1562 bar, S2 396 bar, S3 to S8 322 bar
S2 alone
  1600 K: P_surf 850 bar, S2 231 bar, S3 to S8 0 bar
  1549 K: P_surf 983 bar, S2 349 bar, S3 to S8 0 bar
  1502 K: P_surf 1195 bar, S2 541 bar, S3 to S8 0 bar
```

As the mantle freezes, its sulfur goes into the gas, and denser gas holds more of the larger molecules.
At 1600 K their pressure is a quarter of that of S$_2$, and at 1501 K four fifths.
The pressure of S$_2$ is lower than in the second run.
The sulfur in the melt follows this pressure, so the melt holds less sulfur.
More sulfur is then in the gas, and the surface pressure is higher.

## Step 5: how fast does the planet lose heat?

`F_atm` is the heat flux through the atmosphere. The block plots it against the temperature of the magma, because the 2 runs reach the same temperature at different times:

```python
import matplotlib.pyplot as plt

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 4))
for name, df in runs.items():
    ax.plot(df['T_magma'], df['F_atm'], label=name)
    ax2.plot(df['Time'], df['T_magma'], label=name)
ax.set(xlabel='Temperature of the magma [K]', ylabel='Heat loss [W m$^{-2}$]', yscale='log')
ax.invert_xaxis()
ax2.set(xlabel='Time [yr]', ylabel='Temperature of the magma [K]', xscale='log')
ax.legend()
fig.tight_layout()
fig.savefig('output/tutorial_sulfur_vapour/heat_loss.png', dpi=150)
```

![Heat loss against the temperature of the magma, and this temperature against time, with and without the larger sulfur molecules](../assets/tutorials/sulfur_vapour/heat_loss.avif#only-light){ width="100%" }
![Heat loss against the temperature of the magma, and this temperature against time, with and without the larger sulfur molecules](../assets/tutorials/sulfur_vapour/heat_loss_dark.avif#only-dark){ width="100%" }

The left panel shows the heat loss against the temperature of the magma, which falls from left to right.
With the larger molecules, the planet loses 6100 W m$^{-2}$ at 1600 K and 5300 W m$^{-2}$ at 1502 K.
With S$_2$ alone it loses 970 and 240 W m$^{-2}$.
The right panel shows the temperature of the magma against time.
The magma cools from 1600 to 1502 K in 6400 years, and with S$_2$ alone in 90 000 years.

This difference is the sum of 2 changes: the reaction in the atmosphere, and the other composition and pressure of the gas at the ground.
The reaction works like this.
Gas that rises from the magma cools, and S$_2$ joins into larger molecules and releases heat.
At the start, the temperature at 0.1 bar is 644 K in the first run and 407 K in the second.
Hotter gas sends more light to space.

The heat loss of the first run has a maximum near 1535 K.
In the rows after it, sulfur condenses in the atmosphere, at about 220 bar and 1220 K, and rains out.
The gas above then holds less sulfur, and its reaction releases less heat.

2 effects are not in these numbers.
S$_3$ to S$_8$ absorb no light in the model, and the heat of condensation is not counted.
The [limits](../Explanations/sulfur_vapour.md#limits) on the Explanation page say how large the first effect can be.

## Step 6: check the sums yourself

The pressures of all gases and `S3_S8_bar` add up to `P_surf`, and the mixing ratios add up to 1:

```python
from proteus.utils.constants import gas_list

df = runs['S2 to S8']
bars = sum(df[f'{gas}_bar'] for gas in gas_list) + df['S3_S8_bar']
shares = sum(df[f'{gas}_vmr'] for gas in gas_list)
print((bars / df['P_surf'] - 1).abs().max(), (shares - 1).abs().max())
```

Both numbers are below 1e-6. PROTEUS makes the same check in each row and stops the run if it fails.
`S2_vmr` counts all atoms of S$_2$ to S$_8$ as S$_2$, so it is larger than `S2_bar / P_surf`.

## Step 7: try it yourself

Change 1 value, and compare the pressure of S$_3$ to S$_8$ at 1600 K and 1500 K with that of Step 4:

- `planet.elements.H_budget = 300.0` (ppm; 30 in Step 1): a part of the sulfur goes into H$_2$S. At 1501 K the larger molecules have 190 bar instead of 322 bar.
- `outgas.fO2_shift_IW = 2` (3 in Step 1): the melt keeps more sulfur, so the gas is thinner. At 1600 K the larger molecules have 1.8 bar instead of 58 bar.
- `planet.elements.S_budget = 300.0` (ppm; 3000 in Step 1): the gas holds little sulfur, and thin vapour is S$_2$. At 1600 K the larger molecules have 0.05 bar.
