# Outgas a hydrogen-rich atmosphere

This tutorial shows how much gas an extended atmosphere holds, and what that does to the surface pressure.
You first compute the mass factor $c$ of 3 gases.
Then you run a planet with much hydrogen twice: once with the gas mass of a shell, once with the gas mass of a flat layer, and compare the 2 atmospheres.

The mass factor $c$ is the gas mass of a shell around the planet over that of a flat layer with the same surface pressure.
For heavy gas it is close to 1. Hot and light gas reaches far out, and $c$ grows.
[Gas mass of an extended atmosphere](../Explanations/gas_mass.md) explains why.

## Prerequisites

- PROTEUS installed with `bash install.sh` (see the [installation guide](../How-to/installation.md)), with AGNI and SOCRATES, and its environment active (`conda activate proteus`).
- `FWL_DATA` and `RAD_DIR` set. The commands below use `--offline`, which skips the check for missing data. If the data is not there yet, leave out `--offline` in Step 2, and PROTEUS downloads it.
- `tomlkit` and `pandas`; both come with `pip install -e ".[develop]"`.

Run the commands from the PROTEUS folder. Run the Python blocks in one Python session, in the order of the steps.
Each run took about 15 minutes on 1 thread of a busy desktop computer. Most of that time goes into the first atmosphere, which AGNI starts from a single temperature.

## Step 1: the mass factor of 3 gases

`shell_mass_factor` computes $c$ from the pressure $p$ and the ratio $p/\rho$ of each level, with $\rho$ the gas density.
The block gives it an Earth with 100 bar of gas at one temperature:

```python
import numpy as np
from scipy.constants import R as R_gas
from proteus.atmos_clim.gas_shell import EXTENDED_SLOPE, shell_mass_factor

R, g, r_hill = 6.371e6, 9.81, 1.5e9  # ground radius [m], gravity [m s-2], Hill radius [m] of the Earth
p = np.geomspace(1e7, 1.0, 200)  # from 100 bar down to 1 Pa [Pa]
print('gas     T [K]   lambda       c   extended')
for name, mu in (('CO2', 0.04401), ('H2O', 0.01802), ('H2', 0.002016)):
    for T in (1000.0, 2000.0):
        p_over_rho = np.full_like(p, R_gas * T / mu)  # one temperature, ideal gas [J kg-1]
        c, growth = shell_mass_factor(p, p_over_rho, R, g, r_hill)
        extended = growth > EXTENDED_SLOPE  # c depends on where the shell ends
        print(f'{name:4s} {T:8.0f} {g * R * mu / (R_gas * T):8.1f} {c:7.3f}   {extended}')
```

The block prints:

```text
gas     T [K]   lambda       c   extended
CO2      1000    330.8   1.012   False
CO2      2000    165.4   1.025   False
H2O      1000    135.5   1.031   False
H2O      2000     67.7   1.064   False
H2       1000     15.2   1.423   False
H2       2000      7.6   1.971   True
```

`lambda` is the number of scale heights in one planet radius, $\lambda = g R \mu / (R_\mathrm{gas} T)$, with $\mu$ the molar mass.
A light gas ($\mu$ small) and a hot gas ($T$ large) have a small $\lambda$ and a large $c$: $c$ is about $1 + 4/\lambda$ while $\lambda$ is large.
Hydrogen at 2000 K has `extended` = `True`: so much of its gas is far out that $c$ depends on where the atmosphere ends. PROTEUS keeps the flat mass for such an atmosphere. When it cools in a run, it keeps the flag for a while longer ([Where the shell ends](../Explanations/gas_mass.md#where-the-shell-ends)).

## Step 2: run the planet with the mass of the shell

The configuration is `input/tutorials/tutorial_gas_mass.toml`: an Earth-mass planet at 1 AU with 1000 ppm of H in its mantle, dummy interior and structure modules, the CALLIOPE chemistry and the AGNI atmosphere. The ground starts at 4000 K, and the run stops after 10 steps.
Its gas mass setting is the default:

```toml
[outgas]
module         = "calliope"
fO2_shift_IW   = -1.0
spherical_mass = true  # the gas mass of the shell; false gives a flat layer
```

```console
proteus start --offline -c input/tutorials/tutorial_gas_mass.toml
```

The output goes to `output/tutorial_gas_mass/`. The log says which gas mass the run uses:

```text
[ INFO  ] Gas mass per surface pressure: the shell of the last AGNI column (outgas.spherical_mass = true)
```

## Step 3: run it with the mass of a flat layer

The block writes a copy of the configuration with `spherical_mass = false` and its own output folder:

```python
import tomlkit

cfg = tomlkit.parse(open('input/tutorials/tutorial_gas_mass.toml').read())
cfg['params']['out']['path'] = 'tutorial_gas_flat'
cfg['outgas']['spherical_mass'] = False
open('output/tutorial_gas_flat.toml', 'w').write(tomlkit.dumps(cfg))
```

```console
proteus start --offline -c output/tutorial_gas_flat.toml
```

## Step 4: read the factor and the pressure

```python
import pandas as pd

shell = pd.read_csv('output/tutorial_gas_mass/runtime_helpfile.csv', sep=r'\s+')
flat = pd.read_csv('output/tutorial_gas_flat/runtime_helpfile.csv', sep=r'\s+')
columns = ['Time', 'atm_mass_factor', 'atm_mass_factor_used', 'P_surf', 'M_atm']
for name, run in (('shell', shell), ('flat layer', flat)):
    print(name)
    print(run[columns].to_string(float_format='%.4g'))
```

The block prints:

```text
shell
    Time  atm_mass_factor  atm_mass_factor_used  P_surf     M_atm
0      0            1.355                     1   678.6 2.689e+21
1      0            1.371                 1.355   580.1 3.116e+21
2      0            1.372                 1.371   576.5 3.133e+21
3      1            1.372                 1.372   576.4 3.133e+21
4      2            1.372                 1.372   576.4 3.133e+21
5    102            1.369                 1.372   576.4 3.133e+21
6    202            1.367                 1.369     577 3.131e+21
7  789.2            1.354                 1.367   577.6 3.129e+21
8   1534            1.342                 1.354   581.1 3.118e+21
9   2486            1.331                 1.342   584.2 3.108e+21
10  3486            1.322                 1.331   587.3 3.098e+21
flat layer
    Time  atm_mass_factor  atm_mass_factor_used  P_surf     M_atm
0      0            1.355                     1   678.6 2.689e+21
1      0            1.355                     1   678.6 2.689e+21
2      0            1.355                     1   678.6 2.689e+21
3      1            1.355                     1   678.6 2.689e+21
4      2            1.355                     1   678.6 2.689e+21
5    102            1.353                     1   678.6 2.689e+21
6    202            1.351                     1   678.6 2.689e+21
7    834            1.339                     1   678.6 2.689e+21
8   1635            1.327                     1   678.6  2.69e+21
9   2635            1.316                     1   678.7  2.69e+21
10  3635            1.307                     1   678.7  2.69e+21
```

Row 0 is the same in both runs: no atmosphere column exists yet, so the outgassing uses $c = 1$. From row 1 on, the shell run uses the factor of the row before, `atm_mass_factor_used`. After 3 rows the pressure stays near 576 bar, 15 % below the 679 bar of the flat layer.

The factor of 1.37 alone would give 495 bar. The pressure falls less, because the magma ocean holds less dissolved gas at a lower pressure: the atmosphere gains 17 % of mass from it. The oxygen budget is also 5 % lower, because the start makes it again with each new factor ([The oxygen budget at the start](../Explanations/gas_mass.md#how-the-outgassing-uses-the-mass-factor)).
As the planet cools, the atmosphere shrinks. Then $c$ falls, and the pressure slowly rises.

## Step 5: check the gas mass

The gas mass and the surface pressure of each row obey $M_\mathrm{gas} = c\,4\pi R^2 p_s / g$, with the factor that the outgassing used. The block checks the last row:

```python
import numpy as np

for name, run in (('shell', shell), ('flat layer', flat)):
    row = run.iloc[-1]
    layer = 4 * np.pi * row['R_int'] ** 2 * row['P_surf'] * 1e5 / row['gravity']  # flat gas mass [kg]
    print(f"{name}: M_atm = {row['M_atm'] / layer:.4f} flat gas masses, "
          f"the AGNI column holds {row['atm_mass_factor']:.4f}")
```

The block prints:

```text
shell: M_atm = 1.3309 flat gas masses, the AGNI column holds 1.3221
flat layer: M_atm = 1.0000 flat gas masses, the AGNI column holds 1.3069
```

In the shell run, the gas mass of the chemistry is 1.331 flat masses, and the column above it holds 1.322. The factor in use is one row old, so the 2 differ by 0.7 % while the atmosphere shrinks in steps of 1000 years.
In the flat run, the chemistry has exactly 1 flat mass of gas, but the column above it holds 1.31 of them. The run has no source for the other 31 %: its atmosphere is too heavy for its element budget.

## Step 6: try it yourself

Change the configuration of Step 2, one change at a time, and run both variants again:

- Set `fO2_shift_IW = -2.0`. The gas is then mostly H$_2$ and CO, at a mean molar mass of 4.3 instead of 7.2 g/mol. At the start the column `atm_extended` is 1 and the log has a warning. `atm_mass_factor` still records the factor of the bound part, about 2, and `atm_mass_factor_used` stays 1.
- Set `H_budget = 100.0` and `C_budget = 1000.0`. The gas is then heavier, and $c$ is much closer to 1, so the 2 runs differ less.
