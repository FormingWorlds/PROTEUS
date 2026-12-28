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
On 1 thread of a busy server, the flat run took 14 minutes and the shell run 25 minutes, because it solves some atmospheres more than once. Most of the time goes into the first atmosphere, which AGNI starts from a single temperature.
The printed numbers come from runs with CALLIOPE 26.12.28. An older version has other solubility laws for H$_2$O and CO, so the pressures differ.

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
columns = ['Time', 'atm_mass_factor', 'atm_mass_factor_used', 'atm_mass_passes', 'P_surf', 'M_atm']
for name, run in (('shell', shell), ('flat layer', flat)):
    print(name)
    print(run[columns].to_string(float_format='%.4g'))
```

The block prints:

```text
shell
    Time  atm_mass_factor  atm_mass_factor_used  atm_mass_passes  P_surf     M_atm
0      0            1.344                 1.342                4   460.2 2.447e+21
1      0            1.344                 1.344                0   459.9 2.449e+21
2      0            1.344                 1.344                0   459.8 2.449e+21
3      1            1.344                 1.344                0   459.8 2.449e+21
4      2            1.344                 1.344                0   459.8 2.449e+21
5    102            1.341                 1.344                0   459.8 2.449e+21
6    202            1.339                 1.341                0   460.4 2.447e+21
7  689.1            1.328                  1.33                1   462.8 2.439e+21
8   1307            1.317                 1.319                1   465.1 2.431e+21
9   2095            1.307                 1.309                1   467.4 2.424e+21
10  3095            1.297                 1.299                1   469.6 2.417e+21
flat layer
    Time  atm_mass_factor  atm_mass_factor_used  atm_mass_passes  P_surf     M_atm
0      0            1.323                     1                0   523.6 2.075e+21
1      0            1.323                     1                0   523.6 2.075e+21
2      0            1.323                     1                0   523.6 2.075e+21
3      1            1.323                     1                0   523.6 2.075e+21
4      2            1.323                     1                0   523.6 2.075e+21
5    102            1.321                     1                0   523.6 2.075e+21
6    202            1.319                     1                0   523.6 2.075e+21
7  707.6            1.308                     1                0   523.6 2.075e+21
8   1347            1.297                     1                0   523.6 2.075e+21
9   2161            1.287                     1                0   523.7 2.075e+21
10  3161            1.278                     1                0   523.7 2.075e+21
```

In row 0 the outgassing starts with a flat layer, $c = 1$, and the column of AGNI then gives $c = 1.323$. The shell run solves the outgassing and the column 4 more times in this row (`atm_mass_passes`), until the gas mass fits the column. The flat run repeats nothing. The pressure is then 460 bar, 12 % below the 524 bar of the flat layer.

The factor of 1.34 alone would give 390 bar. This block shows why the pressure falls less:

```python
ratio = shell.iloc[0] / flat.iloc[0]
for key, meaning in (('P_surf', 'surface pressure'), ('M_atm', 'gas mass'), ('O_kg_total', 'oxygen of the planet')):
    print(f'{key:10s} shell / flat layer = {ratio[key]:.3f}   ({meaning})')
```

The block prints:

```text
P_surf     shell / flat layer = 0.879   (surface pressure)
M_atm      shell / flat layer = 1.179   (gas mass)
O_kg_total shell / flat layer = 0.962   (oxygen of the planet)
```

The magma ocean holds less dissolved gas at a lower pressure, and the atmosphere gains 18 % of mass from it. The oxygen budget is also 4 % lower, because the start makes it again with each new factor ([The oxygen budget at the start](../Explanations/gas_mass.md#partial-pressures-and-oxygen-at-the-start)).

As the planet cools, the atmosphere shrinks. Then $c$ falls, and the pressure slowly rises. In the last 4 rows $c$ falls by more than 0.4 % per step, and each of these rows makes 1 repeat.

## Step 5: check the gas mass

The gas mass and the surface pressure of each row obey $M_\mathrm{gas} = c\,4\pi R^2 p_s / g$, with the factor that the outgassing used. The block checks the last row:

```python
import numpy as np

for name, run in (('shell', shell), ('flat layer', flat)):
    row = run.iloc[-1]
    layer = 4 * np.pi * row['R_int'] ** 2 * row['P_surf'] * 1e5 / row['gravity']  # flat gas mass [kg]
    print(f"{name}: M_atm = {row['M_atm'] / layer:.4f} flat gas masses, "
          f"factor used {row['atm_mass_factor_used']:.4f}, "
          f"the AGNI column holds {row['atm_mass_factor']:.4f}")
```

The block prints:

```text
shell: M_atm = 1.2986 flat gas masses, factor used 1.2986, the AGNI column holds 1.2968
flat layer: M_atm = 1.0000 flat gas masses, factor used 1.0000, the AGNI column holds 1.2777
```

In the shell run, the gas mass of the chemistry is 1.299 flat masses, and the column above it holds 1.297. The 2 differ by 0.1 %, because PROTEUS repeats the outgassing of a row until the difference is below 0.4 % ([The gas mass fits the column of its own row](../Explanations/gas_mass.md#the-gas-mass-fits-the-column-of-its-own-row)).
In the flat run, the chemistry has exactly 1 flat mass of gas, but the column above it holds 1.28 of them. So the AGNI column holds 28 % more gas than the element budget of the planet provides.

## Step 6: try it yourself

Change the configuration of Step 2, one change at a time, and run both variants again:

- Set `fO2_shift_IW = -2.0`. The gas is then 87 % H$_2$ by mole, with H$_2$O and CO, at a mean molar mass of 4.5 instead of 7.6 g/mol. At the start the column `atm_extended` is 1 and the log has a warning. `atm_mass_factor` still records the factor of the bound part, about 2, and `atm_mass_factor_used` stays 1. In the last 2 rows the column is cooler and `atm_extended` is 0. The outgassing then takes the factor, 1.6, and the pressure falls from 658 to 466 bar in 1 row.
- Set `H_budget = 100.0` and `C_budget = 1000.0`. The gas is then heavier, and $c$ is much closer to 1, so the 2 runs differ less.
