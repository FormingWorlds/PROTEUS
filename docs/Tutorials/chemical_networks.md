# Compare two chemical networks

This tutorial shows how the choice of the chemical network changes the gases of one atmosphere.
You run one short planet evolution. Then you run VULCAN on its last state twice, with the sulfur network of 2025 and with the one of 2024, and compare the mixing ratios.

The network is the list of gases and reactions that VULCAN solves. [Which sulfur network the chemistry uses](../Explanations/chemical_networks.md) explains what differs between the two.

## Prerequisites

- PROTEUS installed with `bash install.sh` (see the [installation guide](../How-to/installation.md)), with AGNI and SOCRATES, and its environment active (`conda activate proteus`).
- VULCAN installed with `bash tools/get_vulcan.sh` (see [optional modules](../How-to/optionalmodules_installation.md)).
- `FWL_DATA` and `RAD_DIR` set.
- `tomlkit`, `pandas` and `matplotlib`; all come with `pip install -e ".[develop]"`.

Run the commands from the PROTEUS folder. Run the Python blocks in one Python session, in the order of the steps.
The planet run took 66 minutes on a busy workstation and each chemistry run about 2 minutes, all on 1 thread.

## Step 1: the configuration

The configuration is `input/tutorials/tutorial_chemical_networks.toml`.
An Earth-mass planet at 1 AU from the Sun starts with 70 % of its mantle molten and cools until 30 % is left.
Its gas is reduced: the oxygen fugacity stays 4 log10 units below the iron-wüstite buffer (IW$-$4), so hydrogen and carbon monoxide dominate. Most of the sulfur stays dissolved in the magma, and the sulfur in the gas is H$_2$S.
The interior is a simple dummy, because the chemistry sees only the atmosphere. The climate is solved with AGNI, which VULCAN needs.

```toml
[atmos_chem]
    module = "vulcan"
    mode   = "none"                  # the chemistry runs with `proteus offchem`
    times  = "end"                   # on the last state of the run
    [atmos_chem.vulcan]
        network = "SNCHO"            # SNCHO | SNCHO_2024 | NCHO | CHO
```

## Step 2: run the planet

```console
proteus start -c input/tutorials/tutorial_chemical_networks.toml
```

The output goes to `output/tutorial_chemical_networks/`.

## Step 3: copy the run for the second network

One run folder holds the results of one network, so the 2024 network gets a copy of the run.
The block copies the folder and writes a configuration that points to the copy:

```python
import shutil

import tomlkit

shutil.copytree('output/tutorial_chemical_networks', 'output/tutorial_networks_2024')
cfg = tomlkit.parse(open('input/tutorials/tutorial_chemical_networks.toml').read())
cfg['params']['out']['path'] = 'tutorial_networks_2024'
cfg['atmos_chem']['vulcan']['network'] = 'SNCHO_2024'
open('output/tutorial_networks_2024.toml', 'w').write(tomlkit.dumps(cfg))
```

## Step 4: run the chemistry with each network

```console
proteus offchem -c input/tutorials/tutorial_chemical_networks.toml
proteus offchem -c output/tutorial_networks_2024.toml
```

Run them one after the other. VULCAN writes the compiled network into its own folder, so two runs with different networks at the same time would overwrite each other.

Each run writes `offchem/vulcan.csv`, a table of the mixing ratios from the top of the atmosphere down, and `data/<time>_chem.nc`, which also records the network file.

## Step 5: compare the gases

```python
import numpy as np
import pandas as pd

runs = {
    '2024': pd.read_csv('output/tutorial_networks_2024/offchem/vulcan.csv', sep=r'\s+'),
    '2025': pd.read_csv('output/tutorial_chemical_networks/offchem/vulcan.csv', sep=r'\s+'),
}


def at(table, gas, bar):
    """Mixing ratio of a gas at a pressure [bar], interpolated between the logarithms."""
    return 10 ** np.interp(np.log10(bar * 1e5), np.log10(table['p']), np.log10(table[gas]))


print('gas     1 bar: 2024     2025    1e-6 bar: 2024     2025')
for gas in ('H2', 'CO', 'H2S', 'CS2', 'CH3', 'CH2', 'C2H4'):
    low, high = [[at(runs[n], gas, bar) for n in runs] for bar in (1.0, 1e-6)]
    print(f'{gas:5s} {low[0]:14.2e} {low[1]:8.2e} {high[0]:17.2e} {high[1]:8.2e}')
```

The runs printed:

```text
gas     1 bar: 2024     2025    1e-6 bar: 2024     2025
H2          7.46e-01 7.46e-01          7.46e-01 7.46e-01
CO          1.95e-01 1.95e-01          1.95e-01 1.95e-01
H2S         2.93e-05 2.93e-05          2.65e-05 2.64e-05
CS2         2.14e-11 3.84e-12          2.06e-11 8.29e-11
CH3         1.24e-11 1.24e-11          1.51e-08 1.06e-08
CH2         1.52e-22 1.52e-22          2.52e-15 1.02e-09
C2H4        2.12e-10 2.12e-10          6.28e-09 4.96e-09
```

The abundant gases agree. The rare ones do not, and each difference has a reaction behind it:

- **CS$_2$ at 1 bar** falls by a factor of 6. The 2025 network exchanges CS$_2$ with SH and CS much faster, so CS$_2$ follows the falling temperature further up before it freezes in.
- **CS$_2$ at 1 microbar** rises by a factor of 4, because the 2025 network makes it there from S + HCS.
- **CH$_2$ at 1 microbar** rises from 10$^{-15}$ to 10$^{-9}$. The 2024 network removes it with NH$_2$ + CH$_2$ → NH$_3$ + CH, at a rate far above what collisions allow in cold gas. The 2025 network leaves that reaction out.

## Step 6: plot the gases

```console
python tools/plot_networks_tutorial.py output/tutorial_networks_2024 output/tutorial_chemical_networks --output output/networks.png
```

<figure markdown="span">
  ![Mixing ratios of four gases with both networks](../assets/tutorials/networks_profiles.avif#only-light){ width="90%" }
  ![Mixing ratios of four gases with both networks](../assets/tutorials/networks_profiles_dark.avif#only-dark){ width="90%" }
</figure>

The lines of H$_2$S lie on top of each other. For CS$_2$, CH$_2$ and CH$_3$ the distance between the dashed and the solid line is the effect of the network.

## What to try next

- Set `times = "all"` in both configurations to follow the difference along the cooling of the planet. Each snapshot takes one VULCAN run.
- Set `outgas.fO2_shift_IW = 2` and run the planet again. Which gases still depend on the network in oxidised gas?
- Ask for the 2024 network in the first run folder at another time, for example with `times = [1e3]`. PROTEUS stops and names the option that continues with the stored network.
