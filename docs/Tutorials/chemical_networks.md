# Compare two chemical networks

This tutorial shows how the choice of the chemical network changes the gases of one atmosphere.
You run one short planet evolution. Then you run VULCAN on its last state twice, with the sulfur network of 2025 and with the one of 2024, and compare the mixing ratios.

The network is the list of gases and reactions that VULCAN solves. [Which sulfur network the chemistry uses](../Explanations/chemical_networks.md) explains what differs between the two.

## Prerequisites

- PROTEUS installed with `bash install.sh` (see the [installation guide](../How-to/installation.md)), with AGNI and SOCRATES, and its environment active (`conda activate proteus`).
- VULCAN installed with `bash tools/get_vulcan.sh` (see [optional modules](../How-to/optionalmodules_installation.md)).
- `FWL_DATA` and `RAD_DIR` set.
- `tomlkit`, `pandas` and `matplotlib`; all come with `pip install -e ".[develop]"`.

Run the commands from the PROTEUS folder. The paths below use the default `output/` folder; with a [relocated output root](../How-to/usage_running.md#relocating-the-output-root), change them. Run the Python blocks in one Python session, in the order of the steps.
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
The block copies the folder and writes a configuration that points to the copy. `output/tutorial_networks_2024` must not exist yet:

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

Before you compare, look into `offchem.log` of both folders. If it holds the warning `did not reach a settled steady state`, see [When the chemistry does not settle](../How-to/usage_postprocessing.md#when-the-chemistry-does-not-settle). Both runs print `Temperatures exceed the valid range of Gibbs free energy.`: above 2.5 × 10$^{-8}$ bar the column is colder than 200 K, where the Gibbs energies of VULCAN start. The pressures compared below lie deeper.

## Step 5: compare the gases

```python
import numpy as np
import pandas as pd

runs = {
    '2024': pd.read_csv('output/tutorial_networks_2024/offchem/vulcan.csv', sep=r'\s+'),
    '2025': pd.read_csv('output/tutorial_chemical_networks/offchem/vulcan.csv', sep=r'\s+'),
}


def at(table, gas, bar):
    """Mixing ratio of a gas at a pressure [bar], between the logarithms; NaN outside the column."""
    x, xp, fp = np.log10(bar * 1e5), np.log10(table['p']), np.log10(table[gas])
    return 10 ** np.interp(x, xp, fp, left=np.nan, right=np.nan)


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
CS2         2.15e-11 3.85e-12          2.07e-11 8.29e-11
CH3         1.24e-11 1.24e-11          1.51e-08 1.06e-08
CH2         1.52e-22 1.52e-22          2.54e-15 1.02e-09
C2H4        2.12e-10 2.12e-10          6.28e-09 4.96e-09
```

The abundant gases agree. The rare ones do not, and each difference has a reaction behind it:

- **CS$_2$ at 1 bar** falls by a factor of 6. Deeper down, between about 1300 and 1100 K, methane falls below its equilibrium with CO. The reactions of thioformaldehyde (H$_2$CS) in the 2025 network pull CS$_2$ down with it.
- **CS$_2$ at 1 microbar** rises by a factor of 4. Two additions of the 2025 network make it there: the reactions of H$_2$CS and S + HCS → CS$_2$ + H.
- **CH$_3$ at 1 microbar** falls by 30 %, because S + CH$_3$ → H$_2$CS + H uses it up. The fall is much larger at 0.2 mbar.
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

- **Follow the cooling.** Set `times = "all"` in both configurations and run Step 4 again. Each snapshot takes one VULCAN run.
- **Try oxidised gas.** Copy the first configuration, give the copy a new `params.out.path`, set `outgas.fO2_shift_IW = 2` and repeat the steps with new folder names. Which gases still depend on the network? A second start in the same folder would delete the first results.
- **Meet the check.** Set `network = "SNCHO_2024"` and `times = [1e3]` in the first configuration and run `proteus offchem`. PROTEUS stops and names the option that continues with the stored network. Set both keys back.

## How to add a network

A new option needs a network file that VULCAN can read, in its `thermo/` folder, and 3 entries in PROTEUS. The option `"SNCHO_2024"` shows each of them:

1. `NETWORK_FILES` in `src/proteus/atmos_chem/vulcan_network.py` gives the file for each value of `photo_on`. The check of the stored results uses the same table.
2. The validator of `network` in `src/proteus/config/_atmos_chem.py` lists the name. `valid_photo_on` refuses `photo_on = false` for a network that has no file for it.
3. `network_settings` in `src/proteus/atmos_chem/vulcan.py` gives the elements, the gases to plot and the gases that scatter light.

If the file has a condensation reaction, `CHEM_CONDENSATE_DENSITY` in `src/proteus/utils/constants.py` must hold the density of that condensate. Then run `pytest tests/atmos_chem tests/config/test_atmos_chem_validators.py` and this comparison with the new name.
