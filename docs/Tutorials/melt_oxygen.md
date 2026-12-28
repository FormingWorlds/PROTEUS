# Follow the oxygen of sulfur and nitrogen in the melt

This tutorial shows how sulfur and nitrogen in a magma ocean decide how oxidised a planet becomes.
You run the same planet twice, once with the oxygen that they set free from the silicate and once without it.
Then you check the oxygen budget, compare the 2 atmospheres as the mantle freezes, and find the rows in which the melt holds too much sulfur.

A reduced melt dissolves sulfur as S$^{2-}$ and part of the nitrogen as N$^{3-}$.
They take the place of oxygen ions of the silicate, 1 O per S and 1.5 O per N, and this oxygen joins the volatiles.
When the mantle freezes, the silicate takes it back.
[Oxygen from sulfur and nitrogen in the melt](../Explanations/melt_oxygen.md) explains the chemistry and its limits.

## Prerequisites

- PROTEUS installed with `bash install.sh` (see the [installation guide](../How-to/installation.md)), and its environment active (`conda activate proteus`).
- A CALLIOPE release with the setting `melt_oxygen`. With an older one the run stops at its start, and the message gives the command to update.
- `tomlkit`, `pandas` and `matplotlib`; all come with `pip install -e ".[develop]"`.

Run the commands from the PROTEUS folder. Run the Python blocks in one Python session, in the order of the steps.
Each run takes about half a minute, because the interior, the structure, the star, the escape and the atmosphere are dummy modules. Only the chemistry is the real one, from CALLIOPE.

## Step 1: the configuration

The configuration is `input/tutorials/tutorial_melt_oxygen.toml`.
A planet of 1 Earth mass starts molten and very reduced, 3 log units below the iron-wüstite (IW) buffer.
Its mantle holds 1000 ppmw (parts per million by weight) of S, 300 ppmw of N, and 100 ppmw each of H and C.
The run stops when 1 % of the mantle is still molten.

```toml
[planet]
    fO2_source = "from_O_budget"        # the fO2 follows the oxygen that the planet keeps

[outgas]
    module       = "calliope"
    fO2_shift_IW = -3                   # [log10 units]; the start offset
    [outgas.calliope]
        melt_oxygen = "sulfide_nitride" # none | sulfide | sulfide_nitride
```

`"sulfide_nitride"` is the default. The file states it so that you can see where to change it.

## Step 2: run the planet with the oxygen from the silicate

```console
proteus start --offline -c input/tutorials/tutorial_melt_oxygen.toml
```

The output goes to `output/tutorial_melt_oxygen/`.

## Step 3: run the same planet without it

The block writes a copy of the configuration with `melt_oxygen = "none"` and its own output folder:

```python
import tomlkit

cfg = tomlkit.parse(open('input/tutorials/tutorial_melt_oxygen.toml').read())
cfg['params']['out']['path'] = 'tutorial_melt_oxygen_none'
cfg['outgas']['calliope']['melt_oxygen'] = 'none'
open('output/tutorial_melt_oxygen_none.toml', 'w').write(tomlkit.dumps(cfg))
```

```console
proteus start --offline -c output/tutorial_melt_oxygen_none.toml
```

## Step 4: check the oxygen budget

The oxygen of the volatiles is `O_kg_total`. The oxygen that the silicate gave up is `O_kg_from_silicate`.
The budget is the first less the second. Only escape changes it here, so budget and escaped oxygen together must stay constant.

```python
import pandas as pd

both = pd.read_csv('output/tutorial_melt_oxygen/runtime_helpfile.csv', sep=r'\s+')
none = pd.read_csv('output/tutorial_melt_oxygen_none/runtime_helpfile.csv', sep=r'\s+')
year = 3.15576e7  # [s]
for name, run in (('sulfide_nitride', both), ('none', none)):
    start, end = run.iloc[0], run.iloc[-1]
    budget = run['O_kg_total'] - run['O_kg_from_silicate']
    escaped = (run['esc_rate_O'] * run['Time'].diff().fillna(0) * year).cumsum()
    error = (budget + escaped - budget.iloc[0]).abs().max() / start['O_kg_total']
    print(f"{name}: O of the volatiles {start['O_kg_total']:.3e} kg at the start,"
          f" {end['O_kg_total']:.3e} kg at the end")
    print(f"   from the silicate {start['O_kg_from_silicate'] / start['O_kg_total']:.1%} at the start,"
          f" {end['O_kg_from_silicate'] / end['O_kg_total']:.1%} at the end")
    print(f"   escaped {escaped.iloc[-1] / start['O_kg_total']:.1e} of it, budget closes to {error:.0e}")
```

The run printed:

```text
sulfide_nitride: O of the volatiles 3.394e+21 kg at the start, 1.841e+21 kg at the end
   from the silicate 61.5% at the start, 29.0% at the end
   escaped 2.1e-04 of it, budget closes to 8e-16
none: O of the volatiles 3.405e+21 kg at the start, 3.405e+21 kg at the end
   from the silicate 0.0% at the start, 0.0% at the end
   escaped 2.2e-04 of it, budget closes to 5e-16
```

In both runs the budget closes to round-off. The oxygen of the volatiles does not stay constant in the first run: it falls by almost half. The silicate takes back what it gave, less the part that the last 1 % of melt still holds. The second run keeps all of it in the volatiles.

## Step 5: compare the 2 planets as they freeze

The block takes the first row at or below each melt fraction:

```python
columns = ['Phi_global', 'fO2_shift_IW_derived', 'P_surf', 'H2_bar', 'H2O_bar', 'SO2_bar', 'H2S_bar']
print('            run   melt     IW   P_surf     H2    H2O     SO2    H2S')
for phi in (1.0, 0.5, 0.1, 0.05, 0.01):
    for name, run in (('sulfide_nitride', both), ('none', none)):
        row = run[run['Phi_global'] <= phi].iloc[0]
        print('{:>15} {:6.3f} {:+6.2f} {:8.1f} {:6.1f} {:6.1f} {:7.3f} {:6.1f}'.format(name, *row[columns]))
```

The run printed, with pressures in bar:

```text
            run   melt     IW   P_surf     H2    H2O     SO2    H2S
sulfide_nitride  1.000  -3.10    372.6   51.8    1.6   0.000    0.0
           none  1.000  -3.04    373.7   48.5    1.6   0.000    0.0
sulfide_nitride  0.497  -2.40    411.4   86.4    5.9   0.000    0.2
           none  0.497  -1.86    409.9   51.5    6.5   0.000    0.3
sulfide_nitride  0.100  -0.16    571.3  116.7   92.9   0.002   35.3
           none  0.099  +0.57    588.2   60.5  111.9   0.031   42.4
sulfide_nitride  0.050  +0.30    785.8  136.1  181.5   0.014  127.1
           none  0.050  +1.94    896.8   29.4  257.4   3.571  165.0
sulfide_nitride  0.009  +0.51   1254.4  162.8  272.5   0.043  439.2
           none  0.009  +2.97   1673.6   22.2  626.3  74.354  367.4
```

The 2 planets start alike. Without the oxygen from the silicate the planet ends 2.5 log units more oxidised, with 7 times less H$_2$, 2.3 times more water, and 74 bar of SO$_2$ where the first run has 0.04 bar.

The difference grows late. At 50 % melt it is 0.5 log units, because almost all sulfur is still in the melt. Most of it leaves below 10 % melt.

## Step 6: find the rows with an overfull melt

A melt can hold only so much sulfur. CALLIOPE marks each row in which the melt holds more, and logs 1 warning.

```python
marked = both[both['melt_overfull'] == 1]
first, last = marked.iloc[0], marked.iloc[-1]
print(f"{len(marked)} of {len(both)} rows are marked, from {first['Phi_global']:.0%} melt on")
print(f"S of the melt {first['S_ppmw_melt']:.0f} ppmw, limit {first['S_ppmw_limit']:.0f} ppmw")
print(f"at the end {last['S_ppmw_melt']:.0f} ppmw, limit {last['S_ppmw_limit']:.0f} ppmw")
```

The run printed:

```text
12 of 76 rows are marked, from 12% melt on
S of the melt 8030 ppmw, limit 7334 ppmw
at the end 32295 ppmw, limit 4469 ppmw
```

A real melt would form a separate sulfide liquid from about 12 % melt on. In these rows the oxygen count stays right, but the split of the sulfur between gas and mantle is uncertain ([why](../Explanations/melt_oxygen.md#overfull)). Leave them out before you read much into the H$_2$S or the SO$_2$ of a planet at the end of its freezing.

## Step 7: plot both runs

```python
import matplotlib.pyplot as plt

fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6), layout='constrained')
for run, label in ((both, 'with it'), (none, 'without it')):
    left.plot(100 * run['Phi_global'], run['fO2_shift_IW_derived'], label=label)
left.set_ylabel('Oxygen fugacity [log$_{10}$ units from IW]')
budget = both['O_kg_total'] - both['O_kg_from_silicate']
right.plot(100 * both['Phi_global'], both['O_kg_total'] / 1e21, 'C2', label='O of the volatiles')
right.plot(100 * both['Phi_global'], both['O_kg_from_silicate'] / 1e21, 'C3', label='from the silicate')
right.plot(100 * both['Phi_global'], budget / 1e21, 'k--', label='budget')
right.set_ylabel('Mass [10$^{21}$ kg]')
for ax in (left, right):
    ax.set_xlabel('Melt fraction [%]')
    ax.invert_xaxis()
fig.legend(loc='outside upper center', ncols=5)
fig.savefig('output/tutorial_melt_oxygen/melt_oxygen.png', dpi=150)
```

Left: the 2 planets start together and part as the mantle freezes. Right: the oxygen of the volatiles and the oxygen from the silicate fall by the same mass, so the budget is a flat line.

## Step 8: try it yourself

Start each experiment from the original configuration and repeat Steps 2 to 7. A new run empties its output folder, so rename the 2 folders first if you want to keep them.

- **Only sulfur.** Set `melt_oxygen = "sulfide"`. The difference to `"sulfide_nitride"` is the part of the nitrogen.
- **An oxidised start.** Set `outgas.fO2_shift_IW = 2`. The melt still holds 97 % of the sulfur at the start, but the volatiles hold more oxygen of their own. The 2 runs end 1.5 log units apart in place of 2.5.
- **A wet planet.** Set `planet.elements.H_budget = 5000`. The volatiles then hold far more oxygen than the sulfur can set free, and the 2 runs end less than 0.1 log units apart.
- **Trapped melt.** Trapping needs the Aragog interior. [Run a planet with much sulfur or nitrogen](../How-to/usage_sulfur_nitrogen.md) gives the columns and the messages of such a run.

## How to add another dissolved ion

1. Add the ion to CALLIOPE: its oxygen per kg and the name of the setting in `MELT_OXYGEN` in `calliope/melt_oxygen.py`, and its solubility law in `calliope/solubility.py`. Test the oxygen per ion against the fO$_2$ dependence of measured solubilities.
2. Raise the lowest CALLIOPE version in `pyproject.toml` to the release with the ion.
3. Add the name to the choices of `melt_oxygen` in `src/proteus/config/_outgas.py`, and run `python tools/generate_config_reference.py`.
4. In `src/proteus/outgas/melt_oxygen.py`, `oxygen_per_kg` returns 1 number per ion. Add a 0 for the new ion to the values that it returns for `none`. Add the oxygen of the ion to the check of each row (`_silicate_oxygen_fault`, which a resume uses too) and to the lowest budget (`check_oxygen_reach`). Then change each other place that reads `oxygen_per_kg`: `grep -rn oxygen_per_kg src` lists them.
5. Add it to the oxygen of the trapped melt, `set_trapped_oxygen` in `src/proteus/outgas/trap_bookkeeping.py`, and to the oxygen that a desiccated planet keeps, `_keep_silicate_oxygen` in `src/proteus/outgas/wrapper.py`. If only a part of the element is the ion, as with nitride, give this part an output column in `src/proteus/utils/coupler.py` and run `python tools/generate_output_reference.py`. Then follow this part in the trapped melt, as `NITRIDE` does in `trap_bookkeeping.py`, `trapping.py`, `node_record.py` and `layer_trapping.py`.
6. Add the setting to the list in `check_resume_melt_oxygen` in `src/proteus/outgas/fo2_start.py`, and the oxygen that an impactor brings to `_impactor_silicate_oxygen` in `src/proteus/accretion/wrapper.py`.
7. Count the oxygen of the ion in `tests/outgas/_silicate_atoms.py`, which does not use the code of PROTEUS. The tests of [Validation: oxygen from sulfur and nitrogen in the melt](../Validation/outgas/melt_oxygen.md) then check the budget with it.
