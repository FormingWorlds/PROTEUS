# Sulfur vapour S2 to S8

This page answers one question: **which molecules does the sulfur gas of an atmosphere hold, and what does this change in a run?**

The short answer: hot, thin sulfur vapour is S$_2$. In dense or cool gas, S$_2$ joins into larger molecules with 3 to 8 atoms. With `outgas.sulfur_vapour = true`, PROTEUS computes this balance at the surface and in every layer of the atmosphere. The gas then holds fewer and heavier molecules, less S$_2$ is left to react with the other gases, and rising gas cools more slowly. With the default, `false`, all of this sulfur stays S$_2$.

**Why it matters.** The setting matters for a planet whose gas holds much sulfur and little oxygen. The rising gas then stays warmer, so the light to space leaves from warmer gas and the planet cools faster. An atmosphere with only traces of sulfur vapour does not change.

## Terms used on this page

- **S$_2$ to S$_8$**: molecules of 2 to 8 sulfur atoms. S$_k$ is the molecule with $k$ atoms.
- **Larger molecules**: S$_3$ to S$_8$ together.
- **Other sulfur gases**: SO$_2$ and H$_2$S. They are not part of the sulfur vapour, and CALLIOPE solves them with or without the setting.
- **CALLIOPE** and **AGNI**: the modules for the outgassing chemistry and for the atmosphere. **atmodeller** is a second outgassing module.
- **ZEPHYRUS** and **BOREAS**: modules for the escape of gas to space.
- **petitRADTRANS**: the code for transit and eclipse spectra.
- **VULCAN**: a module for atmospheric chemistry with reaction rates.
- **FastChem**: a code for chemical equilibrium. **JANAF**: a set of thermochemical tables[^cite-chase1998].
- **Model gas**: the gas in which all atoms of S$_2$ to S$_8$ count as S$_2$. Two molecules of S$_6$ count as 6 molecules of S$_2$.
- **True gas**: the gas with the molecules that are really there.

## How the sulfur splits

The molecules react with each other until they are in equilibrium:

$$
\tfrac{k}{2}\,\mathrm{S_2} \rightleftharpoons \mathrm{S}_k, \qquad \frac{p_k}{p^\circ} = K_k(T) \left(\frac{p_2}{p^\circ}\right)^{k/2}, \qquad k = 3 \ldots 8.
$$

Here $p_k$ is the pressure of S$_k$ and $p^\circ = 1$ atm the standard pressure. The equilibrium constant $K_k$ has no unit and depends on the temperature $T$ alone. The constants come from the vapour densities, heat capacities and enthalpies of Rau et al. (1973)[^cite-rau1973]. The power $k/2$ favours the larger molecules at high pressure. Their formation releases heat, so cooling favours them too.

This table gives the share of the vapour atoms that is in the larger molecules, for a gas with 58 % S$_2$ in the model gas. The pressure at the head of each column is the total pressure:

| Temperature | 0.01 bar | 1 bar | 100 bar | 1000 bar |
|---|---|---|---|---|
| 900 K | 3 % | 55 % | 98 % | 99.7 % |
| 1300 K | 0.3 % | 3 % | 39 % | 83 % |
| 1700 K | 0.1 % | 1 % | 11 % | 34 % |

The table is for gas without condensation. At 900 K and 100 or 1000 bar, this gas holds more sulfur vapour than can stand over liquid sulfur. In a run, a part of the sulfur then rains out and the rest has smaller shares of S$_3$ to S$_8$.

## How CALLIOPE and AGNI share the work

**CALLIOPE** solves the pressure of S$_2$ at the surface with the other gases. It adds S$_3$ to S$_8$ from the equation above. The other sulfur gases and the sulfur in the melt follow the pressure of S$_2$, which falls when larger molecules form. The [CALLIOPE documentation](https://proteus-framework.org/CALLIOPE/) explains this solve.

**AGNI** gets the model gas and splits its sulfur again in each layer, at the pressure and temperature of that layer. The model gas is the right input because its mixing ratios do not change with height while the molecules react. AGNI needs 1 number to go back to the true gas:

$$
n = \frac{\text{molecules of the true gas}}{\text{molecules of the model gas}} \le 1.
$$

## Where PROTEUS uses the true gas

PROTEUS writes both descriptions to the output. Every part that counts molecules gets the true gas:

- **Escape with ZEPHYRUS** gets S$_2$ to S$_8$ as 7 gases, split at the pressure and temperature of each level. The mean mass of a molecule then sets the height of the gas. The atoms per element stay those of the model gas. Without a solved column, ZEPHYRUS takes an isothermal column that holds the gas of the surface at all levels.
- **Escape with BOREAS** takes mass fractions. They are the same in the model gas and in the true gas. PROTEUS gives BOREAS all sulfur vapour as S$_2$, so the gas in BOREAS has too many molecules where S$_3$ to S$_8$ form.
- **Transit and eclipse spectra** get the same 7 gases, or the molecules that VULCAN names in its result. In petitRADTRANS these 7 gases have no absorption lines. They only count in the mean molar mass.
- **The dummy chemistry** (`atmos_chem.module = "dummy"`) compares the true pressure of water in each layer with its saturation pressure. It takes $n$ of the gas before water rains out.
- **A frozen mantle** has no CALLIOPE solve, but escape still thins the gas, and thinner gas turns S$_8$ back into S$_2$. PROTEUS therefore calculates the new pressures from the composition of the gas that is left.
    - The temperature is that of the magma, and at least `outgas.T_floor` (700 K by default), as in the CALLIOPE solve.
    - If the magma is colder, the surface pressures of S$_2$ and of the larger molecules are those at `T_floor`. AGNI uses the real temperature in each layer.

## What changes in the atmosphere

- **Rising gas cools more slowly.** When gas rises and cools, S$_2$ joins into larger molecules and releases heat. For 58 % S$_2$ in N$_2$ at 900 K and 2 bar, the temperature falls with $T \propto P^{0.07}$. With S$_2$ alone it falls with $T \propto P^{0.24}$.
- **Convection carries heat more easily.** Take a parcel of gas that is hotter than its surroundings. Its larger molecules break up, so the same mass makes more molecules. The parcel is then lighter still and rises faster. In the state above, the density changes 3.2 times as fast with temperature as in a gas without reactions. This factor alone makes the speed $\sqrt{3.2} = 1.8$ times higher, for the same excess of temperature and the same mixing length.
- **The gas is denser.** The same mass makes fewer, heavier molecules. In each layer, the height over which the pressure falls by a given factor is $n$ times that of the model gas. The value of $n$ changes from layer to layer, so the atmosphere as a whole shrinks by an average of it. The mixing length in AGNI follows this height.
- **The surface pressure follows the mass.** The pressure at the ground is the weight of the gas per area. The setting changes it only when the mass of the gas changes, and this can go both ways. The gas gains the sulfur that the melt no longer holds, and the oxygen of the H$_2$O that forms from H$_2$S. It loses the oxygen of the SO$_2$ that no longer forms.

## Where sulfur condenses

Sulfur condenses where the pressure of the whole vapour, S$_2$ to S$_8$ together, reaches a limit. The limit is the measured vapour pressure of the liquid, Eq. 11 of Peng & Zhao (2001)[^cite-peng2001], times a correction. The correction is needed because the gas in the model is ideal and real sulfur vapour is not. It lowers the limit from 8.6 to 8.1 bar at 900 K, and from 105 to 78 bar at 1220 K. Below 389.5 K the limit is that of solid sulfur.

## How to read the output columns

| Column | What it counts |
|---|---|
| `S2_bar` | true pressure of the molecule S$_2$ \[bar\] |
| `S3_S8_bar` | true pressure of S$_3$ to S$_8$ together \[bar\] |
| `P_surf` | true total pressure \[bar\], the sum of all gas pressures and `S3_S8_bar` |
| `S2_vmr` | share of S$_2$ in the model gas \[1\]; the `_vmr` columns add up to 1 |
| `S2_mol_atm`, `S2_kg_atm` | all atoms of S$_2$ to S$_8$, counted as S$_2$ \[mol\], \[kg\] |
| `atm_kg_per_mol` | mean molar mass of the true gas \[kg/mol\] |

So with the setting on, `S2_vmr` is not `S2_bar / P_surf`, and `H2O_vmr` is $n$ times `H2O_bar / P_surf`. The pressures are those at the temperature of the outgassing.

PROTEUS checks each row. The pressures must add up to `P_surf`, the mixing ratios to 1, and the split of `S2_vmr` must give back `S2_bar`, each to 1 part in a million. CALLIOPE and AGNI must also give the same $n$ at the surface. The run stops if a check fails.

## Sulfur molecules in other codes

| Code | Molecules | Difference from this setting |
|---|---|---|
| CALLIOPE, AGNI | S$_2$ to S$_8$, constants of Rau et al. (1973) | none: 1 test compares the constants of the 2 codes number by number |
| FastChem in AGNI (`chemistry = "eq"`) | S$_2$ to S$_8$, JANAF tables | 5 % in $n$ and 0.10 in the share of S$_2$ at 900 K and 2 bar |
| atmodeller | S$_2$ only | no larger molecules |
| VULCAN | S$_2$, S$_3$, S$_4$ and S$_8$ with their reaction rates | the sulfur of a layer need not be in equilibrium |

PROTEUS uses the constants of Rau et al. (1973) because the measured vapour densities favour them. They miss the 103 densities of Braune et al. (1951)[^cite-braune1951] by 1.7 % (root mean square). The JANAF constants miss the same densities by 7.3 %.

## Limits

### Light that S$_3$ to S$_8$ would absorb

S$_3$ to S$_8$ absorb no light in the model, because no infrared line list exists for them. Assumed absorptions in atmospheres of 880 to 2600 bar show how much this can matter. The heat loss was lower in each of these cases:

- Absorption in the known bands of S$_8$ lowers the heat loss by up to 10 %.
- A strong absorption over the whole infrared lowers it by 42 to 72 %. The lowest of these values is an estimate at a fixed temperature profile.

### Heat of condensation

The heat of the reactions between the gas molecules is counted. The heat that is released when sulfur or water condenses is not, because PROTEUS refuses `agni.latent_heat = true` together with this setting.

### Where the chemistry is less accurate

- **The constants are measured up to 1273 K.** Hotter gas uses an extrapolation. For the gas of the table at 1500 K, the larger molecules hold 6 % of the atoms at 10 bar and 18 % at 100 bar. Layers below 200 K have the balance of 200 K, which is almost all S$_8$.
- **The gas is ideal.** The measured density of pure sulfur vapour is up to 15 % higher below 30 atm, and up to 66 % higher at 144 atm.
- **Above 1263 K the condensation of sulfur fades out** by a numerical rule up to 1313 K, the critical temperature of sulfur.
- **ZEPHYRUS has no measured collision data for S$_3$ to S$_8$.** It gives each of them the size of 1 sulfur atom, as it does for S$_2$. The masses of the molecules are exact.
- **Single sulfur atoms are left out.** With the JANAF constants at 2500 K, they hold 0.2 % of the atoms of pure sulfur vapour at 100 bar, but 57 % at 0.001 bar.
- **Rain that evaporates uses the number of molecules before it evaporates.** Water that fills a layer in this way ends a few percent below its saturation pressure.
- **A melt with too much sulfur stays 1 liquid.** Above its sulfide limit, a real melt would form a separate liquid of iron sulfide. CALLIOPE leaves this liquid out and writes a warning to the log. The gas can then hold more sulfur than that of a real planet. The CALLIOPE documentation gives [the limit and its source](https://proteus-framework.org/CALLIOPE/Explanations/melt_oxygen.html#overfull).

### Settings that PROTEUS refuses

`sulfur_vapour = true` needs `outgas.module = "calliope"` and `atmos_clim.module = "agni"`. PROTEUS also refuses the options that count the reaction twice or change S$_2$ without the larger molecules. The run stops when the configuration loads, and the message names the option. The [configuration reference](../Reference/config/escape_outgas.md#constraints) lists them.

**Where this is checked.** [Sulfur vapour in the atmosphere column](../Validation/atmos_clim/sulfur_vapour.md). The [tutorial](../Tutorials/sulfur_vapour.md) runs a planet with and without the setting.

[^cite-braune1951]: H. Braune, S. Peter, V. Neveling, *[Die Dissoziation des Schwefeldampfes](https://doi.org/10.1515/zna-1951-0105)*, Zeitschrift für Naturforschung A, 6, 32-37, 1951.
[^cite-chase1998]: M. W. Chase, *[NIST-JANAF Thermochemical Tables, 4th edition](https://janaf.nist.gov/)*, Journal of Physical and Chemical Reference Data Monograph 9, 1998.
[^cite-peng2001]: D.-Y. Peng, J. Zhao, *[Representation of the vapour pressures of sulfur](https://doi.org/10.1006/jcht.2001.0835)*, The Journal of Chemical Thermodynamics, 33, 1121-1131, 2001.
[^cite-rau1973]: H. Rau, T. R. N. Kutty, J. R. F. Guedes de Carvalho, *[Thermodynamics of sulphur vapour](https://doi.org/10.1016/S0021-9614(73)80045-X)*, The Journal of Chemical Thermodynamics, 5, 833-844, 1973.
