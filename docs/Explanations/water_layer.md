# Ocean and high-pressure ice in condensed water

**Question.** When the water of an atmosphere condenses, how much of it is a liquid ocean, and when does the base of that ocean freeze?

The short answer: a deep ocean freezes from below. An Earth-mass planet at 300 K with 100 bar of gas needs about 87 Earth oceans of water before the first ice forms, 190 km down. With `outgas.water_layer = "report"`, the default, PROTEUS splits the condensed water into ocean and ice after each atmosphere step and writes both to the helpfile. It warns once when ice would form.

**Why it matters.** The interior, the outgassing and the heat flow of PROTEUS see one layer of condensed water and no ice. In a real planet, ice between the ocean and the rock changes the exchange of volatiles and the loss of heat. The warning says that a run has reached this state.

## Terms

- **Condensed water**: the water that AGNI moves from the atmosphere to the surface, `H2O_ocean` \[kg m$^{-2}$\].
- **Sea surface**: the top of the condensed water, at the pressure $P_\mathrm{gas}$ and the temperature $T_\mathrm{surf}$.
- **$P_\mathrm{gas}$**: the weight per area of the gas above the condensed layers, `P_gas`. `P_surf` also holds the weight of the condensed layers.
- **High-pressure ice**: the ices V, VI and VII, which form above about 0.35 GPa. They are denser than liquid water and lie below it.
- **Melting line**: the pressure at which liquid water turns to ice at a given temperature.
- **Isentrope**: the path of constant entropy that well-mixed water follows with depth.
- **Earth ocean**: $1.39 \times 10^{21}$ kg of water, the unit of `planet.elements.H_mode = "oceans"`.
- **EOS**: equation of state, here a table of density, entropy and phase against pressure and temperature.

## Why a deep ocean freezes from below

Water in an ocean warms with depth, because the weight above compresses it. The melting temperature of the high-pressure ices also rises with depth, and it rises faster. The 2 curves meet at one pressure, the top of the ice. Water below this level is solid.

The table gives this pressure for an ocean below 100 bar of gas on an Earth-mass planet with a gravity of 9.82 m s$^{-2}$:

| Sea surface \[K\] | Top of the ice \[GPa\] | Temperature there \[K\] | Water for the first ice \[Earth oceans\] | Depth \[km\] |
|---|---|---|---|---|
| 275 | 0.99 | 300 | 37 | 88 |
| 300 | 2.27 | 363 | 87 | 189 |
| 325 | 2.65 | 407 | 102 | 220 |
| 350 | 3.92 | 473 | 153 | 316 |
| 400 | 13.6 | 706 | 578 | 931 |

A planet with less water has an ocean that is liquid down to the rock. An ocean of constant temperature would freeze with much less water, so the warming with depth cannot be left out.

## How PROTEUS splits the water

After each atmosphere step `proteus.outgas.water_layer` does 4 steps:

1. It takes the condensed water, `H2O_ocean` times the area of the rock surface. This mass is at most `H2O_kg_atm`, the water outside the interior. AGNI can report more of a condensate than the row holds; the excess then counts neither in the split nor in the weight of the condensed layers.
2. It follows the isentrope from the sea surface down to the melting line.
3. It lays the water on the rock as a spherical shell. The pressure rises by $\mathrm{d}P = \rho\, g\, \mathrm{d}z$, with the density $\rho$ of the liquid above the top of the ice and of the ice below it. At each pressure the ice has the density of its warmest node in the table that holds no liquid. The gravity $g$ is the surface gravity of the row.
4. It finds the pressure at the rock at which the shell holds the condensed water, $M = \int 4 \pi r^2 \rho\, \mathrm{d}z$, and adds up the mass above and below the top of the ice.

If the water at the sea surface is ice itself, the whole layer counts as ice directly under the gas.

The sea surface must be liquid or ice. Water boils when its vapour pressure is higher than the pressure of the gas, and above 647.1 K it is a supercritical fluid. The code takes the vapour pressure from Wagner & Pruß (2002)[^cite-wagner2002], Eq. 2.5, the law that AGNI uses too. It allows 1 % in pressure, 0.7 K at 100 bar. The pressure of the gas is the larger of `P_gas` and `P_surf_clim`, because the vapour above an ocean has exactly its vapour pressure, and rain can take `P_gas` below it.

**Example.** An Earth-mass planet holds 120 Earth oceans below 100 bar of gas at 300 K. The ocean is 189 km deep and holds 88 of them. The other 32 are a layer of ice VII, 55 km thick, that starts at 2.27 GPa and 363 K.

## The melting line

Density and entropy come from the PALEOS water table by Attia et al. (2026)[^cite-attia2026], which Zalmoxis uses for the water in a planet. This table is a finer grid of the AQUA equation of state by Haldemann et al. (2020)[^cite-haldemann2020].

The melting line of the ices V, VI and VII comes from the same table. For each temperature the code finds the 2 neighbouring pressures where the phase changes from liquid to solid, and it puts the line between them. For ice VII this is Eq. 23 of Haldemann et al. (2020), to 2.5 % in pressure at any temperature.

This part of the line starts at 257 K and 0.355 GPa, where the liquid meets ice V. Colder liquid exists at lower pressure, between ice Ih and ice III. The table has 1 temperature, 253 K, for the whole edge of ice III, but the measured melting temperature rises from 251.2 K at 0.209 GPa to 256.2 K at 0.350 GPa. For ice III the code therefore uses the melting pressure of the international standard IAPWS R14-08[^cite-iapws2011], Eq. 2. An ocean below 0.2 GPa of gas at 253.3 K ends at ice III, at 0.30 GPa and 255 K. The isentrope and the line of ice III cross at a small angle, so this pressure has an uncertainty of a few percent.

Ice Ih lies at lower pressure than these ices. There the code puts the limit between the warmest ice node and the next node of the table, at the geometric mean of the 2 temperatures. The nodes are 1.5 % apart, so this limit is good to about 2 K. Under less than 611 Pa of gas the ice of the table borders the vapour and not the liquid. There the code keeps the edge of the lowest pressure at which the table has both ice and liquid. This edge is 273.3 K, 0.2 K above the triple point of water.

The line of the table differs from the international standard:

- from 257 to 350 K by at most 1.9 %;
- from 360 to 600 K the standard is 0 to 11 % higher;
- at 650 K it is 30 % higher and at 700 K 47 % higher.

Two laboratory fits of ice VII, by Frank et al. (2004)[^cite-frank2004] and Lin et al. (2004)[^cite-lin2004], lie about 20 % above and 20 % below the line of the table at 700 K. The standard lies above both. These fits do not show in which direction a correction of the table would go, so the model uses the line of the table without one.

This table gives the water for the first ice, in Earth oceans, for the planet of the table above when each of these laws replaces the line of the table for ice VII. The law of Dunaeva et al. (2010)[^cite-dunaeva2010], which other models of ocean planets use, replaces it for ice VI too:

| Sea surface \[K\] | PALEOS table | Lin et al. | Dunaeva et al. | Frank et al. | IAPWS |
|---|---|---|---|---|---|
| 300 | 87 | 85 | 88 | 86 | 89 |
| 325 | 102 | 104 | 111 | 110 | 118 |
| 350 | 153 | 134 | 144 | 164 | 164 |
| 380 | 335 | 202 | 200 | 459 | no ice |
| 400 | 578 | 288 | 251 | no ice | no ice |

"No ice" means that the ocean stays liquid to 715 K, where the standard ends, or to 38 GPa. Up to 350 K the laws agree to 16 % with the table. For a warmer sea surface the isentrope and the melting line cross at a small angle, and a small change of the line moves the crossing far. At 380 and 400 K the laws that give ice differ by a factor of 2.3, and others give no ice at all.

## Limits

- **Report only.** No other module reads the columns. The option changes no other result of a run. The time that it takes, about 5 s for the first row with condensed water, is part of the wall-clock time in `runtime`, which `params.stop.clock` limits.
- **AGNI only.** JANUS and the dummy atmosphere return no condensed water. The columns stay 0, and `water_state` is 0.
- **Rejected atmosphere solve.** On a row with `atm_converged` = -1 the split uses the condensed water and the sea-surface temperature of that row, as the rest of the run does. The warnings of ice and of water outside the table wait for a row with a converged solve.
- **Contact with the rock.** The report gives the thickness and the state of the ice. It does not say if the ice separates the ocean from the rock. Heat from the rock can melt the base of the ice, and this melt is not in the model.
- **Well-mixed ocean.** The whole ocean has the entropy of the mean sea surface. On a planet with cold poles the deep water can be colder, and then ice starts with less water.
- **Warm sea surface.** Above 350 K the pressure and the mass at which the ice starts depend strongly on the melting line of ice VII, which laboratory data do not fix. See [the melting line](#the-melting-line).
- **Cold sea surface.** Below about 273 K the sea surface is ice, or below 251 to 273 K under 10 MPa to 0.35 GPa of gas, and all condensed water counts as ice. This is an upper limit, because an ocean can lie under a lid of ice Ih. The heat flow that sets the thickness of this lid is not in the model.
- **Dissolved gas and salt** do not change the density or the melting line. Other condensates, such as a CO$_2$ ocean, count in the weight on the gas side only.
- **Pressure of the gas.** `P_gas` is the weight of the gas that stays above the ocean. `P_surf_clim`, the surface pressure of the AGNI column, can be lower or higher: when water condenses, AGNI keeps the partial pressure of the other gases and not their mass.
- **Constant gravity** over the layer. The real gravity falls with height above the rock. The first ice then needs 1 to 3 % more water for a sea surface of 275 to 350 K and 8 % more at 400 K, and the ice layer of the example above has 29 Earth oceans and not 32.
- **Deep or hot water.** The melting line of the table ends at 38 GPa and 1096 K. For water that goes deeper the columns are 0, and the run warns once. The same holds for a sea surface that boils, that is hotter than the critical temperature, or that is colder than 100 K, where the table starts. Colder than 240 K the ice keeps the density that it has near its melting temperature, 2 % too low for ice Ih at 100 K.
- **Failed split.** The code checks that the ocean and the ice hold the condensed water to 1 part in $10^9$. If this check or another step of the split fails, the columns are 0, the run warns once with the reason, and it goes on.
- **Ice of zero thickness.** Water that ends within the rounding error of the top of the ice counts as an ocean. State 3 always has ice with a mass and a thickness.
- **Trace of water.** Less than 1 kg on the planet counts as no water.

## Settings and output

`outgas.water_layer` is `"report"` or `"off"`. With `"report"` a run reads the PALEOS water table when water first condenses, once and in about 5 s. The table has 240 MB; a run with a network connection fetches it at this point. An offline run without the table, or with a file that is not the release that PROTEUS needs, goes on, warns once and names the command that gets it:

```console
fwl-io fetch --key interior.eos.paleos_h2o
```

The 9 columns are `P_gas`, `H_kg_ocean`, `O_kg_ocean`, `H_kg_ice`, `O_kg_ice`, `P_ice_top`, `T_ice_top`, `D_ice_layer` and `water_state`; the [output reference](../Reference/output.md) gives their units. `water_state` is

- 0: not evaluated;
- 1: no condensed water;
- 2: an ocean down to the rock;
- 3: ice below an ocean;
- 4: ice directly under the gas.

The masses in these columns are part of `H_kg_atm` and `O_kg_atm`, so they must not be added to the element totals.

[Ice below a deep ocean](../Tutorials/ocean_ice.md) shows a run that reaches states 2 and 3.

**Where this is checked.** [Ocean and high-pressure ice](../Validation/outgas/water_layer.md).

[^cite-attia2026]: M. Attia, T. Lichtenberg, E. Jungová, M. Sastre, *[PALEOS: Multiphase equations of state and mass-radius relations for exoplanet interiors](https://doi.org/10.1051/0004-6361/202660790)*, Astronomy & Astrophysics, 713, A225, 2026. [SciX](https://scixplorer.org/abs/2026A%26A...713A.225A/abstract).
[^cite-haldemann2020]: J. Haldemann, Y. Alibert, C. Mordasini, W. Benz, *[AQUA: a collection of H$_2$O equations of state for planetary models](https://doi.org/10.1051/0004-6361/202038367)*, Astronomy & Astrophysics, 643, A105, 2020. [SciX](https://scixplorer.org/abs/2020A%26A...643A.105H/abstract).
[^cite-iapws2011]: International Association for the Properties of Water and Steam, *[Revised Release on the Pressure along the Melting and Sublimation Curves of Ordinary Water Substance](https://iapws.org/documents/release/MeltSub)*, IAPWS R14-08(2011), 2011.
[^cite-wagner2002]: W. Wagner, A. Pruß, *[The IAPWS Formulation 1995 for the Thermodynamic Properties of Ordinary Water Substance for General and Scientific Use](https://doi.org/10.1063/1.1461829)*, Journal of Physical and Chemical Reference Data, 31, 387-535, 2002. [SciX](https://scixplorer.org/abs/2002JPCRD..31..387W/abstract).
[^cite-frank2004]: M. R. Frank, Y. Fei, J. Hu, *[Constraining the equation of state of fluid H$_2$O to 80 GPa using the melting curve, bulk modulus, and thermal expansivity of Ice VII](https://doi.org/10.1016/j.gca.2003.12.007)*, Geochimica et Cosmochimica Acta, 68, 2781-2790, 2004. [SciX](https://scixplorer.org/abs/2004GeCoA..68.2781F/abstract).
[^cite-dunaeva2010]: A. N. Dunaeva, D. V. Antsyshkin, O. L. Kuskov, *[Phase diagram of H$_2$O: Thermodynamic functions of the phase transitions of high-pressure ices](https://doi.org/10.1134/S0038094610030044)*, Solar System Research, 44, 202-222, 2010. [SciX](https://scixplorer.org/abs/2010SoSyR..44..202D/abstract).
[^cite-lin2004]: J.-F. Lin, B. Militzer, V. V. Struzhkin, E. Gregoryanz, R. J. Hemley, H.-K. Mao, *[High pressure-temperature Raman measurements of H$_2$O melting to 22 GPa and 900 K](https://doi.org/10.1063/1.1784438)*, The Journal of Chemical Physics, 121, 8423-8427, 2004. [SciX](https://scixplorer.org/abs/2004JChPh.121.8423L/abstract).
