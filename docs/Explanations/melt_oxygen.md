# Oxygen from sulfur and nitrogen in the melt

The gases S$_2$, H$_2$S, N$_2$ and NH$_3$ hold no oxygen. Why do sulfur and nitrogen still decide how oxidised a planet becomes?

Because of the magma ocean. A reduced silicate melt dissolves sulfur and part of the nitrogen as negative ions. They take the place of oxygen ions of the silicate, and that oxygen joins the volatiles. When the mantle freezes, sulfur and nitrogen go back to the gas, and the silicate takes its oxygen back.

PROTEUS follows this oxygen through a run: from the start, through the freezing and the trapping of melt, to the loss of gas to space. A run that leaves it out usually ends too oxidised. In the example [below](#worked-example) the difference is 2.5 log units in oxygen fugacity.

The oxygen fugacity (fO$_2$) on this page is given relative to the iron-wüstite (IW) buffer, in log$_{10}$ units. IW$-$3 is an fO$_2$ 1000 times lower than that of the buffer.

## The 2 reactions { #reactions }

A silicate melt has O$^{2-}$ ions in its network. In a reduced melt, sulfur takes their place as **sulfide**, S$^{2-}$, and nitrogen as **nitride**, N$^{3-}$:

$$
\tfrac{1}{2}\,\mathrm{S_2} + \mathrm{O^{2-}} = \mathrm{S^{2-}} + \tfrac{1}{2}\,\mathrm{O_2},
\qquad
\tfrac{1}{2}\,\mathrm{N_2} + \tfrac{3}{2}\,\mathrm{O^{2-}} = \mathrm{N^{3-}} + \tfrac{3}{4}\,\mathrm{O_2}.
$$

The first is Eq. 1 of O'Neill & Mavrogenes (2002)[^cite-oneillmavrogenes2002]. The second is Eq. 7 of Libourel et al. (2003)[^cite-libourel2003].

The melt stays neutral, so the charge gives the numbers: **1 O per S and 1.5 O per N**. By mass, 1 kg of dissolved sulfur sets 0.499 kg of oxygen free, and 1 kg of nitride nitrogen sets 1.713 kg free.

How closely do laboratory measurements agree with these counts? For sulfur, the glasses of O'Neill & Mavrogenes (2002) give 0.96 $\pm$ 0.03 O per S. Libourel et al. (2003) and Boulliung et al. (2020)[^cite-boulliung2020] measured nitrogen solubility in 5 melts. The silica-rich melt KH/C4 gives the lowest estimate of the number of O atoms per nitride N. [CALLIOPE compares both counts with the measurements](https://proteus-framework.org/CALLIOPE/Validation/melt_oxygen.html).

Nitrogen also dissolves as whole N$_2$ molecules, which set no oxygen free. The solubility law of Dasgupta et al. (2022)[^cite-dasgupta2022] in CALLIOPE has 1 term for each form, and only the nitride term counts here.

## What a closed planet conserves { #budget }

What stays constant while a planet cools, if nothing escapes? It is the oxygen of the volatiles less the part that the silicate gave them:

$$
B = M_\mathrm{O} - M_\mathrm{O}^\mathrm{sil}.
$$

Here $M_\mathrm{O}$ \[kg\] is the oxygen in all volatiles, and $M_\mathrm{O}^\mathrm{sil}$ \[kg\] is the oxygen that the present sulfide and nitride have set free. $B$ is the **oxygen budget** \[kg\], and the solver finds the fO$_2$ that holds it.

The output file has the 2 masses and their parts:

| Column | Oxygen or nitrogen it counts \[kg\] |
|---|---|
| `O_kg_total` | $M_\mathrm{O}$: H$_2$O, CO$_2$, CO, SO$_2$ and O$_2$ in the gas, the melt and the solid |
| `O_kg_from_silicate` | $M_\mathrm{O}^\mathrm{sil}$, for the melt and the trapped melt together |
| `O_kg_from_silicate_trapped` | the part of it that belongs to [trapped melt](#trapped-melt) |
| `N_kg_nitride`, `N_kg_nitride_trapped` | the nitrogen that is nitride, in the melt and in trapped melt |

**The budget can be below 0.** This is no error. A planet with much sulfur and little hydrogen and carbon has little oxygen in its volatiles, and all of it can come from the silicate.

**The mass of the planet counts this oxygen once.** The rock mass of the interior solvers still holds it, because they do not follow the exchange of S$^{2-}$ and O$^{2-}$. So every sum of rock and volatiles takes $M_\mathrm{O}^\mathrm{sil}$ off the volatiles. With a wet mantle (`interior_struct.zalmoxis.dry_mantle = false`) the structure solve takes the planet less its atmosphere, so there the interior is lighter by the oxygen that went to the gas.

## What changes the budget { #changes }

- **The start** sets it. A chemistry solve of the molten mantle at the start offset gives $M_\mathrm{O}$ (`O_kg_seed`) and $M_\mathrm{O}^\mathrm{sil}$ (`O_kg_seed_from_silicate`). Their difference is the budget of the run ([Start at a buffer offset](fo2_start.md)).
- **Escape** takes oxygen out of the gas and lowers $B$ by the same mass. The silicate then gives up more or less oxygen, because the next solve moves sulfur and nitrogen between gas and melt.
- **A giant impact** strips oxygen with the gas and delivers oxygen. An impactor with the composition of the planet (`accretion.impactor_volatiles = "match_planet"`) adds its own budget: its oxygen less the part that came from its own silicate. Where that budget is below 0, the impact must leave melt that takes up the sulfur and the nitrogen. A mantle that stays solid cannot, so the run stops.
- **Cooling, freezing and melting** change $M_\mathrm{O}$ and $M_\mathrm{O}^\mathrm{sil}$ by the same mass, so $B$ stays.

You can also give the budget yourself with `planet.elements.O_mode`. It is then $B$, and not the oxygen of the volatiles.

PROTEUS checks the account on every output row. $M_\mathrm{O}^\mathrm{sil}$ must be 1 O per S and 1.5 O per nitride N of the melt and the trapped melt, to 1 part in $10^9$. If a step moves sulfur or nitrogen without its oxygen, the run stops.

## A planet that freezes { #worked-example }

Take a planet of 1 Earth mass with 100 ppmw (parts per million of the mantle mass) of H and of C, 300 ppmw of N and 1000 ppmw of S. It starts molten at IW$-$3 and freezes under a grey atmosphere.

At the start all sulfur and 8 % of the nitrogen are ions in the melt. They have set 2.08 $\times 10^{21}$ kg of oxygen free. This is 63 % of the 3.30 $\times 10^{21}$ kg in the volatiles.

![Oxygen fugacity and gas pressures of a planet that freezes from molten to 1 percent melt](../assets/validation/outgas_melt_oxygen_run.svg#only-light){ width="100%" }
![Oxygen fugacity and gas pressures of a planet that freezes from molten to 1 percent melt](../assets/validation/outgas_melt_oxygen_run_dark.svg#only-dark){ width="100%" }

**How to read the plot.** Time runs from left to right, as the mantle freezes. Left: the fO$_2$ of 3 runs, 1 for each setting of `outgas.calliope.melt_oxygen`. Right: 3 gases without the oxygen from the silicate (dashed) and with it (solid).

When 0.8 % melt is left, the runs differ in more than fO$_2$:

| | `"none"` | `"sulfide"` | `"sulfide_nitride"` |
|---|---|---|---|
| fO$_2$ | IW+2.93 | IW+0.69 | IW+0.40 |
| H$_2$ \[bar\] | 24 | 148 | 181 |
| H$_2$O \[bar\] | 639 | 302 | 266 |
| SO$_2$ \[bar\] | 66 | 0.07 | 0.03 |
| surface pressure \[bar\] | 1680 | 1295 | 1255 |

Without the terms, the run keeps oxygen that belongs to the silicate. This oxygen turns H$_2$ into H$_2$O, and H$_2$S into SO$_2$.

The [tutorial](../Tutorials/melt_oxygen.md) makes these runs, in less than 1 minute each.

**Where this is checked.** [A coupled run keeps the oxygen of its silicate](../Validation/outgas/melt_oxygen.md#a-coupled-run-keeps-the-oxygen-of-its-silicate).

## Which planets change most { #size-of-the-effect }

The effect is large where the oxygen from the silicate is a large share of the oxygen of the volatiles. A planet with much sulfur or nitrogen, little hydrogen and carbon and a start far below the buffer has a large share.

![Shift in oxygen fugacity of 40 planets at 50, 10, 5 and 1 percent melt against the share of the oxygen from the silicate](../assets/validation/outgas_melt_oxygen_map.avif#only-light){ width="100%" }
![Shift in oxygen fugacity of 40 planets at 50, 10, 5 and 1 percent melt against the share of the oxygen from the silicate](../assets/validation/outgas_melt_oxygen_map_dark.avif#only-dark){ width="100%" }

**How to read the plot.** Each point is 1 of 40 planets of 0.7 to 10 Earth masses, with 10 to 10 000 ppmw of S and of N, at 4 melt fractions. The planets are a random draw that fills these ranges evenly in the logarithm, so the counts below describe the draw and not the planets in nature. The horizontal axis is $M_\mathrm{O}^\mathrm{sil}/M_\mathrm{O}$ at the start. The vertical axis is how much more reduced the planet is with both terms than without. A hollow point has an [overfull melt](#overfull).

| Melt fraction | Planets that change by more than 0.1 | by more than 1 | by more than 3 | Median change |
|---|---|---|---|---|
| 50 % | 8 of 40 | 2 | 0 | $-$0.01 |
| 10 % | 14 | 6 | 3 | $-$0.04 |
| 5 % | 17 | 8 | 4 | $-$0.06 |
| 1 % | 20 | 10 | 7 | $-$0.08 |

**No planet of the draw ends more oxidised.** At 80 % melt 8 of the 40 are more oxidised with the terms, by 0.01 at most. Their melt is hotter than at the start and holds more sulfide. From 50 % melt on all 40 are more reduced.

**Where this is checked.** [40 planets against a separate search](../Validation/outgas/melt_oxygen.md#40-planets-against-a-separate-search).

## Trapped melt { #trapped-melt }

What happens to this oxygen when melt freezes in, as with [volatile trapping](outgas.md)? The trapped melt keeps its sulfur and its nitride, so the silicate around it does not get its oxygen back.

PROTEUS follows the trapped sulfur, the trapped N$_2$ and the share of that nitrogen that is nitride. This share is the one of the melt at the moment of trapping. The later chemistry solves see only the melt that is still in contact with the gas. When the mantle melts again, the trapped sulfide and nitride return to the melt with their oxygen.

![Oxygen of a planet that freezes with trapped melt, loses gas and melts again](../assets/validation/outgas_melt_oxygen_path.svg#only-light){ width="100%" }
![Oxygen of a planet that freezes with trapped melt, loses gas and melts again](../assets/validation/outgas_melt_oxygen_path_dark.svg#only-dark){ width="100%" }

**How to read the plot.** Each step is 1 melt fraction: the planet freezes to 1 % melt and then melts again. Above 0 is the oxygen of the volatiles, by place. Below 0 is the oxygen from the silicate, for the melt and for the trapped melt. The black line is the sum of all parts. It is flat, so no step loses oxygen. The lower panel is the largest error of that sum.

At 1 % melt, 66 % of the oxygen from the silicate of this planet belongs to trapped melt.

**Where this is checked.** [The oxygen of a run with trapped melt and escape](../Validation/outgas/melt_oxygen.md#the-oxygen-of-a-run-with-trapped-melt-and-escape).

## A melt with too much sulfur or nitrogen { #overfull }

A melt cannot hold any amount of sulfur or nitrogen. Above a limit, a separate sulfide liquid or a nitride forms. CALLIOPE has no such phase. It compares the melt with 2 published limits, and PROTEUS writes the result to the output file:

- `S_ppmw_melt` and `S_ppmw_limit` \[ppmw\]: the sulfur of the melt and its limit. The limit is the larger of saturation in liquid FeS, Eqs. 15 and 29 of Thomas & Wood (2026)[^cite-thomaswood2026], and Eq. 10 of Namur et al. (2016)[^cite-namur2016] for melts with little iron.
- `N_ppmw_melt` and `N_ppmw_limit` \[ppmw\]: the same for nitrogen. The limit is 9.5 wt%, the highest content that Dasgupta et al. (2022) measured next to a solid nitride.
- `melt_overfull` \[1\]: 1 if one of the 2 contents is above its limit, else 0.

The run goes on, and logs 1 warning per element. The number of oxygen atoms stays right, because solid or liquid sulfide and nitride also set 1 O per S and 1.5 O per N free. The split of the sulfur between gas and mantle is uncertain in such a row. Of the 40 planets, 15 have an overfull melt at 1 % melt, 10 at 5 %, 6 at 10 % and none at 50 %.

## When the last melt is gone { #last-melt }

A solid mantle holds no sulfide or nitride in CALLIOPE, so without trapping all of this oxygen goes back to the silicate. Some planets do not have enough of it: their budget $B$ is below 0, and a gas without melt cannot have less than no oxygen.

With `outgas.trap_mode = "layers"`, the last melt can sit in the pores of the mush. The gas then has no ocean to exchange with, even while the mantle still contains melt. The budget of the gas excludes the oxygen in trapped material. If it is negative, no gas can hold it. A positive budget can also be out of reach at the oxygen fugacities that CALLIOPE tests.

In either case PROTEUS keeps the gas and dissolved inventories separate. The column `gas_melt_exchange_ended` is 1 until new ocean melt restores exchange.

Escape precedes the chemistry calculation. On the first step without a solution, PROTEUS restores the inventories and repeats escape on the atmosphere alone. The dissolved hydrogen, carbon, nitrogen and sulfur stay in the mantle. A wind that removes hydrogen faster than carbon can leave carbon in the form of graphite. Further passes to match the gas mass to the column use the same loss. On later steps the mark tells escape to take gas from the atmosphere alone.

**How much stays behind depends on the mesh and the step.** It is the part of the last ocean that the step does not bury in the mush. In 4 test planets with 40 mantle nodes this was at most 1.1 % of any of the 4 elements. With 20 nodes and a step that froze an ocean of 2.8 % of the mantle at once, it was up to 7 % of the nitrogen and sulfur.

A failed numerical solve does not establish that the budget is impossible. It still [stops the run](../How-to/usage_sulfur_nitrogen.md#stops).

## Limits { #limits }

- **Iron is not counted.** The silicate itself can take or give oxygen: FeO can become Fe$_2$O$_3$ or iron metal. PROTEUS does not follow this exchange here, and it can damp the change of fO$_2$. A melt redox model is a separate setting, `planet.fO2_source = "from_mantle_redox"` ([Mantle redox evolution](redox.md)).
- **Pressure.** The sulfur law rests on runs at 1 bar, and the nitrogen law on data up to 82 000 bar. Heavier atmospheres use an extrapolation.
- **Sulfate.** In an oxidised melt sulfur dissolves as sulfate, SO$_4^{2-}$, which takes 3 O per S out of the gas (Boulliung & Wood (2023)[^cite-boulliungwood2023], Eq. 3). CALLIOPE has no sulfate, so its count has the wrong sign there. With their Eqs. 7 and 9, a melt of the composition of Earth's mantle holds as much sulfate as sulfide at IW+3.7 (1773 K) to IW+4.5 (1473 K). So do not trust the fO$_2$ of a sulfur-rich planet that starts at IW+4 or higher. An estimate for the volatiles of the [example](#worked-example) gives an end that is too reduced by 0.05 log units for a start at IW+3, 0.3 at IW+4 and 2 at IW+5.
- **Crystals.** Sulfides and nitrides that crystallise are not followed. Only trapped melt keeps sulfur and nitrogen in the solid.
- **atmodeller and the dummy outgassing** do not have these terms. Their runs have `O_kg_from_silicate` = 0.
- **The lid seal** moves sulfur and nitrogen out of the melt without their oxygen, so it needs `melt_oxygen = "none"`. The configuration check stops any other choice.
- **A fixed fO$_2$** (`planet.fO2_source = "user_constant"`) is not changed by these terms. The gas and the melt are the same with each setting, and only the oxygen columns differ.

The CALLIOPE page gives the [limits of the laws](https://proteus-framework.org/CALLIOPE/Explanations/melt_oxygen.html#limits) in detail.

**Where this is checked.** [Validation: oxygen from sulfur and nitrogen in the melt](../Validation/outgas/melt_oxygen.md). The code is in [`proteus.outgas.melt_oxygen`](../Reference/api/outgas_melt_oxygen.md).

[^cite-boulliung2020]: J. Boulliung, E. Füri, C. Dalou, L. Tissandier, L. Zimmermann, Y. Marrocchi, *[Oxygen fugacity and melt composition controls on nitrogen solubility in silicate melts](https://doi.org/10.1016/j.gca.2020.06.020)*, Geochimica et Cosmochimica Acta, 284, 120-133, 2020. [SciX](https://scixplorer.org/abs/2020GeCoA.284..120B/abstract).
[^cite-boulliungwood2023]: J. Boulliung, B. J. Wood, *[Sulfur oxidation state and solubility in silicate melts](https://doi.org/10.1007/s00410-023-02033-9)*, Contributions to Mineralogy and Petrology, 178, 56, 2023. [SciX](https://scixplorer.org/abs/2023CoMP..178...56B/abstract).
[^cite-dasgupta2022]: R. Dasgupta, E. Falksen, A. Pal, C. Sun, *[The fate of nitrogen during parent body partial melting and accretion of the inner Solar System bodies at reducing conditions](https://doi.org/10.1016/j.gca.2022.09.012)*, Geochimica et Cosmochimica Acta, 336, 291-307, 2022. [SciX](https://scixplorer.org/abs/2022GeCoA.336..291D/abstract).
[^cite-libourel2003]: G. Libourel, B. Marty, F. Humbert, *[Nitrogen solubility in basaltic melt. Part I. Effect of oxygen fugacity](https://doi.org/10.1016/S0016-7037(03)00259-X)*, Geochimica et Cosmochimica Acta, 67, 4123-4135, 2003. [SciX](https://scixplorer.org/abs/2003GeCoA..67.4123L/abstract).
[^cite-namur2016]: O. Namur, B. Charlier, F. Holtz, C. Cartier, C. McCammon, *[Sulfur solubility in reduced mafic silicate melts: Implications for the speciation and distribution of sulfur on Mercury](https://doi.org/10.1016/j.epsl.2016.05.024)*, Earth and Planetary Science Letters, 448, 102-114, 2016. [SciX](https://scixplorer.org/abs/2016E%26PSL.448..102N/abstract).
[^cite-oneillmavrogenes2002]: H. St. C. O'Neill, J. A. Mavrogenes, *[The sulfide capacity and the sulfur content at sulfide saturation of silicate melts at 1400 °C and 1 bar](https://doi.org/10.1093/petrology/43.6.1049)*, Journal of Petrology, 43, 1049-1087, 2002. [SciX](https://scixplorer.org/abs/2002JPet...43.1049O/abstract).
[^cite-thomaswood2026]: R. W. Thomas, B. J. Wood, *[Sulfur speciation in silicate melts at high pressure](https://doi.org/10.1016/j.gca.2026.02.003)*, Geochimica et Cosmochimica Acta, 417, 37-51, 2026.
