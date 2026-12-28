# Hydrogen dissolved in the melt

This page answers one question: **how much molecular hydrogen (H$_2$) does the magma ocean hold, and what does that change for the planet?**

By default it holds none: the outgassing module CALLIOPE keeps all H$_2$ in the atmosphere. The setting `outgas.calliope.solubility_H2` names a law that dissolves H$_2$ in the melt. On a hydrogen-rich planet with hot melt, this can lower the surface pressure by more than half and leave a more oxidised gas.

## The 3 settings

Contents are in ppmw, parts per million by weight.

| `solubility_H2` | H$_2$ in the melt | Rests on |
|---|---|---|
| `"none"` (default) | none | an assumption |
| `"basalt_chaudhari25"` | 0.0515 ppmw per bar of H$_2$, at every temperature | basalt melt at 1673 K and 0.5 to 2 GPa, measured by Chaudhari et al. (2025)[^cite-chaudhari2025]; the coefficient is their estimate for pure H$_2$ |
| `"basalt_gilmore26"` | depends on the temperature, the H$_2$ pressure and the total pressure; below about 1000 bar, melt at 4000 K holds about 40 times as much as basalt at 1673 K | basalt measurements, and simulations of H$_2$ in MgSiO$_3$ melt at 2 to 10 GPa by Gilmore & Stixrude (2026)[^cite-gilmore2026], whose mixing model CALLIOPE fits to the basalt data |

The CALLIOPE page [Hydrogen in the melt](https://proteus-framework.org/CALLIOPE/Explanations/h2_melt.html) derives the laws and gives their limits. A magma ocean is often outside the range of the data, and CALLIOPE logs 1 warning when it is.

A law needs CALLIOPE 26.12.23 or newer. An older version would ignore the setting, so the run stops with an error. With another outgassing module the law has no effect, and the config logs a warning.

## What happens to the pressure

Take the mantle of an Earth-mass planet at 4000 K, fully molten, with 5000 ppmw of H. Its oxygen budget is set 2 log units below the iron-wüstite buffer (IW$-$2) at 2173 K. The surface pressure is 4821 bar without H$_2$ in the melt and 1801 bar with `"basalt_gilmore26"`. The dissolved H$_2$ then holds 55 % of all H.

On a planet with 1 Earth ocean of H, carbon gases carry the pressure. There the law changes it by about 1 %.

## What happens to the oxygen

H$_2$ that dissolves takes H out of the gas but no O. With a fixed oxygen budget, the O that is left makes the gas more oxidised. For both planets above, the oxygen fugacity (fO$_2$) at 4000 K is 8 to 10 times higher with `"basalt_gilmore26"`.

PROTEUS makes the oxygen budget with the same law, in a [reference state](fo2_start.md): a fully molten mantle at 2173 K. Each law gives the same fO$_2$ there, IW$-$2 here, so each law has its own oxygen budget. Later in a run the melt holds less H$_2$ than in the reference state, because it is colder and less of it is left. The gas is then a little more reduced than without the law. The temperature at which the sign changes depends on the melt fraction and on the element budgets. In the [tutorial](../Tutorials/h2_melt.md) it is 2275 K, where 72 % of the mantle is molten.

## Where the dissolved hydrogen counts

The mass of the dissolved H$_2$ is in the output column `H2_kg_liquid`, and its H is part of `H_kg_liquid`.

- **Element budgets.** H, C, N, S and O close at each solve with the dissolved H$_2$ included.
- **Escape.** It depends on `escape.reservoir`. With `"outgas"` and `"pxuv"`, escape takes atmospheric H only, and dissolved H$_2$ is out of its reach until it returns to the gas. With `"bulk"`, the H that escape can take includes the dissolved H$_2$, until the frozen mantle stops exchanging gas with the atmosphere.
- **Structure.** By default (`interior_struct.zalmoxis.dry_mantle = true`) the structure solve leaves out all dissolved volatiles, H$_2$ included, so a change of the dissolved H$_2$ starts no new solve. With `dry_mantle = false` the dissolved H$_2$ is part of the interior mass, but at the density of the silicate. The planet is then too small, by about 1 % of the radius for 0.3 wt% of H$_2$ in the melt of an Earth-mass planet. The config logs a warning about this. With `dry_mantle = false`, `core_frac` at the start is a fraction of the interior with its dissolved volatiles, water and H$_2$ alike, so a law also makes the core heavier: by 0.5 % for an Earth-mass planet at 4000 K with 10 000 ppmw of H in the mantle and an oxygen budget of IW$-$2.
- **Melt mass.** The laws give the H$_2$ per mass of dry melt, and the chemistry multiplies by the mantle mass times the melt fraction. With `dry_mantle = false` that mass includes the dissolved volatiles, so the law gives too much H$_2$. Where volatiles are 1.5 wt% of the melt, as on the planet above with 5000 ppmw of H at 3000 K, the law gives 1.5 % too much at a fixed gas. A full solve of that planet with 1.5 % more melt mass and the same element budgets gives 0.5 % more dissolved H$_2$ (0.9 % with an oxygen budget of IW$-$4), because the gas then has less H$_2$ to give.
- **Trapping.** `outgas.D_const_H2` sets how much H$_2$ enters the crystals, 0 by default. The pore melt that freezes in keeps its H$_2$.
- **Lid seal.** A law with `outgas.lid_seal.enabled = true` is refused. The leak has no equilibrium for dissolved H$_2$ and would release all of it.

## When gas and melt are 1 fluid

At 2 GPa and more, H$_2$ and silicate melt mix in any proportion above a critical temperature. This temperature is 3487 K at 2 GPa and 2642 K at 10 GPa, and the model keeps the last value at higher pressure. There is then no surface between gas and melt, and the split of the H$_2$ between them is a convention and not a prediction.

With `"basalt_gilmore26"` the output column `H2_miscible` is 1 in such a row if the melt holds H$_2$. The column is 0 in a step without a chemistry solve, for example after the mantle is solid.

The run goes on, and the element budgets stay closed. PROTEUS logs 1 warning at the first row of the state, and 1 when you resume a run inside it. The warning gives the time, `T_magma` and `P_vol`, the gas pressure without rock vapour. CALLIOPE adds a shorter warning at the first such solve, which can be a solve for the oxygen budget and not a row of the run.

Where H$_2$ is a large part of the gas, the surface pressure, the radius and the gas loss of these rows rest on the convention, so they are uncertain. This line leaves the rows out of a figure, with the helpfile in the pandas table `run`:

```python
run = run[run['H2_miscible'] == 0]
```

The rule reads the pressure and temperature of the chemistry solve: the total pressure without rock vapour, and a temperature not below `outgas.T_floor`. So the column can also be 1 on a planet with a thick CO$_2$ atmosphere and a trace of H$_2$, where the convention hardly matters. Compare `H2_bar` with `P_surf` before you use such a row.

**Where this is checked.** [Validation: hydrogen dissolved in the melt](../Validation/outgas/h2_melt.md). The tutorial [Dissolve hydrogen in the magma ocean](../Tutorials/h2_melt.md) runs 1 planet with and without the law.

[^cite-chaudhari2025]: A. Chaudhari, M. Masotta, S. Shcheka, H. Keppler, *[The solubility of molecular hydrogen in silicate melts and the origin of hydrogen in the interiors of terrestrial planets](https://doi.org/10.1007/s00410-025-02272-y)*, Contributions to Mineralogy and Petrology, 180, 84, 2025.
[^cite-gilmore2026]: T. Gilmore, L. Stixrude, *[Core-envelope miscibility in sub-Neptunes and super-Earths](https://doi.org/10.1038/s41586-025-09970-4)*, Nature, 650, 60-64, 2026.
