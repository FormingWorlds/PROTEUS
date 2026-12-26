# Which sulfur network the chemistry uses

Which reactions decide the sulfur gases of the atmosphere, and does the choice change the result? VULCAN has two networks for H, C, N, O and S. PROTEUS uses the one of 2025 by default (`network = "SNCHO"`) and keeps the one of 2024 as `"SNCHO_2024"`. The main gases hardly depend on the choice: they change by less than 1 % in the reduced atmospheres below. Carbon disulfide (CS$_2$) and hydrocarbon radicals such as CH$_2$ do depend on it.

- **What is new.** The 2025 network adds 26 reactions, among them the chemistry of thioformaldehyde (H$_2$CS), and it splits C$_3$H$_4$ into its two isomers.
- **Why CS$_2$ changes.** Where the gas cools below about 1300 K, CO turns into methane (CH$_4$) too slowly to keep up with the mixing, and CH$_4$ falls below its equilibrium with CO. The reactions of H$_2$CS keep CS$_2$ close to equilibrium with this CH$_4$ and H$_2$S, so CS$_2$ falls too, until it freezes in near 1100 K. In the 2024 network CS$_2$ stays in equilibrium with CO until it freezes in. High in the tutorial atmosphere, the H$_2$CS reactions and S + HCS → CS$_2$ + H make new CS$_2$.
- **Why CH$_2$ changes.** The 2024 network removes CH$_2$ with NH$_2$ + CH$_2$ → NH$_3$ + CH. In cold gas its computed rate is far above what collisions allow, about a million times at 225 K. The 2025 network leaves this reaction out.
- **How we know.** Runs with single reactions switched off show both causes. Without the reactions of H$_2$CS, the 2025 network gives the CS$_2$ of the 2024 network at 1 bar, to 3 % in both atmospheres of the table below. Without NH$_3$ + CH and its reverse, the 2024 network gives the CH$_2$ and C$_2$H$_4$ of the 2025 network at 1 microbar in the tutorial atmosphere, to 0.4 %.

The 2025 network also makes the loss CS$_2$ + H → SH + CS 40 times faster at 1000 K. In the 2 atmospheres below this changes CS$_2$ by about 5 % or less.

## How large is the effect?

In reduced gas, the 2025 network gives 4 to 6 times less CS$_2$ at 1 bar. The change depends on the altitude: high in the tutorial atmosphere CS$_2$ is 4 times higher. Reduced means little oxygen: IW$-$4 is an oxygen fugacity 4 log10 units below that of the iron-wüstite buffer (IW). The table gives mixing ratios in two such atmospheres, with the 2024 → 2025 network:

| Atmosphere | Pressure | CS$_2$ | CH$_2$ | C$_2$H$_4$ |
|---|---|---|---|---|
| Hot: surface at 1424 K and 281 bar, IW$-$5 | 1 bar | 4.3 × 10$^{-6}$ → 9.9 × 10$^{-7}$ | below 10$^{-20}$ | 4.3 × 10$^{-8}$ in both |
| | 1 microbar | 4.4 × 10$^{-6}$ → 1.2 × 10$^{-6}$ | 5.9 × 10$^{-13}$ → 4.1 × 10$^{-13}$ | 1.2 × 10$^{-7}$ → 7.6 × 10$^{-8}$ |
| Tutorial: surface at 1987 K and 105 bar, IW$-$4 | 1 bar | 2.2 × 10$^{-11}$ → 3.8 × 10$^{-12}$ | below 10$^{-20}$ | 2.1 × 10$^{-10}$ in both |
| | 1 microbar | 2.1 × 10$^{-11}$ → 8.3 × 10$^{-11}$ | 2.5 × 10$^{-15}$ → 1.0 × 10$^{-9}$ | 6.3 × 10$^{-9}$ → 5.0 × 10$^{-9}$ |

Both have about 1 carbon atom for each oxygen atom. The tutorial [Compare two chemical networks](../Tutorials/chemical_networks.md) makes the second one.

In oxidised gas the choice hardly matters for the stable gases. The test case is IW+1.9, with a surface at 1835 K and 92 bar and 0.58 carbon atoms for each oxygen atom:

- With the default star, the main gases differ by at most 0.01 %, CS$_2$ by 0.1 % and C$_2$H$_4$ by 0.6 %. Its PHOENIX spectrum starts at 300 nm, so only 12 of about 60 photolysis reactions act. [Switch the stellar spectrum](../How-to/switch_spectrum.md) shows how to choose one with ultraviolet light.
- With the solar spectrum of the tutorial, all of them act. Up to 1 microbar, the main gases differ by at most 0.02 %, CS$_2$ by 0.2 % and C$_2$H$_4$ by 3 %. The radicals CH$_2$ and CH$_3$ differ more: at 0.1 mbar, CH$_3$ falls 500 times, from a mixing ratio of 10$^{-15}$.

This comparison uses the default step tolerance, `atmos_chem.vulcan.rtol = 0.1`. The tolerance hardly matters here: with 0.9 no gas with a mixing ratio above 10$^{-15}$ changes by more than 0.5 %. The numerical error of the steps changes the atoms of this column by less than 10$^{-10}$.

## What happens to water in a cold layer?

Water condenses in 2 models, one after the other. AGNI rains out the water above saturation when it solves the climate of the snapshot (`atmos_clim.agni.rainout`). VULCAN starts from the gas that is left, and its vertical mixing carries water from below into the cold layer again. With `use_condense = true` and the 2025 network, VULCAN can condense this water, but only from a model time of 10$^{10}$ s on.

One column shows the size of the effect. It has 10 % water at the surface (895 K, 2.2 bar) and 202 K at 1 mbar.

| State | Water at 1 mbar |
|---|---|
| Start, after the rain of AGNI | 0.2 %, at saturation |
| VULCAN without condensation (2024 network), 10$^8$ s | 8.8 %, 39 times saturation |
| VULCAN with `use_condense = true` (2025 network), 2 × 10$^8$ s | 8.8 % |

Both runs stopped at the limit of 30,000 steps, before the condensation starts. So VULCAN undoes the rain of AGNI in this column.

When the condensation does start, VULCAN does not conserve a main gas that condenses. It holds the gas density of each layer fixed. Where water condenses, the other gases of that layer fill the gap. Where the ice is mixed into warmer layers and evaporates, the excess gas is removed. In a test of the same column with condensation from the start, 23 % of the water was gone after 8 × 10$^5$ s, and only 2 kg m$^{-2}$ of it was ice.

## Why is the default step tolerance 0.1?

How large can the error of one step be? `atmos_chem.vulcan.rtol` sets this limit, relative to the density of each gas. Very rare gases (below `atol` or `mtol`) do not count. A larger value allows longer steps, so a run should need fewer of them. But in the cold column of the section above, a run with 0.9 can get stuck.

The table compares 2 versions of the 2025 network. They differ in 1 reaction between nitrogen and sulfur gases:

- **S + CN → N + CS.** PROTEUS uses this version. VULCAN computes the opposite direction from it, and in cold gas this is far too fast.
- **N + CS → S + CN.** This is the opposite direction, with its own rate from the UMIST database.

The sulfur gases of this column rise and fall again and again, so a run never settles. The test runs therefore stop at 10$^8$ s.

| Reaction in the network | `rtol` | Runs that reach 10$^8$ s | Steps to 10$^8$ s | Water at 1 mbar |
|---|---|---|---|---|
| S + CN → N + CS | 0.1 | 1 of 1 | 4314 | 8.7 % |
| | 0.9 | 0 of 1 | - | - |
| N + CS → S + CN | 0.1 | 5 of 5 | 2894 to 2928 | 8.7 % |
| | 0.9 | 3 of 5 | 1062 to 1686 | 8.7 % |

- **With the first reaction, 0.9 gets stuck.** The steps shrink to about 0.01 s and stay there. The run stops at the limit of 30,000 steps, after 773 s of chemistry.
- **With the second reaction, 0.9 needs fewer steps, but it can fail.** The 5 runs of a row differ only by a noise of 10$^{-12}$ in the start gas. In 1 run with 0.9, VULCAN took a slow phase for a steady state and stopped at 5 × 10$^7$ s. In another one the steps stayed at about 300 s from 1.7 × 10$^7$ s on.

PROTEUS keeps the tolerance fixed during a run. It switches off a rule of VULCAN (`use_adapt_rtol`) that raises the tolerance by 25 % each 1000 steps while the atoms are conserved. With this rule, 0.1 becomes 0.3 after 5000 steps.

## Sources and checks

[The two sulfur networks of PROTEUS](https://proteus-framework.org/VULCAN/Explanations/chemical_networks.html#the-two-sulfur-networks-of-proteus) in the VULCAN documentation lists the reactions, their sources and the known limits.

**Known limit.** Both networks hold S + CN → N + CS, whose reverse is far too fast in cold gas. In the hot atmosphere of the table, a run of the 2025 network with this reaction turned around gave 7 % more CS$_2$ and 50 times less CN at 1 microbar.
