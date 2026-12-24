# Which sulfur network the chemistry uses

Which reactions decide the sulfur gases of the atmosphere, and does the choice change the result? VULCAN has two networks for H, C, N, O and S. PROTEUS uses the one of 2025 by default (`network = "SNCHO"`) and keeps the one of 2024 as `"SNCHO_2024"`. The main gases do not depend on the choice. Carbon disulfide (CS$_2$) and hydrocarbon radicals such as CH$_2$ do.

- **What is new.** The 2025 network adds 26 reactions, among them the chemistry of thioformaldehyde (H$_2$CS), and it splits C$_3$H$_4$ into its two isomers.
- **Why CS$_2$ changes.** Hydrogen atoms destroy CS$_2$ through CS$_2$ + H → SH + CS. The 2025 network makes this 40 times faster at 1000 K, close to the rate that shock tubes measure, and the 2024 network makes it too slow. High up, the 2025 network also forms CS$_2$ from S + HCS.
- **Why CH$_2$ changes.** The 2024 network removes CH$_2$ with NH$_2$ + CH$_2$ → NH$_3$ + CH. In cold gas its computed rate is about a million times what collisions allow. The 2025 network leaves this reaction out.

## How large is the effect?

Mixing ratios in two reduced atmospheres, with the 2024 → 2025 network:

| Atmosphere | Pressure | CS$_2$ | CH$_2$ | C$_2$H$_4$ |
|---|---|---|---|---|
| Hot: surface at 1424 K and 281 bar, IW$-$5 | 1 bar | 4.3 × 10$^{-6}$ → 1.0 × 10$^{-6}$ | below 10$^{-20}$ | 4.3 × 10$^{-8}$, unchanged |
| | 1 microbar | 4.4 × 10$^{-6}$ → 1.3 × 10$^{-6}$ | 5.9 × 10$^{-13}$ → 4.0 × 10$^{-13}$ | 1.2 × 10$^{-7}$ → 7.6 × 10$^{-8}$ |
| Tutorial: surface at 1987 K and 105 bar, IW$-$4 | 1 bar | 2.1 × 10$^{-11}$ → 3.8 × 10$^{-12}$ | below 10$^{-20}$ | 2.1 × 10$^{-10}$, unchanged |
| | 1 microbar | 2.1 × 10$^{-11}$ → 8.3 × 10$^{-11}$ | 2.5 × 10$^{-15}$ → 1.0 × 10$^{-9}$ | 6.3 × 10$^{-9}$ → 5.0 × 10$^{-9}$ |

Here IW$-$4 means an oxygen fugacity 4 log10 units below the iron-wüstite buffer. Both have about 1 carbon atom for each oxygen atom. The tutorial [Compare two chemical networks](../Tutorials/chemical_networks.md) makes the second one.

In oxidised gas the choice hardly matters. At IW+1.9, with a surface at 1835 K and 92 bar and 0.58 carbon atoms for each oxygen atom, the main gases, CS$_2$ and C$_2$H$_4$ agree within 2 %. This comparison needs `atmos_chem.vulcan.rtol = 0.1`: with the default of 0.9, VULCAN lets the element ratios of this column drift by about 5 %, more than the effect of the network.

## Sources and checks

[The two sulfur networks of PROTEUS](https://proteus-framework.org/VULCAN/Explanations/chemical_networks.html#the-two-sulfur-networks-of-proteus) in the VULCAN documentation lists the reactions, their sources and the known limits.

**Where this is checked.** VULCAN tests the loss of CS$_2$ against the shock tube rate in [CS2 is lost to hydrogen at the measured rate](https://proteus-framework.org/VULCAN/Validation/chemical_rates.html#cs2-is-lost-to-hydrogen-at-the-measured-rate).
