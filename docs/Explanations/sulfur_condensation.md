# Where sulfur rains out

At which temperature does sulfur gas condense in a hot atmosphere, and why does the atmosphere solver need the answer up to 1313 K?

In [AGNI](model.md#atmosphere-climate-agni-janus), S$_2$ gas condenses in every layer that is colder than 1313 K and holds more S$_2$ than its saturation pressure allows. It becomes liquid sulfur, or solid sulfur below about 400 K. This limit is steep: 0.02 bar at 700 K, 1 bar at 882 K and 41 bar at 1200 K. A planet with a lot of sulfur therefore has its sulfur cloud in hot, deep layers.

## The saturation pressure

The *saturation pressure* is the pressure at which a gas is in equilibrium with its own liquid or solid. A layer with more S$_2$ than this limit loses the excess as rain. The rain falls into the hotter layers below, where it evaporates again as long as they are not saturated.

An example: with 20 bar of S$_2$ in the gas, a layer at 1200 K stays clear, because the limit is 41 bar. At 1000 K the limit is 5.4 bar. The layer keeps 5.4 bar, and the rest rains out.

Where does the curve come from? The gas data of AGNI end at 717 K, where they follow Zahnle et al. (2016)[^cite-zahnle2016]. Above 800 K, AGNI uses the reaction 2 S(liquid) = S$_2$(gas) with the energies of the JANAF tables[^cite-chase1998]. A smooth curve joins the 2 parts.

## Why the curve must reach the critical temperature

At its *critical temperature* a gas and its liquid become the same fluid, so nothing condenses above it. For sulfur this is 1313 K, from the measurements of Rau et al. (1973a)[^cite-rau1973a].

What happens if condensation stops at 717 K, where the data end? The limit there is only 0.033 bar. A layer with 0.054 bar of S$_2$ keeps all of it at 718 K and must lose 41 % of it at 716 K. This changes the mixture of gases in the layer at once, so the heat flux through the layer jumps as well. The 2 rules can then contradict each other while the layer passes 717 K. With condensation the layer settles a little above 717 K, where condensation must be off. Without it, the layer settles well below 717 K, where condensation must be on. The solver finds no solution, and the run repeats the step or stops.

With the curve up to 1313 K, this layer is saturated on both sides of 717 K, and its S$_2$ changes smoothly.

## The fade between 1263 and 1313 K

The same jump would now wait at 1313 K, for a layer with more S$_2$ than the 95 bar of the curve at this temperature. AGNI avoids it with a numerical rule. From 1263 K on, the limit rises above the saturation pressure, from 67 bar to 10000 bar at 1313 K. The layer then loses its S$_2$ gradually. This part changes only layers near 1300 K with more than 67 bar of S$_2$.

The second part is about the rain. Sulfur rain can evaporate only in layers colder than 1263 K. A hotter layer that does not condense S$_2$ itself removes the rain, however little S$_2$ the layer holds. For other gases this limit is their critical temperature.

These 2 rules are not measured properties of sulfur.

## Limits

- **Other sulfur gases.** Real sulfur vapour also holds S$_3$ to S$_8$. At 718 K, S$_2$ is only about 3 % of the saturated vapour, and at 1273 K about 60 % (Rau et al. 1973b)[^cite-rau1973b]. AGNI does not form these gases from S$_2$ when it calculates the rain. It therefore puts the base of a sulfur cloud at a temperature that is too high. From the JANAF tables we estimate 140 to 230 K, for layers with as many sulfur atoms as 1 to 50 bar of S$_2$.
- **Ideal gas.** The curve treats S$_2$ as an ideal gas. Published S$_2$ pressures differ from it by up to 30 % between 650 and 1220 K.
- **Heat of condensation.** The gas data hold no heat of condensation for S$_2$. Sulfur rain therefore releases no heat in AGNI, also with `atmos_clim.agni.latent_heat = true`.
- **Sulfur on the surface.** AGNI has no density for liquid sulfur, so its ocean depth and ocean area leave sulfur out. The output column `S2_ocean` gives the mass per area.
- **Rainout off.** With `atmos_clim.agni.rainout = false`, no gas condenses above the surface.

**Where this is checked.** [Condensation of sulfur in AGNI](../Validation/atmos_clim/sulfur_condensation.md) compares the curve with published pressures and solves columns that pass 717 K and 1313 K. The tutorial [Find the base of a sulfur cloud](../Tutorials/sulfur_clouds.md) shows how to calculate the limit yourself.

[^cite-zahnle2016]: K. Zahnle, M. S. Marley, C. V. Morley, J. I. Moses, *[Photolytic hazes in the atmosphere of 51 Eri b](https://doi.org/10.3847/0004-637X/824/2/137)*, The Astrophysical Journal, 824, 137, 2016. [SciX](https://scixplorer.org/abs/2016ApJ...824..137Z/abstract).
[^cite-chase1998]: M. W. Chase, *[NIST-JANAF Thermochemical Tables, 4th edition](https://doi.org/10.18434/T42S31)*, Journal of Physical and Chemical Reference Data, Monograph 9, 1998.
[^cite-rau1973a]: H. Rau, T. R. N. Kutty, J. R. F. Guedes de Carvalho, *[High temperature saturated vapour pressure of sulphur and the estimation of its critical quantities](https://doi.org/10.1016/S0021-9614(73)80089-8)*, The Journal of Chemical Thermodynamics, 5, 291-302, 1973. [SciX](https://scixplorer.org/abs/1973JChTh...5..291R/abstract).
[^cite-rau1973b]: H. Rau, T. R. N. Kutty, J. R. F. Guedes de Carvalho, *[Thermodynamics of sulphur vapour](https://doi.org/10.1016/S0021-9614(73)80045-X)*, The Journal of Chemical Thermodynamics, 5, 833-844, 1973. [SciX](https://scixplorer.org/abs/1973JChTh...5..833R/abstract).
