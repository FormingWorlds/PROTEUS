# Start at the temperature after accretion

This page answers one question: how does PROTEUS find the start temperature of a planet from the heat of its growth?

With `planet.temperature_mode = "accretion"`, a run does not take the start temperature from the configuration. It computes the temperature from 3 sources: the light of the star, the heat of the falling material, and the heat of the iron that sinks to form the core. The method follows White & Li (2025)[^cite-white2025], and the Zalmoxis function `zalmoxis.energetics.initial_thermal_state` computes it.

## The 3 parts of the start temperature

$$T_\mathrm{surf} = T_\mathrm{eqm} + \frac{f_a\, U_u + f_d\, (U_d - U_u)}{M\, C}$$

1. **Star light.** $T_\mathrm{eqm}$ is the temperature that star light alone gives the planet \[K\].
2. **Accretion.** $U_u$ is the binding energy \[J\] of a planet whose iron and silicate are still mixed: the energy that the material releases as it falls together. The planet keeps the share $f_a$ (`planet.f_accretion`, default 0.04).
3. **Core formation.** $U_d$ is the binding energy \[J\] of the same planet with the iron in a core. The planet keeps the share $f_d$ (`planet.f_differentiation`, default 0.5) of the difference.

$M$ is the mass of the rock and the iron \[kg\]. $C$ is the heat capacity of the planet \[J kg$^{-1}$ K$^{-1}$\], the mean of iron and silicate weighted by mass, at the final temperature. Both energies are those of a planet that is not compressed.

From $T_\mathrm{surf}$ an adiabat, the temperature profile at constant entropy, leads down through the mantle.

## The temperature from star light

PROTEUS computes $T_\mathrm{eqm}$ from the balance of absorbed and emitted light at the start of the run:

$$T_\mathrm{eqm} = \left(\frac{f_0\, (1 - A)\, F_\mathrm{ins}}{\sigma}\right)^{1/4}$$

with the light of the star at the planet $F_\mathrm{ins}$ \[W m$^{-2}$\], averaged over the orbit, the redistribution factor $f_0$ (`orbit.s0_factor`), the albedo $A$ (`atmos_clim.albedo_pl`) and the Stefan-Boltzmann constant $\sigma$. The star and the start orbit are therefore set up before the first solve of the interior structure, in every temperature mode. Only the accretion mode uses $T_\mathrm{eqm}$ in that solve.

## The mantle needs one table for solid and melt

The heat capacity and the slope of the adiabat come from the tables of the materials. The code reads those of the mantle from one table that covers solid and melt. The default mantle, `PALEOS-2phase:MgSiO3`, has 2 tables, one for the solid and one for the melt. A run with this mantle stops at the start with an error message. Set the mantle with one table:

```toml
[planet]
    temperature_mode  = "accretion"
    f_accretion       = 0.04
    f_differentiation = 0.5

[interior_struct]
    module = "zalmoxis"
    [interior_struct.zalmoxis]
        mantle_eos = "PALEOS:MgSiO3"
```

## Limits

- **Only with Zalmoxis.** The mode needs `interior_struct.module = "zalmoxis"`; the run stops with an error message for another structure module.
- **The heat capacity at high temperature.** Outside the tables, the code uses a constant heat capacity: 450 J kg$^{-1}$ K$^{-1}$ for iron and 1250 J kg$^{-1}$ K$^{-1}$ for silicate.
- **A partly molten mantle.** The start does not count the heat of melting. The energetics module starts from the entropy at the surface temperature. For a planet of about 1 Earth mass, where melting is partial, its deep mantle is then more than 1000 K hotter than the profile of the start.
- **Not included.** The energy of compression, radioactive heat during growth, and heat lost between impacts. $f_a$ and $f_d$ stand for these losses.
- **Published core temperatures.** The energies equal those of White & Li (2025), Fig. 1. The temperatures of their Fig. 2 are not reproduced. Compare planets of the same mass: at the same radius a hot planet has another mass than a cold one.

**Where this is checked.** [The start temperature from star light](../Validation/interior_struct/accretion_start.md). The Zalmoxis documentation holds the cases for the 2 energies and for the growth of the start temperature with the planet mass.


[^cite-white2025]: N. I. White, J. Li, *[Initial thermal states of super-Earth exoplanets and implications for early dynamos](https://doi.org/10.1029/2024JE008550)*, Journal of Geophysical Research: Planets, 130, e2024JE008550, 2025. [SciX](https://scixplorer.org/abs/2025JGRE..13008550W/abstract).
