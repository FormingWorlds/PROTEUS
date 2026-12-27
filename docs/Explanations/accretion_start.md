# Start at the temperature after accretion

How hot is a planet at the end of its growth, and how does PROTEUS start a run from that temperature?

With `planet.temperature_mode = "accretion"`, a run computes its start temperature instead of reading it from the configuration. It adds the heat of the falling material, and the heat of the iron that sinks to form the core, to the temperature that star light gives. The heat sources follow White & Li (2025)[^cite-white2025]. A start with too much heat keeps the magma ocean alive for too long, and a start with too little heat for too short.

This start temperature is separate from the [accretion module](model.md#accretion-morrigan), which adds giant impacts during a run.

A planet of 1 Earth mass that star light keeps at 278 K starts at 1897 K at the surface and at 4835 K at the core-mantle boundary (CMB), with 19 % of its mantle molten.

## The start in 3 steps

1. **The heat that the planet keeps.** The planet keeps a share of the energy that its growth and its core formation release.
2. **The surface temperature.** This heat first warms the rock and the iron from the temperature of star light, and then melts them. The surface temperature is the one at which the heat is used up.
3. **The temperature at depth.** The mantle lies on the isentrope, the temperature profile at constant entropy, through the surface temperature. The core starts at the temperature of the mantle at the CMB.

The structure solve, the core and the interior module take the same isentrope. So the first time step evolves the planet that the structure solve describes.

### Step 1: the heat that the planet keeps

The planet keeps the heat $q$ \[J per kg of rock and iron\]. It is a share of the energy of accretion plus a share of the energy of core formation:

$$q = \frac{f_a\, U_u + f_d\, (U_d - U_u)}{M}$$

- $U_u$ is the binding energy \[J\] of a planet whose iron and silicate are still mixed: the energy that the material releases as it falls together. The planet keeps the share $f_a$ (`planet.f_accretion`, default 0.04).
- $U_d$ is the binding energy \[J\] of the same planet with the iron in a core. The planet keeps the share $f_d$ (`planet.f_differentiation`, default 0.5) of the difference.
- $M$ is the mass of the rock and the iron \[kg\].

Both energies are those of a planet that is not compressed. For 1 Earth mass with 32 % of the mass in the core, $q$ is 2.47 MJ/kg: 1.44 MJ/kg of accretion and 1.03 MJ/kg of core formation.

### Step 2: the surface temperature

The surface temperature $T_\mathrm{surf}$ is the one at which rock and iron have taken up the heat $q$. They start at $T_\mathrm{eqm}$, the temperature that star light alone gives the planet \[K\]:

$$(1 - x)\, \big(h_\mathrm{rock}(T_\mathrm{surf}) - h_\mathrm{rock}(T_\mathrm{eqm})\big) + x\, \big(h_\mathrm{Fe}(T_\mathrm{surf}) - h_\mathrm{Fe}(T_\mathrm{eqm})\big) = q$$

Here $x$ is the core mass fraction and $h$ the enthalpy of each material at 1 bar \[J/kg\], the heat content at constant pressure. The enthalpies come from the PALEOS equation-of-state tables of Attia et al. (2026)[^cite-attia2026]. The rock starts to melt at the solidus and is fully molten at the liquidus. Both temperatures are those of the run. The heat of melting is part of $h_\mathrm{rock}$. The Zalmoxis documentation explains [how the 2 enthalpies come from the tables](https://proteus-framework.org/Zalmoxis/Explanations/accretion_start.html).

PROTEUS computes $T_\mathrm{eqm}$ from the balance of absorbed and emitted light at the start of the run:

$$T_\mathrm{eqm} = \left(\frac{f_0\,\cos\theta\, (1 - A)\, F_\mathrm{ins}}{\sigma}\right)^{1/4}$$

with the light of the star at the planet $F_\mathrm{ins}$ \[W m$^{-2}$\], averaged over the orbit, the redistribution factor $f_0$ (`orbit.s0_factor`), the zenith angle $\theta$ (`orbit.zenith_angle` in degrees), the albedo $A$ (`atmos_clim.albedo_pl`) and the Stefan-Boltzmann constant $\sigma$.

### Step 3: the temperature at depth

The isentrope comes from the pressure-entropy tables of the 2 interior solvers, Aragog and SPIDER. The temperature on the isentrope sets the density of the mantle, the density sets the pressure, and the pressure sets the temperature along the isentrope. PROTEUS therefore repeats the structure solve until all nodes of the mantle and the start of the core lie on the isentrope within 1 K. A planet of 1 Earth mass needs 4 solves.

Each accepted start keeps 3 limits, and the run stops with an error message when one is broken:

- the heat of the start equals the heat that the planet keeps, within $10^{-4}$ of it;
- the structure has its target mass, within $10^{-6}$ of it (these solves take this limit as their tolerance, not `interior_struct.zalmoxis.newton_tol`);
- the isentrope stays inside the tables, from the surface to the CMB.

## The heat of melting is counted

White & Li (2025) use constant heat capacities, and their main text does not name the heat of melting. PROTEUS counts it, because a start without it holds more heat than the growth gave. The heat of melting of the rock is 0.77 MJ/kg at the liquidus, about as much as the heat that warms it by 600 K. With constant heat capacities of 450 and 1250 J kg$^{-1}$ K$^{-1}$ for iron and silicate and no melting, a planet of 1 Earth mass would start at 2762 K at the surface instead of 1897 K.

## How this compares with White & Li (2025)

| Planet mass \[Earth masses\] | $T_\mathrm{surf}$ \[K\] | $T_\mathrm{CMB}$ \[K\] | $T_\mathrm{CMB}$ of White & Li (2025), Fig. 2 \[K\] | Difference |
|---|---|---|---|---|
| 1.04 | 1930 | 4910 | 5090 | -4 % |
| 2.23 | 2824 | 6812 | 8150 | -16 % |
| 4.30 | 4123 | 10575 | 12700 | -17 % |

The planets of both columns have the same mass, the same core mass fraction (0.32) and the same shares of the heat (4 % and 50 %). The heat of melting makes the start of PROTEUS colder. It does not explain the whole difference: the main text of the paper does not give all numbers behind its adiabat of the mantle.

## How to use it

```toml
[planet]
    temperature_mode  = "accretion"
    f_accretion       = 0.04
    f_differentiation = 0.5

[interior_struct]
    module = "zalmoxis"
```

The heat balance knows iron and MgSiO$_3$ from the PALEOS tables only. A run stops at its start, with an error message that names the setting, unless it has:

- `interior_struct.module = "zalmoxis"`;
- in `[interior_struct.zalmoxis]`, `outer_solver = "newton"` (the default);
- in the same table, a `core_eos` of iron, such as `"PALEOS:iron"` (the default);
- in the same table, `mantle_eos = "PALEOS:MgSiO3"` (the default) or `"PALEOS-2phase:MgSiO3"`, and no `ice_layer_eos`;
- in the same table, `mushy_zone_factor`, the solidus as a share of the liquidus, of at most 0.95 (default 0.8);
- `interior_energetics.const_properties = false` (the default), because constant material properties come without the pressure-entropy tables.

The [tutorial](../Tutorials/accretion_start.md) runs a planet with this start and reads its heat, its temperatures and its first cooling. The [planet parameters](../Reference/config/planet.md) and the [output columns](../Reference/output.md) list the keys and the columns of this start.

## Limits

- **The heat is taken up at 1 bar.** The compression at depth follows at constant entropy. If deep rock takes up its heat at depth instead, the melting point there is higher and less rock melts. A separate calculation for 1 Earth mass then gives a CMB of 3787 K, which is 1048 K colder, with 1 % of the mantle molten. This question is open.
- **The largest planet.** The tables end near 4870 K at 1 bar. With the default shares, a core of 32 % by mass and 278 K from star light, a planet of 5.7 Earth masses reaches this temperature. A run above it stops with an error message that gives the mass, the temperature and the end of the tables.
- **The heat of the melts.** The PALEOS tables give molten rock and iron more heat than the [NIST-JANAF tables](https://janaf.nist.gov) of Chase (1998)[^cite-chase1998]. With the JANAF heats, a planet of 1 Earth mass would start 185 K hotter at the surface.

## Settings and events that change the start

- **The core law.** `interior_energetics.aragog.core_module.adiabat_mode` selects 1 of 2 laws for the temperature inside the core, `exact` (the default) or `power_law`. The law sets the density of the core. The numbers on this page are for `power_law`.
    - The surface temperature of the start does not depend on the law.
    - For 1 Earth mass the 2 laws give the same planet to 3 K at the CMB and 2 km in radius.
    - For 5 Earth masses, `power_law` gives a CMB 59 K hotter and a planet 16 km smaller than `exact`.
- **A start without the volatiles.** With `interior_struct.zalmoxis.equilibrate_init = false` the start belongs to the planet without its volatiles. By default PROTEUS repeats the balance for the rock and iron that the volatiles leave.
- **After a giant impact.** A full re-melt puts the mantle back to the start temperature. It does not use the heat of the impact.
- **Dissolved volatiles.** With `interior_struct.zalmoxis.dry_mantle = false`, volatiles that are dissolved in the melt count as rock. With 1 % of the planet mass dissolved, a planet of 1 Earth mass starts 2.5 K too hot.

## What the balance leaves out

- **Heat added after the balance.** `planet.ini_dsdr` (default $-4.698 \times 10^{-6}$ J kg$^{-1}$ K$^{-1}$ m$^{-1}$) adds a small entropy gradient to the start of Aragog and SPIDER in every temperature mode. For 1 Earth mass this makes the mantle at the CMB 11 K hotter and adds 0.02 MJ/kg, 0.7 % of the heat that the planet keeps. `planet.ini_dsdr = 0` removes it.
- **Heat of the atmosphere.** The balance does not include the heat that warms the atmosphere.
- **Other heat of growth.** The energy of compression, radioactive heat during growth, and heat lost between impacts. $f_a$ and $f_d$ stand for these losses.

**Where this is checked.** [The accretion start](../Validation/interior_energetics/accretion_start.md). The Zalmoxis documentation holds [the cases for the 2 energies and for the heat of rock and iron](https://proteus-framework.org/Zalmoxis/Validation/thermal_state.html).


[^cite-white2025]: N. I. White, J. Li, *[Initial thermal states of super-Earth exoplanets and implications for early dynamos](https://doi.org/10.1029/2024JE008550)*, Journal of Geophysical Research: Planets, 130, e2024JE008550, 2025. [SciX](https://scixplorer.org/abs/2025JGRE..13008550W/abstract).
[^cite-attia2026]: M. Attia, T. Lichtenberg, E. Jungová, M. Sastre, *[PALEOS: Multiphase equations of state and mass-radius relations for exoplanet interiors](https://doi.org/10.1051/0004-6361/202660790)*, Astronomy & Astrophysics, 713, A225, 2026. [SciX](https://scixplorer.org/abs/2026A%26A...713A.225A/abstract).
[^cite-chase1998]: M. W. Chase, *NIST-JANAF Thermochemical Tables, 4th edition*, Journal of Physical and Chemical Reference Data, Monograph 9, 1998.
