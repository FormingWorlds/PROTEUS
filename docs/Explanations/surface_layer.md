# Surface layer of the magma ocean

How thick is the layer through which a magma ocean loses its heat, and what sets this thickness?

**Short answer.** The melt mixes well below the surface and hardly at all right at it. The last few millimetres conduct the heat, and the whole temperature drop from the magma to the surface lies in them. A planet that loses more heat, or whose melt is less viscous, has a thinner layer. PROTEUS can hold the thickness at a fixed value, which is the default, or derive it at each step from the heat loss.

This page is about the open surface of a magma ocean. A solid crust is a different layer; see [Sub-grid lid and the surface skin](lid_coupling.md).

## Why the layer matters

The interior gives the magma temperature $T_\mathrm{magma}$ [K]. The atmosphere sees the surface temperature $T_\mathrm{surf}$ [K]. Between them lies the layer, with thickness $d$ [m] and thermal conductivity $k$ [W m$^{-1}$ K$^{-1}$]. It conducts the heat flux

$$F = \frac{k\,(T_\mathrm{magma} - T_\mathrm{surf})}{d}.$$

At a flux of 10$^5$ W m$^{-2}$ and $k$ = 2 W m$^{-1}$ K$^{-1}$, a layer of 1 cm makes the surface 500 K colder than the magma, and a layer of 5 mm makes it 250 K colder. A colder surface radiates less, so a thick layer slows the cooling of a hot planet. Behind a thick atmosphere the flux is small, and the layer matters little.

## Three choices for the thickness

`atmos_clim.surface_d` selects how PROTEUS gets $d$. Each choice needs `atmos_clim.surf_state = "skin"`, which is the default.

- **A number**, by default 0.01 m. The thickness is the same at every flux.
- **`"convection"`**. The thickness follows from the heat loss at each step, as the next section explains.
- **`"saturation"`**. The layer is a stack of condensates, such as graphite, that float on the surface; see the [model description](model.md#atmosphere-climate-agni-janus).

## The law

A magma ocean of depth $D$ [m] transports heat by convection. The vigour of convection is the Rayleigh number

$$\mathrm{Ra} = \frac{\alpha\,g\,\Delta T\,D^3\,\rho^2 c_p}{\eta\,k},$$

with the drop $\Delta T = T_\mathrm{magma} - T_\mathrm{surf}$, the gravity $g$ [m s$^{-2}$], and 4 properties of the melt: its thermal expansivity $\alpha$ [K$^{-1}$], density $\rho$ [kg m$^{-3}$], heat capacity $c_p$ [J kg$^{-1}$ K$^{-1}$] and viscosity $\eta$ [Pa s]. Solomatov (2015)[^cite-solomatov2015] gives the flux as

$$F = C\,\frac{k\,\Delta T}{D}\,\mathrm{Ra}^{1/3}$$

with $C$ = 0.089 for a free surface (his Eqs. 19 and 20). Solomatov & Stevenson (1993)[^cite-solomatovstevenson1993] give the same law in their Eq. 41. The depth $D$ cancels: the layer does not know how deep the ocean is. The layer conducts the same flux, so the 2 equations give

$$d = \left(\frac{\eta\,k^2}{C^3 \rho^2 c_p\,\alpha\,g\,F}\right)^{1/4}.$$

For an Earth-sized planet ($g$ = 10 m s$^{-2}$) that loses 10$^5$ W m$^{-2}$ through a melt of 0.1 Pa s, $d$ is 4.9 mm. At 10$^6$ W m$^{-2}$ it is 2.8 mm. The power 1/4 is weak: a melt that is 10,000 times stiffer has a layer that is 10 times thicker.

| Quantity | Value | Set by |
|---|---|---|
| $C$ | 0.089 (0.05 to 0.2) | `atmos_clim.surface_convection_coefficient` |
| $k$ | 2 W m$^{-1}$ K$^{-1}$ | `atmos_clim.surface_k` |
| $\eta$ | 100 Pa s | `interior_energetics.melt_viscosity`: the constant `melt_log10visc` (log10 of $\eta$), or a law |
| $\rho$, $c_p$, $\alpha$ | 2400 kg m$^{-3}$, 2400 J kg$^{-1}$ K$^{-1}$, 7e-5 K$^{-1}$ | constants, rounded from the PALEOS table of liquid MgSiO$_3$ at 0.01 to 5 GPa |

Aragog and SPIDER take a constant viscosity of the melt from the same setting, so the mantle agrees with the layer. The default, 100 Pa s, is far stiffer than a hot melt: liquid MgSiO$_3$ at 1 bar has about 0.2 Pa s at 2000 K, and less when it is hotter. PROTEUS therefore logs a warning when the constant is above 1 Pa s.

With `melt_viscosity = "mgsio3"` the viscosity follows a [law in temperature and pressure](model.md#the-viscosity-of-the-melt). The layer takes it at the magma temperature and the surface pressure, and Aragog takes the same law in the mantle; SPIDER has no such option. Lebrun et al. (2013)[^cite-lebrun2013] also calculate the viscosity of their magma ocean from its temperature. At a loss of 10$^5$ W m$^{-2}$ the layer is 5.7 mm thick over a magma of 2000 K and 2.6 mm over one of 3000 K. It grows as the magma cools, because the heat loss falls and because the melt stiffens.

## In the coupled run

PROTEUS computes $d$ once per iteration, after the interior and the outgassing and before the atmosphere. The flux in the law is `F_atm` of the last converged atmosphere solve, and the gravity is that of the current iteration. The flux of a [rejected solve](coupling_loop.md#what-a-rejected-row-takes) can be far off, so it does not set the layer. Only before the first converged solve does the law take `F_atm` of the iteration before, converged or not, and in the first iteration the flux guess of the start. The helpfile stores $d$ and $k$ as `boundary_layer_thickness` and `boundary_layer_conductivity`.

An old flux gives a slightly wrong thickness, but the error dies out fast. A flux that is wrong by a factor $x$ gives a new flux that is wrong by less than $x^{1/4}$, as long as a hotter surface loses more heat. For a planet without gas at 2000 K and a first guess that is 270 times too small, the layer is 4.1, 1.26 and 1.04 times its final value in the first 3 iterations.

With `interior_energetics.surface_flux_law = "follow"` the [heat loss changes during the step](surface_heat_loss.md#the-heat-loss-that-follows-the-magma-temperature), along a [slope](surface_heat_loss.md#where-does-the-slope-come-from): the change of the heat loss per kelvin of magma temperature. With `surface_d = "convection"`, this slope takes into account that a larger loss makes the layer thinner, and so does a less viscous melt.

When VULCAN solves the climate of a snapshot again with AGNI (`atmos_chem.vulcan.couple_agni = true`), the layer keeps the thickness of that snapshot.

### How does PROTEUS check the flux?

After each converged atmosphere step, PROTEUS compares the flux that the layer conducts with the flux that the atmosphere solver balanced against it:

- the flux at the bottom of the atmosphere for AGNI,
- the flux at the top for the AGNI solver of a transparent atmosphere,
- the net flux of the dummy atmosphere.

This is the flux of the current step, before `planet.prevent_warming` changes `F_atm`. The atmosphere module also gives the largest difference that its solver accepts, and a larger one stops the run. For an opaque atmosphere in AGNI with the default settings, this is 300 W m$^{-2}$, or 0.3 %, at a flux of 10$^5$ W m$^{-2}$, and 0.5 W m$^{-2}$ at a flux near 0. JANUS gives no such limit, so its steps are not checked.

A solve that does not converge is not checked. When its row [takes the flux of the last converged solve](coupling_loop.md#what-a-rejected-row-takes), the layer can have another thickness than in that solve. The layer must still conduct the same flux, so PROTEUS sets

$$T_\mathrm{surf} = T_\mathrm{magma} - \Delta T_\mathrm{c}\,\frac{d}{d_\mathrm{c}},$$

with the temperature drop $\Delta T_\mathrm{c}$ [K] and the thickness $d_\mathrm{c}$ [m] of the converged solve and the thickness $d$ of this row. If this temperature is not above 0 K, the surface keeps the temperature from which the solve started.

## Limits

- **Small heat loss.** The flux in the law is held at 100 W m$^{-2}$ or above. At that flux the drop is only 1 to 2 K at 0.1 Pa s, so this limit changes the surface little.
- **Heat gain.** The law describes a surface that cools. For a planet that gains heat, PROTEUS keeps the layer of a loss of 100 W m$^{-2}$. This thickness is an assumption, not a result of the law. It matters for a strong gain: under star light of 2 MW m$^{-2}$, the surface of a magma of 1800 K and 0.1 Pa s without gas is 620 K hotter than the magma.
- **Crystals.** The law takes the viscosity of pure melt also when the mantle is partly solid. With `melt_viscosity = "mgsio3"` this melt stiffens as it cools, to 109 Pa s at 1500 K, but it still holds no crystals.
- **Giant impacts.** Until an atmosphere solve converges after an impact, the layer follows the small flux from before it, so it is too thick and the surface too cold. The converged solves that follow remove this in a few iterations.

### How uncertain is the thickness?

- **Conductivity.** This is the least certain constant. With $k$ = 4 in place of 2 W m$^{-1}$ K$^{-1}$, the layer is 1.41 times thicker and the temperature drop is 0.71 times as large.
- **Coefficient.** Katsaros et al. (1977)[^cite-katsaros1977] measured 0.156 in water that cools by evaporation. The layer is then 0.66 times as thick.
- **Melt properties.** The PALEOS table itself, at 1 to 1000 bar and 1900 to 3000 K, gives a layer that is 17 % thinner to 5 % thicker than the 3 constants.
- **Composition.** The constants are those of MgSiO$_3$, not of mantle rock.
- **Temperature of the viscosity.** The melt inside the layer is colder and stiffer than the magma. PROTEUS takes the viscosity at the magma temperature. At a loss of 10$^5$ W m$^{-2}$ the law `"mgsio3"` gives a viscosity contrast across the layer of 1.2 over a magma of 3000 K and of 13 over one of 2000 K. Solomatov (2015)[^cite-solomatov2015] judges that a contrast of up to a factor of 10 has little effect on the heat flux, so the layer over the magma of 2000 K is outside this range. With the viscosity at the mean temperature of the layer, the layer would be 3 % thicker at 3000 K and 61 % thicker at 2000 K. This mean temperature depends on the unknown thickness, so the equation can have more than 1 solution; the 61 % belongs to the thinnest one.

### Which settings does PROTEUS refuse?

With `surface_d = "convection"`, a config with one of these settings does not load:

- `atmos_clim.surf_state` other than `"skin"`: the atmosphere then solves no balance with the layer.
- `interior_energetics.module = "boundary"`: this interior needs `surf_state = "fixed"`.
- `atmos_clim.surface_k = "saturation"`: the law needs a number for the conductivity.
- `atmos_clim.dummy.fixed_flux` above 0 with the dummy atmosphere: the heat loss is then fixed, whatever the layer does.
- `interior_energetics.aragog.lid_mush_base = true`: `F_atm` is then the mean over the lid and the open melt, and the law needs the flux of the open melt.
- `interior_energetics.surface_bc_mode = "grey_body"` in Aragog or SPIDER: the interior then cools as a bare black body and ignores the flux through the layer.
- `interior_energetics.param_utbl = true` in Aragog or SPIDER: this is a second model of the drop over the same layer.
- `interior_energetics.const_properties = true` in Aragog or SPIDER: the interior then uses another viscosity, `const_log10visc`.

To compare a layer of 1 cm with one from convection on the same planet, follow the tutorial [Surface layer from convection](../Tutorials/surface_layer.md). The settings are in the [atmosphere reference](../Reference/config/atmosphere.md).

**Where this is checked.** [Surface layer from convection](../Validation/atmos_clim/surface_layer.md) compares the law with its closed form, with 7 published cooling curves and with a published fit for a bare surface.

[^cite-katsaros1977]: K. B. Katsaros, W. T. Liu, J. A. Businger, J. E. Tillman, *[Heat thermal structure in the interfacial boundary layer measured in an open tank of water in turbulent free convection](https://doi.org/10.1017/S0022112077001219)*, Journal of Fluid Mechanics, 83, 311-335, 1977.
[^cite-lebrun2013]: T. Lebrun, H. Massol, E. Chassefière, A. Davaille, E. Marcq, P. Sarda, F. Leblanc, G. Brandeis, *[Thermal evolution of an early magma ocean in interaction with the atmosphere](https://doi.org/10.1002/jgre.20068)*, Journal of Geophysical Research: Planets, 118, 1155-1176, 2013. [SciX](https://scixplorer.org/abs/2013JGRE..118.1155L/abstract).
[^cite-solomatov2015]: V. Solomatov, *[Magma Oceans and Primordial Mantle Differentiation](https://doi.org/10.1016/B978-0-444-53802-4.00155-X)*, Treatise on Geophysics (Second Edition), 9, 81-104, 2015.
[^cite-solomatovstevenson1993]: V. S. Solomatov, D. J. Stevenson, *[Suspension in convective layers and style of differentiation of a terrestrial magma ocean](https://doi.org/10.1029/92JE02948)*, Journal of Geophysical Research: Planets, 98, 5375-5390, 1993. [SciX](https://scixplorer.org/abs/1993JGR....98.5375S/abstract).
