# PROTEUS Model Framework

## Overview

PROTEUS is a modular framework for simulating the time evolution of small (exo)planets. It is designed to be flexible, reflecting the broad diversity of planetary conditions already discovered, with the view of being updated to incorporate additional physics as the need arises. This approach stands in contrast to common monolithic models in the literature. PROTEUS is free and open-source, which permits external scrutiny of its workings. It is directly based upon the model of Lichtenberg et al. (2021)[^cite-lichtenberg2021] although the code has evolved substantially from that state.

## Design philosophy

George Box famously put that "all models are wrong, but some are useful". PROTEUS therefore leverages a modular and hierarchical modelling approach. Multiple independent models can fill the role of a given module, and each model can be used stand-alone. Hierarchical modelling allows inter-comparison of simple and complex models, taking advantage of the easy comprehension of the simple in order to diagnose and validate the qualitative behaviour of the complex. Simplified _dummy_ modules are not designed for quantitatively meaningful calculations, but only to qualitatively capture end-member behaviours.

## System architecture

Although PROTEUS aims to treat the problem of *planetary* evolution, it must necessarily also handle external processes which act upon the planet (e.g. tidal heating). The framework therefore models the combined system of a planet, its orbital mechanics, and the evolution of its host star. The planet itself is conceptually sub-divided into a vaporised *atmosphere* component above an *interior* component containing a silicate mantle and metallic core. PROTEUS facilitates communication between individual software *modules* which each implement a model for a specific part of the overall system. Conceptually, PROTEUS modules (e.g. the interior) are 'slots' which are filled by specific implementations: the 'models' (e.g. Aragog).

<figure markdown="span">
<object type="image/svg+xml" data="../assets/proteus_modules_schematic.svg" class="mod-diagram mod-diagram--light" aria-label="PROTEUS module schematic (light mode)">PROTEUS module schematic (light mode)</object>
<object type="image/svg+xml" data="../assets/proteus_modules_schematic_darkmode.svg" class="mod-diagram mod-diagram--dark" aria-label="PROTEUS module schematic (dark mode)">PROTEUS module schematic (dark mode)</object>
<figcaption><b>Schematic of the PROTEUS modular architecture.</b>
Radial domains (labelled boxes) are each handled by interchangeable
modules; the star and orbit provide external forcing; arrows show the
quantities exchanged at each coupling timestep.</figcaption>
</figure>

The planet is divided into radial domains: a metallic core, a silicate
mantle (solid and partially molten), a surface boundary layer, and a
volatile atmosphere. The star and orbit force the system through
instellation, XUV flux, and tidal heating. At each coupling timestep,
the interior module passes the surface temperature and heat flux upward
to the atmosphere, which returns the outgoing longwave radiation; the
outgassing module partitions volatiles between the melt and the
atmosphere based on the current temperature and melt fraction; and the
escape module removes mass from the top of the atmosphere driven by the
stellar XUV flux. Multiple implementations are available for each slot
(e.g. Aragog or SPIDER for the interior, AGNI or JANUS for the
atmosphere), enabling hierarchical model intercomparison.

### Module overview

| Module | Implementations | Role |
|--------|----------------|------|
| Structure | [Zalmoxis](https://proteus-framework.org/Zalmoxis/), dummy | Interior structure (radius, density, gravity profiles) |
| Interior | [SPIDER](https://proteus-framework.org/SPIDER/), [Aragog](https://proteus-framework.org/aragog/), boundary, dummy | Mantle/core thermal evolution |
| Atmosphere (climate) | [AGNI](https://www.h-nicholls.space/AGNI/), [JANUS](https://proteus-framework.org/JANUS/), dummy | Radiative-convective profile |
| Atmosphere (chemistry) | [VULCAN](https://github.com/FormingWorlds/VULCAN), dummy | Chemical kinetics |
| Star | [MORS](https://proteus-framework.org/MORS/), dummy | Stellar evolution and spectrum |
| Escape | [ZEPHYRUS](https://github.com/FormingWorlds/ZEPHYRUS), dummy | Atmospheric escape |
| Outgassing | [CALLIOPE](https://proteus-framework.org/CALLIOPE/), [atmodeller](https://github.com/FormingWorlds/atmodeller), dummy | Volatile exchange between interior and atmosphere |
| Tides | [Obliqua](https://proteus-framework.org/Obliqua), [Lovepy](https://github.com/nichollsh/LovePy), dummy | Tidal response of the planet (Love numbers, heating) |
| Orbit | PROTEUS (internal) | Orbital evolution (semi-major axis, eccentricity, spin) |
| Accretion | [Morrigan](https://proteus-framework.org/Morrigan/), timeline, dummy | Protoplanet growth by giant impacts |
| Observations | [petitRADTRANS](https://petitradtrans.readthedocs.io/), none | Synthetic transit and eclipse spectra |

Each module is maintained in its own repository and can be used as a standalone package outside of PROTEUS. The following sections describe each module's physical role and how PROTEUS couples to it.


---

## Interior structure: Zalmoxis

[Zalmoxis](https://proteus-framework.org/Zalmoxis/) computes the hydrostatic equilibrium structure of a differentiated planet (metallic core + silicate mantle + volatile envelope). Given a total planet mass, bulk composition, and surface temperature, Zalmoxis integrates the equations of hydrostatic equilibrium inward from the surface using a tabulated equation of state (EOS), returning radial profiles of pressure, density, temperature, and gravitational acceleration. It also computes the core radius, mantle mass, and surface gravity.

Zalmoxis supports several EOS backends, including the PALEOS MgSiO$_3$ tables and the Wolf & Bower (2018)[^cite-wolf2018] parameterisation. The PALEOS mantle EOS comes in two forms: `PALEOS:MgSiO3` solves the structure on the unified table and derives the solidus from the liquidus with a fixed mushy-zone factor (by default the solidus-to-liquidus ratio of Stixrude (2014)[^cite-stixrude2014], applied to the PALEOS liquidus), while `PALEOS-2phase:MgSiO3` uses separate solid and liquid tables for the latent-heat entropy gap across the melting curve and derives the solidus from the liquidus with the same mushy-zone factor. Both are detailed in the [interior configuration reference](../Reference/config/interior.md).

The structure solution is used by PROTEUS to initialise the planet's radius and to dynamically update the structure during the simulation when the interior thermal state changes (see [Structure-interior coupling](#structure-interior-coupling) below).

### Which entropy do the solids have?

In every PALEOS MgSiO$_3$ table Zalmoxis [raises the entropy](https://proteus-framework.org/Zalmoxis/Explanations/bridgmanite_entropy.html) of bridgmanite and post-perovskite, the solids above 12 GPa, to agree with laboratory data (`interior_struct.zalmoxis.brg_entropy = "debye893"`, the default); `"paleos"` keeps the entropy of the files. The [Zalmoxis tutorial](https://proteus-framework.org/Zalmoxis/Tutorials/spider_tables.html#step-5-the-entropy-of-bridgmanite) builds the tables with both values. The [entropy of the tables](../Validation/interior_struct/brg_entropy.md) page shows what the correction changes in the heat flow that Aragog computes.

### How much heat does the melt hold?

The heat capacity of the MgSiO$_3$ melt decides how much heat a magma ocean must lose before it can freeze. The liquid table of PALEOS gives 6.5 k per atom at 1 bar and 1831 K, while calorimetry gives 4.2 to 4.6 (k is the Boltzmann constant). With `interior_struct.zalmoxis.melt_heat = "twostate"` Zalmoxis [calculates the melt again](https://proteus-framework.org/Zalmoxis/Explanations/melt_heat.html) with a bounded heat capacity and 4.2 k per atom at this state; the default `"paleos"` reads the table as it is. The calculated melt needs the 2-phase tables (`mantle_eos = "PALEOS-2phase:MgSiO3"`), because the melting curve of the unified table belongs to the PALEOS melt. The [elastic moduli for the tides](../Validation/interior_energetics/rheology_paleos.md) come from the PALEOS melt with both values.

### How do SPIDER and Aragog read the liquidus?

SPIDER and Aragog read the liquidus as the entropy of the melt at the liquidus temperature. This entropy falls with pressure above about 145 GPa. By default PROTEUS keeps the written curve from falling, because a falling curve can shorten the time step when the mantle starts to freeze. In the deep mantle of a large planet the default liquidus is then [too hot](../Validation/interior_struct/zalmoxis.md#liquidus-that-aragog-reads), at 10 Earth masses by over 1000 K at the highest pressure of the tables. With `interior_struct.zalmoxis.liquidus_curve = "exact"` the curve follows the melt. The [Zalmoxis tutorial](https://proteus-framework.org/Zalmoxis/Tutorials/spider_tables.html) builds the tables with both curves.

### Which melting curve does the mantle have?

The liquidus is the temperature above which the mantle rock is fully molten. `interior_struct.zalmoxis.mantle_melting_curve` selects 1 of 2 curves for it: a published one, which is the default, or one that is up to 942 K colder.

- `"paleos"`, the default, is Belonoshko et al. (2005)[^cite-belonoshko2005] below 2.55 GPa and Fei et al. (2021)[^cite-fei2021] above.
- `"equilibrium"` is, from 21.6 to 150 GPa, [the temperature at which the melt and the solid of the tables have equal Gibbs energies](https://proteus-framework.org/Zalmoxis/Explanations/mantle_melting_curve.html). The 2 tables have separate zero points of the energy, and their difference is set so that the curve meets the published one at 150 GPa. The heat of melting then agrees with the slope of the curve and the change of volume. Below 21.6 GPa the curve is a fit to measured melting points, and above 150 GPa it equals the default.

The solidus is `mushy_zone_factor` times the liquidus with both curves, so it moves too. The equilibrium curve belongs to the calculated melt, and PROTEUS stops a run that selects it without these settings:

```toml
[interior_struct]
module = "zalmoxis"

[interior_struct.zalmoxis]
mantle_eos           = "PALEOS-2phase:MgSiO3"
brg_entropy          = "debye893"
melt_heat            = "twostate"
liquidus_curve       = "exact"
mantle_melting_curve = "equilibrium"
```

At the start and at a resume PROTEUS [compares the curve](../Reference/api/interior_struct_melting_curve_check.md) that the structure, the melt model, the rheology and the pressure-entropy tables read, and stops when one of them has another. It reads the tables at their own pressures. Between 2 of them the tables round off the change of slope of the curve at 21.64 GPa. With the default `lookup_nP = 1350` the error is at most 4 K for planets of 0.5 to 10 Earth masses. With fewer pressures it grows, to about 30 K with 150, and a run whose curve is right can then stop at this check. So keep the default. The `dummy` interior and the `boundary` interior with `melt_model = "linear"` take their melting temperatures from their own settings. With them the option changes the structure, not the melt fraction of the interior.

The equilibrium curve has [limits](https://proteus-framework.org/Zalmoxis/Explanations/mantle_melting_curve.html#limits):

- At 25 GPa it is uncertain by about 400 K.
- Between 39 and 73 GPa it can still be too hot: all 7 samples that held liquid in experiments at these pressures lie below it, 6 of them within their error of 10 % in temperature.

The [Zalmoxis tutorial](https://proteus-framework.org/Zalmoxis/Tutorials/spider_tables.html#step-8-a-colder-melting-curve) builds the tables with both curves, and the tutorial [Two melting curves of the mantle](../Tutorials/melting_curve.md) runs a planet with each.

**Where this is checked.** [One melting curve in the whole run](../Validation/interior_struct/zalmoxis.md#one-melting-curve-in-the-whole-run).

### How cold can a solid mantle become?

The solid table of PALEOS v2 starts at 100 K. The pressure-entropy tables that Zalmoxis builds from it for Aragog and SPIDER start at about 104 K at 1 bar, for a planet of 1 Earth mass and the default resolution. The start changes with the pressure, the planet mass and `lookup_nS`. With a PALEOS-API mantle the solid table starts at 300 K. Aragog repeats a step that ends outside the tables with a shorter step, and the run stops when the last attempt fails too.

Attia et al. (2026)[^cite-attia2026] describe the states from 300 K up. The colder states have larger errors ([solid states below 300 K](https://proteus-framework.org/Zalmoxis/Explanations/ps_tables.html#solid-states-below-300-k) in the Zalmoxis documentation). The page [solid mantle below 300 K](../Validation/interior_energetics/cold_mantle.md) checks the cooling of such a mantle in Aragog.

Config section: `[interior_struct]`. Reference: [Interior configuration](../Reference/config/interior.md).

## Interior energetics: Aragog, SPIDER, boundary

The interior energetics module evolves the mantle temperature and melt fraction in time by solving the energy equation in the planetary interior.

**[Aragog](https://proteus-framework.org/aragog/)** (Python/JAX) solves the interior energy equation in the temperature-pressure (T-P) formulation. It discretises the mantle on a radial grid and advances the temperature profile using the SUNDIALS CVODE integrator (required unless a scipy solver is chosen explicitly) with an analytic Jacobian computed via JAX automatic differentiation. Aragog handles the full mushy-zone (partial melt) regime, including phase-dependent material properties, radiogenic heating, tidal heating, and core cooling. It is the recommended interior module for most configurations.

By default the core below the Aragog mantle is a heat reservoir of fixed heat capacity. With `interior_energetics.aragog.core_bc = "core_module"` the core has its own energy budget instead: secular cooling along the core adiabat, the latent heat of a growing inner core, the gravitational energy of the light elements it rejects, and radiogenic heat. The core temperature is then a state of the solver, and the heat flux through the core-mantle boundary follows from the temperature contrast between the core and the base of the mantle across a boundary layer. See [Core evolution](../How-to/usage_core_evolution.md).

**[SPIDER](https://proteus-framework.org/SPIDER/)** (C) uses the temperature-entropy (T-S) formulation of Bower et al. (2018)[^cite-bower2018]. It discretises the mantle on a staggered radial grid and solves the entropy equation using PETSc's implicit time integrator. SPIDER provides an independent cross-check on Aragog for the same physical problem formulated in a different thermodynamic variable. It requires PETSc and is an optional installation component.

**Boundary** solves a simplified single-node energy balance ODE for the mantle surface temperature, treating the mantle as a single thermal reservoir with Arrhenius or aggregate viscosity. It is useful for rapid exploration of parameter space and for configurations where the full radial resolution of Aragog or SPIDER is not needed.

Config section: `[interior_energetics]`. Reference: [Interior configuration](../Reference/config/interior.md).

### The rheological transition

How does the viscosity change between solid and molten mantle? The viscosity falls by many orders of magnitude through the partly molten zone. Aragog and SPIDER blend the logarithms of the solid viscosity $\eta_s$ (`interior_energetics.solid_log10visc`) and the melt viscosity $\eta_l$ ([next section](#the-viscosity-of-the-melt)):

$$\log_{10}\eta = (1 - w)\log_{10}\eta_s + w\log_{10}\eta_l, \qquad w = \tfrac{1}{2}\left(1 + \tanh\frac{\phi - \phi_c}{\Delta\phi}\right),$$

with $\phi$ the melt mass fraction, $\phi_c$ the centre `interior_energetics.rfront_loc` (default 0.4) and $\Delta\phi$ the width `interior_energetics.rfront_wid` (default 0.2). The melt weight $w$ is 0.12 at $\phi_c - \Delta\phi$ and 0.88 at $\phi_c + \Delta\phi$. Next to the solidus and the liquidus, a second tanh step of scale `interior_energetics.spider.matprop_smooth_width` (default 0.01) mixes this blend with the pure solid or pure melt viscosity. With `interior_energetics.aragog.rheology.enabled = true`, $\eta_s$ is a solid viscosity that depends on temperature and pressure.

This section writes the melt mass fraction as $\phi$ and the melt volume fraction as $\phi_v$. [Outgassing, rock vapour and volatile trapping](outgas.md) writes the same centre `rfront_loc` as $\Phi_c$ and uses $\phi$ for the porosity, which is a melt volume fraction.

Creep experiments give $\eta \propto \exp(-\alpha\phi_v)$, with $\alpha$ a constant. Scott & Kohlstedt (2006)[^cite-scott2006] find $\alpha = 21 \pm 1$ for diffusion creep and $32 \pm 1$ for grain-boundary sliding, for $\phi_v$ from 0 to 0.25. The mass fraction is $\phi = \phi_v/[\phi_v + r(1 - \phi_v)]$, with $r$ the ratio of solid to melt density, so the slope of the blend in $\phi_v$ depends on $r$. The blend is not an exponential in $\phi_v$, so its $\alpha$ is the negative slope of a straight line fitted to $\ln\eta$ against $\phi_v$ from 0.02 to 0.25. This $\alpha$ is proportional to $\log_{10}(\eta_s/\eta_l)$. With the default viscosities and the solid rheology off, $\alpha$ falls from 30.9 at $r$ = 1.0 to 19.8 at $r$ = 1.3 at the default width; a width of 0.15 gives 20.6 to 11.5.

The critical Rayleigh number $\mathrm{Ra}_\mathrm{crit}$ of the boundary layer above the core-mantle boundary sets its thickness: the layer is as thick as a layer whose Rayleigh number equals $\mathrm{Ra}_\mathrm{crit}$. So the core heat flux at a given temperature contrast scales as $\mathrm{Ra}_\mathrm{crit}^{-1/3}$. With `interior_energetics.aragog.core_bc = "core_module"` and `ra_crit_cmb = "phase"` (the default), Aragog blends a liquid and a solid $\mathrm{Ra}_\mathrm{crit}$ with the melt weight $w$ of the bottom cell.

**Where this is checked.** [Critical Rayleigh number by phase](https://proteus-framework.org/aragog/Validation/core.html#15-critical-rayleigh-number-by-phase) on the core Validation page of Aragog.

### The viscosity of the melt

The setting `interior_energetics.melt_viscosity` selects the viscosity of the liquid part of the mantle.

- **`"constant"`** gives all melt a viscosity of `10**interior_energetics.melt_log10visc` Pa s, at each temperature and pressure. The default is 100 Pa s.
- **`"mgsio3"`**: a law in temperature and pressure for liquid MgSiO$_3$. At the surface it gives 109 Pa s at 1500 K, 0.18 Pa s at 2000 K and 0.0073 Pa s at 3000 K. Pressure first makes the melt thinner and then stiffer: at 3000 K the viscosity is lowest near 3 GPa, 30 % below the value at the surface, passes that value at 9 GPa and reaches 0.27 Pa s at 60 GPa.

The law is part of Aragog. Its page [The viscosity of the melt](https://proteus-framework.org/aragog/Explanations/melt_viscosity.html) gives the formula, the sources, the limits (below 1800 K, real mantle rock, dissolved water, large crystals) and the cost in solver steps.

The melt viscosity acts in 5 places. Each takes the law at its own temperature and pressure:

| Place | Where the law is evaluated | What the viscosity decides |
|---|---|---|
| Mantle in Aragog | each node | how fast crystals and melt separate, and the melt side $\eta_l$ of the rheological transition |
| Boundary layer above the core, with `interior_energetics.aragog.core_bc = "core_module"` | mean of the core temperature and the temperature of the lowest cell, pressure of the core-mantle boundary | heat flux out of the core, with the power -1/3 at a fixed critical Rayleigh number |
| [Surface layer](surface_layer.md) | magma temperature, surface pressure | thickness of the layer, with the power 1/4 |
| [Trapped volatiles](outgas.md#the-2-timescales) | each node of the freezing front, or each layer | how fast the melt percolates out of the mush |
| Tides in Obliqua | each node, then 1 geometric mean over the mass of the melt | dissipation in the melt |

At each node, Aragog, the trapping and the tides take the temperature from the phase model of Aragog. Near the solidus and the liquidus this temperature is smoothed, so it differs from the one read directly from the equation of state.

### What the law changes in a run

Thin melt separates from the crystals faster, and it gives a thinner surface layer, so the planet loses heat faster. In the [Earth-mass example](../Validation/interior_energetics/melt_viscosity.md#an-earth-mass-planet-with-the-law) the mantle reaches 50 % melt after 35.2 kyr of model time with the law and 64.8 kyr with 100 Pa s. The cost of the law depends on the planet. In this example Aragog takes 0.7 times as many steps with the law as with 100 Pa s from 95 to 50 % melt. In a planet close to its star it takes [15 times as many](../Validation/interior_energetics/melt_viscosity.md#what-the-law-costs). The [Aragog page](https://proteus-framework.org/aragog/Explanations/melt_viscosity.html) explains why a thin melt can need more steps. The computer time does not grow in the same way, because the law also changes the number of coupled steps.

### Which settings take the law?

The mantle, the trapping and the tides use it with `interior_energetics.module = "aragog"`. With the dummy interior only the surface layer uses it. PROTEUS refuses it with SPIDER, with the boundary interior, and in Aragog with `const_properties = true`, because these take the viscosity from other settings. A resumed run must keep the choice of its first part, unless `interior_energetics.aragog.allow_resume_law_change` is set.

**Where this is checked.** [Melt viscosity](../Validation/interior_energetics/melt_viscosity.md) for the coupled planet, and the [Validation page of Aragog](https://proteus-framework.org/aragog/Validation/melt_viscosity.html) for the law itself.

## Atmosphere climate: AGNI, JANUS

The atmosphere climate module solves the radiative-convective equilibrium structure of the atmosphere given the surface temperature, surface pressure, atmospheric composition, and incoming stellar spectrum. [How much starlight the planet absorbs](#how-much-starlight-the-planet-absorbs) explains the share of the stellar flux that the column receives.

**[AGNI](https://www.h-nicholls.space/AGNI/)** (Julia) is a radiative-convective atmosphere model that uses the SOCRATES spectral radiative transfer library (Fortran) as its radiation core. AGNI solves for the self-consistent atmospheric temperature profile by iterating a Newton solver on the radiative-convective flux balance. It supports grey-gas and correlated-k radiative transfer, Rayleigh scattering, clouds, and condensation of volatile species ([where sulfur rains out](sulfur_condensation.md)). AGNI returns the outgoing longwave radiation (OLR), Bond albedo, and atmospheric temperature-pressure profile.

If the first energy solve fails, see [how AGNI starts a second attempt](coupling_loop.md#how-agni-starts-a-second-attempt).

**[JANUS](https://proteus-framework.org/JANUS/)** (Python) is a 1D convective atmosphere module that computes a radiative-convective profile using a band-averaged two-stream approach. JANUS is faster than AGNI but makes stronger simplifying assumptions (e.g. no iterative Newton solve; a prescribed adiabatic lower atmosphere). It is useful for parameter sweeps and initial exploration.

With `surf_state = 'skin'`, a conductive skin of thickness `surface_d` and conductivity `surface_k` separates the magma from the atmosphere, and carries the flux $k\,(T_\mathrm{magma} - T_\mathrm{surf}) / d$. With `surface_d = 'convection'` the thickness follows from the heat loss of the magma ocean at each step; see [Surface layer of the magma ocean](surface_layer.md).

Instead, setting both `surface_d` and `surface_k` to `'saturation'` derives the skin from the condensates formed at the surface, such as graphite. Each condensate is spread over the surface as a layer at its density, and the layers are stacked in series: $d = \sum_i d_i$ and $k = d / \sum_i (d_i / k_i)$, with a constant conductivity per condensate (`condensate_conductivity` in `proteus.utils.constants`). 

With `surf_state = 'skin'`, every level of the AGNI column carries the skin flux in equilibrium. AGNI stops before exact equilibrium: it accepts a profile when the 4-norm (the 4th root of the sum of the 4th powers) of its flux residuals (the flux change across each layer, and the gap between the bottom flux and the skin flux) is below `agni.solution_atol` plus `agni.solution_rtol` times $c_\mathrm{max}$, the largest absolute net flux of the 4 deepest levels. At the defaults (0.5 W m$^{-2}$ and 3e-3) and 50 layers, so 51 residuals, a level flux can then differ from the skin flux by up to $51^{3/4}$ times this threshold, $0.057\,c_\mathrm{max}$ plus 9.5 W m$^{-2}$. Below $c_\mathrm{max}$ of about 167 W m$^{-2}$ (atol/rtol), as in late columns near equilibrium with the interior, the atol term is the larger one, so there `solution_rtol` changes little. `F_atm`, the flux of the top level, is the heat loss that the interior module takes for the next step, so this balance sets the cooling of the interior. [Energy balance of a hot, thick column](../Validation/atmos_clim/agni.md#energy-balance-of-a-hot-thick-column) derives this bound and checks it on 1 column.

### The spectral file

Which spectral file should a run use? The default, Proudspire with 64 bands, gives the net upward flux within 10 % of Proudspire with 2048 bands at 7 of 9 tested atmosphere states. A run that needs the flux to a few percent, or that starts from a hot, O$_2$-rich atmosphere, can set 256 bands. With JANUS, 256 bands are the recommended minimum: for an atmosphere with 46 % O$_2$ and the surface temperature fixed at 3242 K the JANUS flux is 64 % too low with 64 bands and 18 % too low with 256 bands.

AGNI and JANUS compute the radiation in the bands of a SOCRATES spectral file, chosen by `atmos_clim.spectral_group` and `atmos_clim.spectral_bands`. For each band the file holds the absorption of each gas as k-terms, the weighted absorption coefficients of the correlated-k method, on a grid of pressure and temperature. Proudspire holds line data for 14 gases ([SOCRATES spectral file reference](https://github.com/FormingWorlds/SOCRATES/blob/4a7bfd9c/docs/Reference/proteus_spectral_file_reference.md#proudspire)).

A band merges absorption features of different strength, so fewer bands are faster and less exact: for an atmosphere with 46 % O$_2$ above a magma ocean at 4168 K, 64 bands give 12.9 % less flux than 2048 bands, while the largest error at the 9 states of the test is 9.2 % with 128 bands and 4.8 % with 256 bands. These errors come from solves at `solution_rtol` = 1e-3; at the default tolerance a hot early state can end further from flux balance than these errors. Choose a group that holds the main gases of the planet; Sovngarde adds rock vapours to the Proudspire gases. Set the group and the band count together: a config that sets only the group gets 64 bands, which not every group has ([available band counts](../Reference/data.md#spectral-files)).

**Where this is checked.** [Spectral resolution of the default spectral file](../Validation/atmos_clim/spectral_file.md).

#### Limits of the k-tables

- The grid of Proudspire 64 spans 1 Pa (10$^{-5}$ bar) to 10$^4$ bar and 25 K to 5000 K. Outside it, SOCRATES uses the absorption at the nearest edge (`inter_pt_lookup.F90`). The default top of the column, `p_top` = 10$^{-10}$ bar (10$^{-5}$ Pa), lies far above this grid, so all layers above the 1 Pa level get the absorption at 1 Pa.
- The CH$_4$ and NH$_3$ data, from the DACE opacity database, stop at 10$^3$ bar and at 2500 K (CH$_4$) or 1900 K (NH$_3$); beyond, these gases use the nearest point ([Caveats](https://github.com/FormingWorlds/SOCRATES/blob/4a7bfd9c/docs/Reference/proteus_spectral_file_reference.md#caveats)).

### The gas continuum

Between its spectral lines a gas still absorbs. Part of this continuum comes from H$_2$O, and part from collision-induced absorption: 2 molecules that collide form a short-lived pair, and the pair absorbs where each molecule alone does not. The absorption grows with the product of the 2 partial pressures, so it matters most in thick atmospheres.

Why does a small absorption between the lines matter? In a steam atmosphere the water bands are already opaque, so heat from the hot deep layers escapes only through the gaps between them. The continuum closes these gaps. At a surface temperature of 600 K, a planet with a water inventory of 270 bar emits 293 W m$^{-2}$ with the continuum and 483 W m$^{-2}$ without it.

Unless a config sets `atmos_clim.continua = false`, AGNI includes the continuum that the spectral file holds. JANUS always includes it, and a grey gas has none. The setting `false` is for a test or a comparison: an AGNI run with a spectral file then warns at its start and at its end, and its results are not for science.

The data on collision-induced absorption stop at 800 K or below, except those of H$_2$-H$_2$, and those of the pairs with O$_2$ stop at 363 K or below. In a hotter gas the file uses the cross-section at the highest data temperature. The H$_2$O self-continuum is known at 296 K and scaled to other temperatures. So the continuum of a hot, O$_2$-rich early atmosphere is uncertain.

**Where this is checked.** [Gas continuum in AGNI](../Validation/atmos_clim/continuum.md) compares the steam case with 3 published models and gives the change in a coupled run. [Continuum data](../Reference/data.md#continuum-data-of-the-default-file) lists the data range of each pair.

### Scattering of ultraviolet light

How much ultraviolet light of a magma ocean leaves a planet with a thick atmosphere? Very little. Even where no gas absorbs this light, the molecules scatter most of it back to the surface. Where the star spectrum holds no light, PROTEUS sets the scattering coefficients itself.

This Rayleigh scattering is strongest at short wavelengths, because its cross-section varies approximately as $\lambda^{-4}$, where $\lambda$ is the wavelength in metres. A black surface at 3500 K emits only 0.04 % of its radiation below 290 nm, about 3200 W m$^{-2}$. Where the gas absorbs most of the radiation at longer wavelengths, these few ultraviolet bands would dominate the heat loss if nothing scattered their light.

With `atmos_clim.rayleigh = true` (the default), SOCRATES averages the scattering coefficient of a gas over each band, with the stellar spectrum as the weight. A band without starlight gets the coefficient 0. This happens below 290 nm with the PHOENIX spectra, which start at 300 nm. In these bands, PROTEUS weights the average with a black body at the effective temperature that the star had at its last spectrum update. It changes the coefficients in memory only. The log lists the bands, but `runtime.sf`, the spectral file of the run, still holds zero.

- Only AGNI runs get these weights; JANUS runs do not. With `atmos_clim.agni.spectral_file` set, AGNI uses the coefficients of that file as written.
- The weights add no starlight. Below 300 nm lies 0.03 % of the light of a black body at 3300 K, 3.3 % at 5800 K and 1.1 % of the [solar reference spectrum](../Reference/data.md#solar-spectra).
- In the default spectral file, H$_2$O, H$_2$, CO$_2$, N$_2$, O$_2$ and CH$_4$ scatter. SOCRATES has no scattering data for the other gases of the file, such as CO and SO$_2$; an option [adds 5 of them](#scattering-by-carbon-monoxide-and-sulphur-gases). A gas that is not in the file, such as He, does not scatter either.
- In nature O$_2$, O$_3$, SO$_2$, NH$_3$, H$_2$S and OCS absorb light below 290 nm. The opacity table of the default spectral file has zero for them there, so a thin atmosphere lets too much of this light pass. The cross-sections in the [data folder of VULCAN](https://github.com/FormingWorlds/VULCAN/tree/main/thermo/photo_cross) cover the whole range from 200 to 290 nm for O$_3$ and SO$_2$. They end at 279 nm for OCS, 240 nm for O$_2$, 238 nm for H$_2$S and 226 nm for NH$_3$.
- Band 5 of Proudspire 64 (290 to 318 nm) holds some starlight and keeps the SOCRATES average. The [coefficient test](../Validation/atmos_clim/rayleigh.md#coefficients-against-the-published-laws) gives the size of the error.
- The [reference page](../Reference/api/atmos_clim_rayleigh.md#limits-of-the-coefficients) covers the infrared bands and the limits of the refractive indices.

Dense gas changes this scattering: see [Scattering and refraction in dense gas](#scattering-and-refraction-in-dense-gas).

**Where this is checked.** [Rayleigh scattering in AGNI](../Validation/atmos_clim/rayleigh.md) compares the flux through a gas with the two-stream solution. The [tutorial](../Tutorials/scattering.md) shows the effect in a run.

### Scattering by carbon monoxide and sulphur gases

Does the CO of an atmosphere scatter light back to the surface?
By default no: the CO in the spectral file absorbs light but does not scatter it.
With `atmos_clim.agni.scatter_missing_gases = true`, CO, SO$_2$, H$_2$S, NH$_3$ and S$_2$ scatter where the file contains them.

The electric field of the light shifts the charge in a molecule, and the molecule then radiates in several directions.
The refractive index of the gas tells us how strong this shift is.
From it PROTEUS calculates the [scattering coefficient](../Reference/api/atmos_clim_rayleigh.md#scattering-by-the-additional-gases), the scattering area of 1 kg of gas.

For example, take pure CO at 1 bar in a constant gravity of 10 m s$^{-2}$.
The column holds 10,000 kg of gas above each m$^2$ of ground.
The scattering optical depth says how strongly a column scatters light: it is the scattering coefficient times this mass, and it has no unit.
At 500 nm the coefficient is about $1.83 \times 10^{-5}$ m$^2$ kg$^{-1}$, so the optical depth is 0.183.

The same option multiplies the scattering coefficient of methane by 0.868.
SOCRATES assumes 293.15 K for the measured refractive index of methane, but the measurement refers to 273.15 K.

- The option needs AGNI with `rayleigh = true` and no `agni.spectral_file`. Other configurations raise an error.
- O$_3$, OCS and HCN are also in the default spectral file. They still do not scatter.
- The calculation uses data of dilute gas. It extends the visible measurements into the ultraviolet and the infrared.
- The gas abundances, the absorption coefficients and the stellar flux do not change.

**Where this is checked.** [The gas measurements and band averages](../Validation/atmos_clim/rayleigh.md#carbon-monoxide-sulphur-dioxide-and-3-more-gases) test the cross sections and their transfer to AGNI. The [tutorial](../Tutorials/scattering.md#step-6-an-atmosphere-of-carbon-monoxide) shows the effect in a run.

### Scattering and refraction in dense gas

How much light does 1 kg of gas scatter when the gas is dense?
Often much less than in a dilute gas: at 1,000 K and 10,000 bar, 1 kg of nitrogen scatters about 0.22 times as much.
More heat then gets through a deep atmosphere.
Two options of `[atmos_clim.agni]` include the effects of dense gas, `dense_scattering` and `refraction`. Both are off by default.

#### The scattering factor of dense gas

Light scatters where the density of the gas changes from place to place.
In a dilute gas each molecule moves on its own, and these changes are large.
When the molecules keep a distance from each other, the density is more even.
The structure factor $S(0)$ is the size of the density changes relative to a dilute gas:

$$
S(0) = k_\mathrm{B} T \left(\frac{\partial n}{\partial p}\right)_T .
$$

Here $n$ is the number of molecules per m$^3$, $p$ the pressure in Pa, $T$ the temperature in K and $k_\mathrm{B}$ the Boltzmann constant.
A dilute gas has $S(0) = 1$.

With `dense_scattering = true`, AGNI multiplies the Rayleigh scattering of each layer by a factor $f$. For 1 gas it is

$$
f = \frac{S(0) + F - 1}{F\,(1-y)^4}, \qquad y = \frac{4\pi}{3}\,\alpha\,n .
$$

Here $\alpha$ is the polarisability volume of a molecule in m$^3$: it says how strongly light shifts the charge in the molecule. The King factor $F$ accounts for molecules that are not round. The number $y$ grows with the density of the gas.
The factor $(1-y)^{-4}$ is there because the light also acts on a molecule through its neighbours. It makes the scattering stronger and is 1 in a dilute gas.
The factor $f$ is above 1 where the attraction between the molecules is strong or $y$ is large. Steam at 1,000 K and 1,000 bar has $f = 1.7$.

For example, N$_2$ at 1,000 K and 10,000 bar has $S(0) = 0.094$, $y = 0.132$ and $F = 1.035$. So $f = (0.094 + 0.035) / (1.035 \times 0.868^4) = 0.22$.

In a mixture, places with a different composition scatter too. With the mole fraction $x_i$, the volume per molecule $v_i$, the structure factor $S_i$, the polarisability $\alpha_i$ and the King factor $F_i$ of each gas, the factor is

$$
f = \frac{\beta^2 \sum_i x_i v_i^2 S_i + \sum_i x_i (\alpha_i - \beta v_i)^2 + \sum_i x_i \alpha_i^2 (F_i - 1)}{(1-y)^4 \sum_i x_i \alpha_i^2 F_i}, \qquad \beta = \frac{\sum_i x_i \alpha_i}{\sum_i x_i v_i}, \qquad y = \frac{4\pi}{3}\,\beta .
$$

Here $\beta$ is the mean polarisability volume divided by the mean volume per molecule. The 3 sums in the numerator are the scattering by changes of density, of composition and of the direction of the molecules.
The factor acts on the gases that scatter in the run. CO and the sulphur gases scatter only with [`scatter_missing_gases`](#scattering-by-carbon-monoxide-and-sulphur-gases).

#### Refraction

Light in a dense gas travels more slowly than in vacuum, and hot dense gas holds and emits more of it.
The squared refractive index is

$$
n_\mathrm{r}^2 = \frac{1 + 2y}{1 - y} .
$$

With `refraction = true`, AGNI divides the mass of each layer in the transport of heat radiation by $n_\mathrm{r}^2$.
In deep gas that is thick to light, the heat flow of light then grows by $n_\mathrm{r}^2$ at the same temperatures. This follows from the equations of Kowalski & Saumon (2004)[^cite-kowalski2004].

The division is exact for gas that is thick to light and for gas that only scatters.
Between these limits a layer exchanges too little heat with the light. In [trial calculations with deep atmospheres](../Validation/atmos_clim/dense_gas.md#what-remains-uncertain) this changes the heat loss by about 1 % or less.

Only heat radiation gets this division. Starlight keeps the full mass of each layer.
For starlight that the gas both scatters and absorbs, the index cancels in the equations. So it does not change how fast such light fades with depth.
Two effects are missing. Starlight that is only scattered would need the division too. A slanted beam of the star also bends towards the vertical. [What remains uncertain](../Validation/atmos_clim/dense_gas.md#what-remains-uncertain) gives their size.

#### The density behind both options

Both options need the density of hot gas, up to pressures where no measurements exist.
AGNI describes each gas as hard spheres that attract each other:

$$
p = n k_\mathrm{B} T\, Z(\eta) - a n^2, \qquad Z = \frac{1 + \eta + \eta^2 - \eta^3}{(1-\eta)^3} .
$$

Here $a$, in J m$^3$, is the strength of the attraction.
$Z$ corrects for the volume of the spheres: it is the hard-sphere law of Carnahan & Starling (1969)[^cite-carnahan1969].
The spheres fill the share $\eta_0 = (\pi/6)\,n\,d^3$ of the volume, where $d$ is their diameter in m.
Real molecules are softer than spheres. So $Z$ takes an effective share $\eta = \eta_0/(1 + s\,\eta_0)$, where $s$ sets the softness.
The diameter is $d = d_0\,(T/1500\,\mathrm{K})^{-q}$, so the spheres shrink when the gas gets hotter. $d_0$ is the diameter at 1500 K, and $q$ sets how fast it shrinks.
The table `GASES` of the AGNI module `fluid` holds $d_0$, $q$, $a$, $s$, $\alpha$ and $F$. For 12 gases, helium included, the first 4 are fits to published equations of state. Neon, argon, krypton and xenon are hard spheres with sizes from their viscosities.
This density sets only the scattering and the refraction. The heights and masses of the layers keep the density that `real_gas` selects.

#### Limits of the dense gas options

- **Cold gas.** Below 700 K the law takes its values at 700 K. It is not meant for such gas deeper than about 1,000 bar. A run writes 1 warning when a layer below 700 K lies deeper than 100 bar.
- **Steam near its critical point.** At 700 K the peak of $S(0)$ lies at 450 bar in place of 350 bar. So the law gives less than half of the scattering at 350 bar and more than twice at 450 bar. From 900 K up it is within 7 % ([numbers](../Validation/atmos_clim/dense_gas.md#steam-near-its-critical-point)).
- **Very deep gas.** No data test the law above 100,000 bar. A run writes 1 warning when a layer lies deeper.
- **Sulphur vapour.** The equations for $n_\mathrm{r}$ and for the scattering grow without limit when $y$ comes close to 1. AGNI therefore gives no value above $y = 0.7$, where $n_\mathrm{r}^2 = 8$. Up to 300,000 bar only gas with much S$_2$ gets there. Pure S$_2$ at 1,500 K does above about 18,300 bar, and the run stops ([other states](../Validation/atmos_clim/dense_gas.md#what-remains-uncertain)).
- **Other species.** Up to 1 % of the molecules can lack constants, for example rock vapour. The same holds for molecules that AGNI does not list, as equilibrium chemistry can form in hot gas. With more, the run stops when the gas is deeper than 1 bar. Above this level such gas counts as dilute.
- **No usable value.** The solver rejects a trial temperature without a usable density or index. If the final state has none, the run stops with the gas, the temperature and the pressure.
- **AGNI version.** An AGNI without these options stops the run at the start when one of them is on.

With both options the heat loss still has an uncertainty of [about 20 percent](../Validation/atmos_clim/dense_gas.md#what-remains-uncertain). For a planet with CO gas it is larger if CO breaks up into CO$_2$ and carbon at depth.

**Where this is checked.** [Light in dense gas](../Validation/atmos_clim/dense_gas.md) compares the density law with reference data and the light in AGNI with exact solutions. The [tutorial](../Tutorials/scattering.md#step-7-light-in-dense-gas) shows both options in a run.

Config section: `[atmos_clim]`. Reference: [Atmosphere configuration](../Reference/config/atmosphere.md).

## Atmospheric chemistry: VULCAN

**[VULCAN](https://github.com/FormingWorlds/VULCAN)** (Python) is a photochemical kinetics code that computes steady-state atmospheric mixing ratios given a temperature-pressure profile, eddy diffusion profile, and UV stellar spectrum. In PROTEUS, VULCAN post-processes atmosphere snapshots after the simulation: automatically at its end with `atmos_chem.mode = "offline"`, or later with `proteus offchem`. `atmos_chem.times` selects the snapshots (the final state, all of them, a list of times, or a table of states such as a melt fraction or surface temperature). The chemistry does not feed back on the evolution; coupled (online) chemistry is not yet implemented. See [Postprocessing and chemistry](../How-to/usage_postprocessing.md#atmospheric-chemistry-with-vulcan).

Config section: `[atmos_chem]`. Reference: [Atmosphere configuration](../Reference/config/atmosphere.md).

## Stellar evolution: MORS

**[MORS](https://proteus-framework.org/MORS/)** (Python) provides stellar evolutionary tracks and spectral energy distributions. It supports two track families: **Spada**, from Spada et al. (2013)[^cite-spada2013] (rotation-dependent tracks with activity-calibrated XUV luminosities, suitable for solar-type stars) and **Baraffe**, from Baraffe et al. (2015)[^cite-baraffe2015] (mass-luminosity tracks for low-mass stars). For the mass in the config, or the nearest mass that the tracks have, MORS interpolates the radius, effective temperature, bolometric luminosity, and, for Spada tracks, the XUV luminosity at any stellar age. It also makes the spectrum of the star at that age: it starts from the spectrum of today (observed MUSCLES data, solar NREL data, or a synthetic PHOENIX spectrum) and changes the brightness and the colour with the track. [The light of the star](star_light.md) explains how a run uses this spectrum, and [Light of a star in a run](../Validation/star/star_light.md) checks it. A PHOENIX star outside the mass range of its tracks also needs its own `star.mors.phoenix_log_g`.

Config section: `[star]`. Reference: [Star and orbit configuration](../Reference/config/star_orbit.md).

### How much starlight the planet absorbs

Which share of the stellar flux enters one atmosphere column, and how warm is the planet in balance with it? With the default options the column stands for the mean of the whole planet, and its share is 1/4.

The factor 1/4 is geometry: a planet of radius $R$ catches starlight on a disk of area $\pi R^2$ and spreads it over a sphere of area $4 \pi R^2$. Two options of `[orbit]` set the share: the zenith angle $\theta$ (`zenith_angle`), between the starlight and the vertical, and the factor $f$ (`s0_factor`). The absorbed flux is

$$F_\mathrm{abs} = S\,(1 - A)\,f \cos\theta,$$

with $S$ the stellar flux at the planet (`F_ins`, W m$^{-2}$) and $A$ the Bond albedo (`atmos_clim.albedo_pl`). The atmosphere module takes this flux at the top of its column. The equilibrium temperature balances the same flux, $T_\mathrm{eqm} = (F_\mathrm{abs}/\sigma)^{1/4}$, with $\sigma$ the Stefan-Boltzmann constant.

Set the 2 options as a pair:

| The column stands for | `zenith_angle` | `s0_factor` | Share $f \cos\theta$ |
|---|---|---|---|
| the whole planet (default) | 48.19° | 0.375 | 0.25 |
| the whole planet, at a steeper path of the light | 54.74° | 0.433 | 0.25 |
| the day side | 48.19° | 0.75 | 0.5 |
| the point below the star | 0° | 1 | 1 |

The cosine of 48.19° is 2/3, the mean over the day side when each place counts by the starlight it receives. A factor of 0.25 is the complete geometry only at 0°: with 54.74° the share is 0.14, not 0.25.

For Earth, $S$ = 1361 W m$^{-2}$ and $A$ = 0.3 give $F_\mathrm{abs}$ = 238 W m$^{-2}$ and $T_\mathrm{eqm}$ = 255 K.

`T_eqm` decides whether [escape](#atmospheric-escape-zephyrus) is a boil-off, and sets the space temperature of the grey-body surface (`interior_energetics.surface_bc_mode`). JANUS takes `T_skin`, $2^{-1/4}\,T_\mathrm{eqm}$, for the top of its column when `atmos_clim.janus.tropopause = "skin"`. The star step updates both at the start, when more than `params.dt.starinst` years passed since the last update, and after a time step that PROTEUS cuts at an edge of a `star.bol_scale` interval.

The Bond albedo $A$ is the only reflection in $F_\mathrm{abs}$. When the gas or the surface (`atmos_clim.surf_greyalbedo`) reflects more light in the atmosphere module, the column absorbs less than $F_\mathrm{abs}$, and `T_eqm` does not change.

**Where this is checked.** [Equilibrium temperature of 4 planets](../Validation/star/wrapper.md#equilibrium-temperature-of-4-planets) and [absorbed starlight in AGNI](../Validation/atmos_clim/agni.md#absorbed-starlight-at-the-top-of-the-column).

## Atmospheric escape: ZEPHYRUS

The escape module computes atmospheric mass loss rates driven by the stellar XUV flux.

**[ZEPHYRUS](https://github.com/FormingWorlds/ZEPHYRUS)** (Python) has two schemes, chosen with `escape.zephyrus.scheme`.

The default, `dispatcher`, decides the escape regime of each state and returns a rate for each element. It reads the atmosphere column of the last converged climate solve and chooses among boil-off of a weakly bound envelope, a hydrodynamic wind (energy-limited, recombination-limited, or photon-limited), hydrostatic Jeans escape from the exobase, and Roche-lobe overflow through the inner Lagrange point. A diffusion closure then splits the bulk rate over the elements, so light elements escape faster than heavy ones. ZEPHYRUS weighs argon and neon as $^{36}$Ar and $^{20}$Ne, the isotopes its diffusion coefficients are published for, while PROTEUS uses the standard atomic weights, so PROTEUS converts at the interface. Under Jeans escape it keeps the number of atoms of each element (11% more argon mass, 0.9% more neon mass), and for a wind it keeps the bulk mass rate, which an energy or photon budget sets, and converts only the split between the elements. The argon escape itself is still computed for $^{36}$Ar. The ZEPHYRUS documentation describes each regime and its criteria. PROTEUS records the regime, the Knudsen number at the sonic point, the exobase temperature and both escape temperatures, the ionisation fraction at the exobase, the efficiency of the energy-limited wind (the fitted value under `efficiency_mode = "caldiroli"`), the wind temperature, and the source of the atmosphere column in the helpfile (columns `esc_regime` to `esc_profile_source`, `esc_efficiency`, and `esc_T_wind`). The flags the dispatcher raises, such as `hydrostatic_lower_limit`, are stored as bits of `esc_flags`, and `proteus.escape.dispatcher.decode_flags` turns a value back into their names. The atmospheric reservoir is then debited element by element (`escape.reservoir = "pxuv"`). Once the mantle has solidified, no outgassing step re-forms the gases, so each gas loses its share of the escaping elements directly. Oxygen, hydrogen, nitrogen, and sulfur left behind form O$_2$, H$_2$, N$_2$, and S$_2$. Carbon left without a partner gas condenses as graphite (`C_kg_condensed`). Rock vapour keeps its mass, so the step cap and the escaping shares then count only the elements the gases can lose.

The `el` scheme is energy-limited escape alone: a bulk rate from the XUV flux, planet mass, and XUV absorption radius at `escape.zephyrus.Pxuv`, distributed across the elements in proportion to their abundance in the reservoir (unfractionated escape). Configs that must reproduce earlier results, such as the CHILI intercomparison cases, set it explicitly. The lid seal (`outgas.lid_seal`) requires it, because a held step scales the atmosphere uniformly.

Both schemes can apply the tidal reduction of the escape barrier for close-in planets (`escape.zephyrus.tidal`, on by default under the dispatcher).

The dispatcher places its XUV wind base near a nanobar for hydrogen, so the default top of the climate column is $10^{-10}$ bar (`atmos_clim.p_top`). With 50 levels, the radius of the photosphere that the escape rates use agrees within 0.3% with 30 and 80 levels on an H$_2$O and CO$_2$ atmosphere. Conductive heat transport in AGNI (`atmos_clim.agni.conduction`, on by default) improves the stability of the temperature of the optically thin upper atmosphere, above about $10^{-4}$ bar. That temperature still depends on the number of levels, so the hydrostatic branch starts its thermosphere from the mean temperature of the top three pressure decades (`escape.zephyrus.T_anchor_decades`). A hot hydrogen envelope can be too weakly bound for a hydrostatic column to exist at all. Its photospheric radius then grows with the number of levels, and so does the boil-off rate, while the boil-off verdict holds.

### Does a fast loss have enough energy?

ZEPHYRUS sets no energy limit on boil-off and on the loss through the inner Lagrange point. These 2 rates follow from the gas alone and can ask for more power than there is. The helpfile column `esc_energy_ratio` gives the power that the loss needs over the power at hand. It changes no rate.

**Above 1 the loss is too fast, so its duration is not a result.** The run logs 1 warning, at the first such step. For example, a planet of 0.77 Earth masses that boils off at 2.6 × 10$^{14}$ kg s$^{-1}$ needs 2.7 times the power at hand. A ratio below 1 does not prove that the rate is possible, because part of the power at hand radiates away.

$$
\frac{\dot M \left[ \dfrac{G M}{r_\mathrm{H}} \left( \dfrac{1}{x} + \dfrac{x^2}{2} - \dfrac{3}{2} \right) + \dfrac{c_s^2}{2} - \displaystyle\int_{T_\mathrm{out}}^{T_\mathrm{surf}} c_p \, \mathrm{d}T \right]}{\pi r_\mathrm{H}^2 F_\mathrm{ins} + 4 \pi R_\mathrm{int}^2 F_\mathrm{int}} , \qquad x = \min \left( \frac{R_\mathrm{int}}{r_\mathrm{H}}, 1 \right)
$$

$\dot M$ is the escape rate (kg s$^{-1}$), and the bracket is the energy that 1 kg of gas needs (J kg$^{-1}$):

- **Lift.** The gas rises from the surface, at the radius $R_\mathrm{int}$, to the Hill radius $r_\mathrm{H}$ (m) of a planet of mass $M$ (kg). $G$ is the gravitational constant. The pull of the star helps, as in Erkaev et al. (2007)[^cite-erkaev2007].
- **Speed.** It reaches its sound speed $c_s$ (m s$^{-1}$).
- **Heat.** It cools from the surface temperature $T_\mathrm{surf}$ to the outflow temperature $T_\mathrm{out}$ (K) and gives off heat. Gas that warms takes up heat, so the need grows. The integral follows the column up to the point where the gas first reaches $T_\mathrm{out}$. If no level reaches it, the integral goes on from the nearest temperature on the way, at a level or at the surface. $c_p$ is its heat capacity (J kg$^{-1}$ K$^{-1}$). AGNI gives $c_p$ of each level. Without it (JANUS, the isothermal stand-in column, a snapshot without a usable $c_p$) the gas has the constant value of a diatomic gas, $\tfrac{7}{2} k / m$, with the Boltzmann constant $k$ and the mean particle mass $m$. Heat of condensation is not counted.

The power at hand is all starlight $F_\mathrm{ins}$ on a disc of the Hill radius, plus the interior heat flux $F_\mathrm{int}$ (W m$^{-2}$) through the surface. An interior that takes up heat counts as 0. The equation is for a circular orbit. On an eccentric orbit the lift takes $r_\mathrm{H}$ at the closest approach, where it is smallest. The starlight on the disc keeps the value of a circular orbit with the same semi-major axis, because $r_\mathrm{H}$ grows with the distance as the flux falls. $F_\mathrm{ins}$ is the mean flux of the orbit, so with the eccentricity $e$ it takes the factor $\sqrt{1 - e^2} / (1 - e)^2$. PROTEUS updates $F_\mathrm{ins}$ at the interval `params.dt.starinst`. The atmosphere and the ratio use the value of the last update, so the ratio is less exact while the orbit moves between 2 updates.

The ratio is 0 without escape, for every rate with an energy limit of its own, for hydrostatic escape, and where the heat pays for the lift and the speed. It takes the rate before the limit on the loss of 1 step.

**Where this is checked.** [The power that a fast loss needs follows from the first law](../Validation/escape/energy.md#the-power-that-a-fast-loss-needs-follows-from-the-first-law).

Config section: `[escape]`. Reference: [Escape and outgassing configuration](../Reference/config/escape_outgas.md).

## Volatile outgassing: CALLIOPE, atmodeller

The outgassing module computes the thermodynamic equilibrium partitioning of volatiles between the atmosphere, silicate melt, and solid mantle.

**[CALLIOPE](https://proteus-framework.org/CALLIOPE/)** (Python) solves for the equilibrium partial pressures and dissolved volatile concentrations given the mantle temperature, melt fraction, and total element inventories for H, C, N, S, and O, as in Bower et al. (2019)[^cite-bower2019]. It uses parameterised solubility laws and an oxygen fugacity (fO$_2$) buffer to compute the redox state, as in Nicholls et al. (2024)[^cite-nicholls2024]. The offset from the iron-wüstite (IW) buffer follows the available oxygen by default. This oxygen changes when sulfur and nitrogen dissolve in the melt or leave it ([Oxygen from sulfur and nitrogen in the melt](melt_oxygen.md)). By default it keeps all H$_2$ in the gas; `outgas.calliope.solubility_H2` can [dissolve H$_2$ in the melt](h2_melt.md). CALLIOPE handles the full set of major volcanic gases (H$_2$O, CO$_2$, H$_2$, CO, N$_2$, SO$_2$, S$_2$, CH$_4$).

**[atmodeller](https://github.com/ExPlanetology/atmodeller)** (Python/JAX) is an alternative outgassing module with a more detailed thermochemical treatment, described by Bower et al. (2025)[^cite-bower2025]. atmodeller provides an independent cross-check on CALLIOPE for the same volatile partitioning problem. PROTEUS does not install this upstream project: it installs the [FormingWorlds fork](https://github.com/FormingWorlds/atmodeller) of it as the package `fwl-atmodeller`, which keeps the import name `atmodeller`.

Config section: `[outgas]`. Reference: [Escape and outgassing configuration](../Reference/config/escape_outgas.md).

For the order of the volatile steps in each iteration, the species-to-element split, the H$_2$ binodal, rock vapour and the trapping of volatiles in the freezing mantle, see [Outgassing, rock vapour and volatile trapping](outgas.md).

### Real gases in atmodeller

Each gas is ideal unless `outgas.atmodeller.eos_<species>` names a real-gas equation of state for it. Over a molten mantle the choice acts mainly through the melt: a real-gas fugacity above the partial pressure puts more of the gas into the melt.

Example: an H budget alone over a molten mantle (dry interior of 1 Earth mass, core mass fraction 0.325, 2500 K, IW+2, default solubility laws), with the `*_zhang09` keys of Zhang & Duan (2009)[^cite-zhangduan2009] for H$_2$O, H$_2$ and O$_2$:

| H budget (kg) | Ideal-gas surface pressure | Above the real-gas value |
|---|---|---|
| $10^{22}$ | about 1 kbar | 4 % |
| $5\times10^{22}$ | about 16 kbar | 53 % |

For H$_2$O, CO$_2$, CH$_4$, CO, H$_2$ and O$_2$, atmodeller treats the gas of a `*_zhang09` key as ideal below the pressures of its data in Zhang & Duan (2009) Table 5 and holds its compressibility factor fixed above them (20 bar to 7 kbar for H$_2$). For the other gases the `*_zhang09` key has no such pressure limits. No key is limited in temperature, so each is also used above the temperatures of its data (2573 K for H$_2$O, 423 K for H$_2$, 1000 K for O$_2$).

**Where this is checked.** The slow test `tests/outgas/test_slow_atmodeller_solve.py::test_the_ideal_gas_surface_pressure_against_zhang09_is_the_documented_one` holds the 2 percentages of the table, 4 % and 53 %.

### Solubility laws and solver attempts in atmodeller

Each dissolved gas follows the solubility law that `outgas.atmodeller.solubility_<species>` names. With `outgas.module = "atmodeller"`, the config refuses a key that atmodeller does not have for that species. Each solve can take up to `outgas.atmodeller.solver_multistart` attempts: the solver perturbs a failed start and tries again. When no attempt converges, the run stops with an error, and the solver's start guess does not go into the helpfile.

### The planet mass behind the surface gravity in atmodeller

Which mass sets the surface gravity of atmodeller, and so its surface pressure? The surface pressure is the weight of the atmosphere, so it scales with the gravity. atmodeller computes the gravity from the mass below the surface. The wrapper passes 2 values:

- the interior mass without its dissolved volatiles, `M_int - M_dissolved_target`, where `M_dissolved_target` is the dissolved volatile mass that `M_int` holds from the last structure solve, less the [oxygen from the silicate](melt_oxygen.md) (0 with a dry mantle);
- the core mass `M_core`.

atmodeller then adds the volatiles that dissolve in its own solve. The atmosphere and the condensates are not in this mass. With a dry mantle the melt mass of atmodeller, `(M_int - M_core) * Phi_global` with `Phi_global` the melt fraction, is the melt mass of CALLIOPE.

When trapping is on (`outgas.trap_mode` `'front'` or `'layers'`), the volatiles that trapping buries in the solid mantle are not in this mass either. The gravity is then too low by a relative amount of about the trapped mass divided by `M_int` (the known limit of [Surface pressure is the weight of the atmosphere](../Validation/outgas/atmodeller.md#surface-pressure-is-the-weight-of-the-atmosphere)).

**Where this is checked.** [Surface pressure is the weight of the atmosphere](../Validation/outgas/atmodeller.md#surface-pressure-is-the-weight-of-the-atmosphere) checks the gravity mass. The slow test `tests/outgas/test_slow_atmodeller_solve.py::test_the_melt_background_of_atmodeller_is_the_melt_mass_of_calliope` holds the 2 melt masses equal to relative 1e-12.

### The gravity that the other modules read

The other modules use the surface gravity of the structure, not the atmodeller gravity. The outgassing step divides it by the [mass factor](gas_mass.md) to turn gas mass into pressure, except with atmodeller.

The surface gravity of the structure is $g = G M_\mathrm{int}/R_\mathrm{int}^2$, with $G$ the gravitational constant, $M_\mathrm{int}$ (`M_int`) the interior mass and $R_\mathrm{int}$ (`R_int`) the interior radius. CALLIOPE, VULCAN, LavAtmos and others read the column `gravity`; AGNI and JANUS take `M_int` and `R_int` and also read the column. The escape step reads `M_planet` instead.

The column `gravity` follows `M_int` and `R_int` on every step: after a structure solve, and after each interior step. That step sets `M_int` to mantle plus core mass; on a solved dummy structure it sets `M_int` to the [structure mass](dummy_modules.md#when-the-planet-mass-moves-after-the-init-stage) `M_int_struct`. The coupling loop stops a run in which the column differs by more than a relative $10^{-9}$ (see [Surface gravity follows the interior mass](coupling_loop.md#surface-gravity-follows-the-interior-mass)). The configuration rejects `interior_struct.zalmoxis.global_miscibility = true`.

With a dry mantle `M_int` holds no dissolved volatiles, so the atmodeller gravity is higher by the dissolved mass divided by `M_int`. With a wet mantle the difference is the change of the dissolved mass since the last structure solve.

The table is for an H budget alone over a molten mantle, with:

- a dry interior of $5.97\times10^{24}$ kg and `R_int` of $6.371\times10^{6}$ m;
- a core mass fraction of 0.325 and a melt fraction of 1;
- 2500 K and IW+2, with the default solubility laws.

| H budget (kg) | Dissolved mass (kg) | Atmodeller gravity above `gravity` |
|---|---|---|
| $1.6\times10^{20}$ | $1.4\times10^{21}$ | 0.023 % |
| $10^{22}$ | $8.0\times10^{22}$ | 1.3 % |
| $5\times10^{22}$ | $3.4\times10^{23}$ | 5.8 % |

A climate module that takes `P_surf` from atmodeller and `gravity` from the helpfile row thus puts up to this fraction more gas in its column than atmodeller put in the atmosphere.

**Where this is checked.** No test holds the table. Its 3 states are the dry states with a melt fraction of 1 in the case [Surface pressure is the weight of the atmosphere](../Validation/outgas/atmodeller.md#surface-pressure-is-the-weight-of-the-atmosphere). `tests/interior_energetics/test_wrapper.py::test_gravity_follows_the_interior_mass_that_run_interior_writes` holds `gravity` equal to $G M_\mathrm{int}/R_\mathrm{int}^2$ after the interior step changes `M_int`, and `tests/interior_struct/test_zalmoxis.py::test_zalmoxis_solver_writes_the_gravity_of_its_mass_and_radius` after a structure solve.

### The gravity with dissolved volatiles

Which gravity is consistent when the mantle holds dissolved volatiles? That of the wet structure (`interior_struct.zalmoxis.dry_mantle = false`), which solves the mass and the radius together with the dissolved mass inside `M_int`. Its `gravity` is the wet gravity; that of the default dry structure is the dry gravity. The atmodeller gravity is the dry gravity raised by the dissolved mass over `M_int`.

#### Why the dry gravity is too high

At the surface the gravity is $G$ times all the mass below $R_\mathrm{int}$, divided by $R_\mathrm{int}^2$ (the shell theorem). The dissolved volatiles are part of that mass, but they also make the mantle larger. For a dissolved mass $\delta M$ of density $\rho_d$ in an interior of mass $M$ and mean density $\rho_m$, the wet values differ from the dry values, to first order and at the same atmosphere mass, by

$$\frac{\delta g}{g} = \frac{\delta M}{M}\left(1 - \frac{2\rho_m}{3\rho_d}\right), \qquad \frac{\delta P}{P} = \frac{\delta M}{M}\left(1 - \frac{4\rho_m}{3\rho_d}\right).$$

The 1 is the added mass and the other term the larger radius. The pressure $P = m_\mathrm{atm}\,g/(4\pi R_\mathrm{int}^2)$ holds the radius twice, in the gravity and in the area, so its error is larger. Dissolved water has a density of about 1600 to 1800 kg m$^{-3}$ over the mantle, against a mean density of 4000 to 5700 kg m$^{-3}$ for the interior. Both brackets are then negative: the dry gravity is too high. For small shares and the 2 planets of the [validation page](../Validation/interior_struct/dissolved_volatiles.md), the gravity is too high by 0.7 and 1.1 times the dissolved share $\delta M/M$, and the surface pressure by 2.4 and 3.2 times. To add the dissolved mass at the dry radius, as atmodeller does with a dry structure, makes both errors larger by 1 share: 3.4 and 4.2 times for its surface pressure.

#### How large the error is

The table compares the wet and the dry structure for an H budget alone (`input/all_options.toml` with `H_mode = "kg"` and no C, N or S), at the initial state of the run: a melt fraction of 1, a magma temperature of 3906 K, IW+2 and CALLIOPE. The solves used Zalmoxis 26.12.10 and the PALEOS tables [v1.3.0](https://doi.org/10.5281/zenodo.22776069). The previous table uses other states (2500 K, a dry interior of $5.97\times10^{24}$ kg).

| H budget (kg) | Dissolved mass over the dry `M_int` | Wet radius above the dry radius | Wet gravity below the dry gravity | Wet gravity below the atmodeller gravity |
|---|---|---|---|---|
| $1.6\times10^{20}$ | 0.024 % | 0.021 % | 0.017 % | 0.041 % |
| $10^{22}$ | 1.3 % | 1.1 % | 0.92 % | 2.2 % |
| $5\times10^{22}$ | 4.9 % | 4.0 % | 3.1 % | 7.6 % |

For a large H budget with CALLIOPE, use `dry_mantle = false`; the limits below apply. With a dry structure, a run logs a warning once when the dissolved volatiles are more than 0.4 % of `M_int`; a resumed run can log it again. The volatiles under a sealed lid count as well. At this share the surface pressure is about 1 % too high for the 2 planets, or about 1.5 % with atmodeller.

**Known limits.**

- The wet radius comes from the volume-additive mixing of Zalmoxis. No test compares this radius with data or another code.
- The dummy and SPIDER structures have no wet option.
- In a time step the structure solve runs before the outgassing, so the dissolved masses that it reads belong to the melt fraction of the previous row. When no rock melts, the mass fraction of a volatile in the melt is its dissolved mass divided by the mantle mass times the larger of the previous and the present melt fraction. A melt that shrinks thus keeps its mass fraction for that solve. A melt that grows also takes the volatiles of the rock that melts, in proportion to its mass, and the solid that is left keeps its mass fraction. The trapping step that follows releases the volatiles from the burial history of the solid, so its release can be larger or smaller. [The dissolved mass in the structure](#the-dissolved-mass-in-the-structure) explains how the structure solve uses these fractions.
- With `params.stop.solid.freeze_volatiles = true` the mantle keeps its volatiles once `Phi_global` is at or below `phi_crit`, and the structure solve holds all of them. As the melt freezes on, its mass fraction rises above the solubility, up to the limit of 0.95. The solid takes what the melt has no room for, and all of it in a mantle without melt.
- With `outgas.trap_mode = "layers"` the outgassing dissolves volatiles into the magma ocean only, and the structure solve spreads that mass over all the melt.
- With the Zalmoxis structure, `dry_mantle = false` needs a `mantle_eos` of 1 component, and it must be MgSiO$_3$. With another component, such as `PALEOS:H2O` or `Analytic:MgFeSiO3`, or with a mixture (a `+` in `mantle_eos`), the configuration does not load.
- With CALLIOPE only the dissolved H2O goes into the mantle density, with the PALEOS H2O table (see the note "The wet mantle carries dissolved water only" in the [interior configuration reference](../Reference/config/interior.md)). Dissolved H2 counts at silicate density there ([Hydrogen dissolved in the melt](h2_melt.md)). That note adds that atmodeller with the wet structure is not verified for wet-path conservation.
- `dry_mantle = false` cannot be combined with `outgas.lid_seal.enabled = true`.

**Where this is checked.** [The surface gravity with dissolved volatiles](../Validation/interior_struct/dissolved_volatiles.md) checks the 2 formulas and compares 2 sources for the density of dissolved water. No test holds the table.

### The dissolved mass in the structure

Does a wet structure hold the volatile mass that the outgassing put into the mantle?

Yes, an accepted wet structure holds it to within 1 % of the mass of each species that counts in the mantle density (with CALLIOPE only water). To reach this, PROTEUS takes the mass fractions of the melt and of the solid from the solved structure itself.

The booked mass of a species is its mass that the outgassing put into the mantle. A phase is the melt or the solid. The target of a phase is its booked mass, unless a phase is full or absent ([limits](#limits-of-the-dissolved-mass-in-the-structure)). PROTEUS checks the mass that the melt holds, the mass that the solid holds, and their sum. Each must match its target within 1 % of the booked mass of the species. Water makes the mantle less dense, so the radius, the gravity and the surface pressure of a wet planet follow from the mass that the structure holds.

With a wet mantle (`interior_struct.zalmoxis.dry_mantle = false`), Zalmoxis gives the mantle at each radius the volatile mass fraction

$$w = \phi\,w_\mathrm{l} + (1 - \phi)\,w_\mathrm{s},$$

where $w_\mathrm{l}$ and $w_\mathrm{s}$ are the mass fractions in the melt and in the solid, the same at all radii. $\phi$ is the melt fraction at this radius, from the local temperature and pressure and the melting curves of Zalmoxis. The integral over the mantle is the mass that the structure holds:

$$M_\mathrm{held} = M_\mathrm{mantle}\,\left[\Phi\,w_\mathrm{l} + (1 - \Phi)\,w_\mathrm{s}\right],$$

with the mantle mass $M_\mathrm{mantle}$ in kg and the melt share $\Phi$, the mean of $\phi$ over the mantle mass.

### How PROTEUS sets the mass fractions

$\Phi$ is not known before the solve, and it is not the `Phi_global` of the output row. The interior module has its own equation of state, and at a giant impact also another mantle mass. With the mass fractions of the row, a mantle that grew by 50 % at the same melt share would hold 50 % too much water. PROTEUS therefore sets the mass fractions from the structure itself:

1. The booked masses $M_\mathrm{l}$ and $M_\mathrm{s}$ (kg) are the volatile masses of melt and solid. They come from the last outgassing solve, moved to the melt fraction of the present step. The structure solve runs before the outgassing of this step, so they can differ from those in the output row.
    - A melt that shrinks keeps its mass fraction, so its booked mass shrinks with it. The outgassing of the step takes the rest.
    - Rock that melts in the step gives the melt its volatiles in proportion to its mass.
    - Once `params.stop.solid.freeze_volatiles` has stopped the outgassing, nothing takes the rest, and the booked masses are the full masses.
2. PROTEUS estimates $\Phi$ from the temperature that it hands to the solve, the pressures of the last structure and the melting curves. It takes `Phi_global` instead when it has no temperature input, or no earlier structure whose levels are complete and whose gravity changes with the radius. For this estimate, $M_\mathrm{mantle}$ is the target interior mass minus the target core mass.
3. The mass fractions are $w_\mathrm{l} = M_\mathrm{l}/(\Phi M_\mathrm{mantle})$ and $w_\mathrm{s} = M_\mathrm{s}/((1 - \Phi) M_\mathrm{mantle})$. Where a phase is full or absent, the target of each phase takes the place of its booked mass.
4. After the solve, PROTEUS takes $\Phi$ and $M_\mathrm{mantle}$ from the solved mantle. It computes the mass of each species that the melt holds and that the solid holds. If one of these masses, or their sum, is off its target by more than 1 % of the booked mass, PROTEUS solves the structure again with this $\Phi$ and $M_\mathrm{mantle}$.

### The melt share of a thin melt layer

How does PROTEUS find the melt share, also when the melt is a thin layer?

It takes the mean of $\phi$ over the mass on a fine grid inside each cell, and makes this grid finer where the melt begins and ends. The structure is stored at levels that lie tens of kilometres apart, and a cell is the space between 2 levels. Late in the crystallization the melt can be a layer as thin as 1 cell or thinner. At its base the melt fraction can fall from 1 to 0 within a few kilometres. The melt fractions at the levels do not show where the layer ends.

PROTEUS takes this mean after every wet solve (step 4 above). Before the first solve (step 2 above) it takes it only with a temperature input and an earlier structure. A repeated solve takes the $\Phi$ of the solve before it.

In a test with a melting front of 2 km at 12 depths, the melt share is within 0.2 % of a separate integration ([validation](../Validation/interior_struct/held_volatiles.md#the-melt-share-of-a-thin-melting-front-is-that-of-a-separate-integration)).

### How PROTEUS builds the fine grid

The first grid has 16 equal steps in each cell, and also the radii at which the temperature profile has its values. On this grid PROTEUS computes, in this order:

1. **Temperature.** It comes from the profile that Zalmoxis uses in the solve. If PROTEUS gave the solve no temperature, the levels of the solved structure give it after the solve.
2. **Melt fraction and density.** The melting curves give $\phi$. The equation of state of the solve gives the density $\rho$ (kg m$^{-3}$) with the dissolved volatiles. Before the solve, the melt and the solid have the mass fractions of the output row.
3. **Mass and pressure.** The sums of $\mathrm{d}m/\mathrm{d}r = 4\pi r^2\rho$ and $\mathrm{d}P/\mathrm{d}m = -Gm/(4\pi r^4)$ give the enclosed mass $m$ (kg) and the pressure $P$ (Pa) at each radius $r$ (m). $G$ is the gravitational constant. In each cell both are scaled, so that the levels keep the mass and the pressure of the solved structure. A cell with light melt above dense solid is then counted correctly.
4. **Melt share and its error.** The melt share is the mean of $\phi$ over the mass. It is wrong where $\phi$ or $\rho$ bends inside a step. PROTEUS estimates this error in each step from the change of the slope between neighbouring steps.

PROTEUS then halves the steps with too large an error and computes this list again, with the pressure of the last grid. The small steps thus lie where the melt begins and ends. PROTEUS stops when 2 numbers are small enough: the estimated error, and the change of the melt share between the last 2 grids. Each must be at most 0.1 % of the share of the smaller phase, the melt or the solid. A phase with a share below $10^{-9}$ counts as $10^{-9}$ here, as it cannot hold a mass that matters.

### Limits of the dissolved mass in the structure

- **Full or absent phase.** A phase holds at most 0.95 of its mass as volatiles. What does not fit, or belongs to a phase that the structure does not have, goes to the other phase. The log gives a warning when this moves more than 1 % of the booked volatiles. The solve ends with an error when both phases together have too little room.
- **Number of solves.** The solve ends with an error when a held mass is still more than 1 % off after 3 new solves. At a structure update PROTEUS then keeps the previous structure.
- **Concentration.** PROTEUS keeps the booked mass, not the mass fraction. In a structure with twice the melt of the interior module, the mass fraction in the melt is half the solubility value.
- **Resolution.** Between 2 radii of the temperature profile the temperature is linear in the radius, so these radii set the thinnest melt layer that PROTEUS can resolve. Melt that touches no point of the first grid stays unseen. With cells of 54 km, a step hides at most $6\times10^{-6}$ of the mantle mass when `interior_struct.zalmoxis.mushy_zone_factor` is 0.8, and at most $3\times10^{-5}$ when it is 0.95. The most melt is hidden near 2.55 GPa, where the PALEOS liquidus changes its slope inside a step. These 2 numbers hold for a mantle of uniform density on planets of 0.3 to 10 Earth masses.
- **Fine grid.** The solve ends with an error when a temperature on the [fine grid](#how-proteus-builds-the-fine-grid) is not a finite number, or when 60 grids, or fewer when the next one needs more than 100,000 radii, do not reach the 0.1 %. The second case can occur when the liquidus is less than about 100 K above the solidus (`interior_struct.zalmoxis.mushy_zone_factor` close to 1). The light melt then changes the pressure, and the pressure changes where the mantle melts, from one grid to the next.
- **Density of a light volatile.** The check counts mass fractions, not density. Where a volatile has the low density of a gas, Zalmoxis gives it a small weight in the density of the mixture. The density at those radii then belongs to less volatile mass than the check counts.

**Where this is checked.** [The dissolved water of a wet structure](../Validation/interior_struct/held_volatiles.md) on the Validation tab.

### Noble gases with very small amounts

What happens to a noble gas with too little mass for atmodeller to solve? A noble gas with at most 1000 mol stays out of the solve (`NOBLE_MOL_FLOOR` in `outgas/atmodeller.py`). This is 4 kg of He or 131 kg of Xe. Such a gas is called a rest. Its whole mass goes into the atmosphere, so escape can still remove it.

The floor exists because atmodeller 2.1.1 does not solve small amounts of a noble gas well. One probe of He at 2500 K, IW+2 and $10^{22}$ kg of H, with core mass fractions 0.325 and 0.55, gave:

- no convergence on 10 mol (core mass fraction 0.325) and on 3 mol (0.55);
- at 10 to 30 mol, a He partial pressure 6 to 62 % below the value proportional to the amount, scaled from the pressure at 999 mol;
- from 100 mol up, a pressure proportional to the amount, within a relative $2\times10^{-4}$.

When a solve runs, the partial pressure of a rest is its weight per surface area: its mass times the surface gravity of the solve, divided by the surface area of the solve. This pressure adds to the surface pressure, and the solved gases keep the partial pressures of the solve. When no solve runs, a rest goes into the atmosphere at a partial pressure of 0 bar. The surface pressure is then 0, and the volatile and noble mixing ratios and `atm_kg_per_mol` keep the values that the row held before the atmodeller call.

**Where this is checked.** `tests/outgas/test_atmodeller_empty_constraints.py::test_a_noble_rest_without_a_solve_is_booked_in_the_atmosphere_at_zero_bar` holds the case without a solve. No test holds the probe values.

### The mixing ratio of a noble gas outside the solve

How does a noble gas that stays out of the solve (a rest, defined above) change the mixing ratios? The mixing ratio of a rest, its partial pressure over the surface pressure, is its share of the mass, not of the moles. The mixing ratio of a solved gas is its mole fraction in the solve times the mass share of the solved gases, so it is not its mole fraction in the whole atmosphere either.

**Known limit.** AGNI, JANUS and the escape step read a mixing ratio as a mole fraction. The mean molar mass `atm_kg_per_mol` (total mass over total moles) then differs from the weighted mean molar mass, the sum over the gases of the mixing ratio times the molar mass. A rest holds at most 1000 mol, so the difference matters only when the whole atmosphere holds of the order of $10^4$ mol or less, on an Earth-mass planet a surface pressure of the order of $10^{-16}$ bar. Both solves have 3 kg of He, a dry interior of $5.97\times10^{24}$ kg, `R_int` of $6.371\times10^{6}$ m, a core mass fraction of 0.55, a melt fraction of 1, the default solubility laws and a fixed $f_{\rm O_2}$ (`planet.fO2_source = "user_constant"`):

- state 1: no budget but the He, 1200 K and IW, with O$_2$ the only solved gas, at $6\times10^{-17}$ bar;
- state 2: budgets of $1.6\times10^{20}$ kg of H, $10^{20}$ kg of C, $4\times10^{18}$ kg of N and $3\times10^{20}$ kg of S, 2500 K and IW+2, at 77 bar.

| State | He mixing ratio | He mole fraction | Weighted mean molar mass | `atm_kg_per_mol` |
|---|---|---|---|---|
| 1 | 0.0093 | 0.070 | 0.0317 kg/mol | 0.0300 kg/mol |
| 2 | $7.5\times10^{-21}$ | $8.1\times10^{-20}$ | 0.04311 kg/mol | 0.04311 kg/mol |

In state 1 the O$_2$ mixing ratio is 0.991 against an O$_2$ mole fraction of 0.930.

**Where this is checked.** `tests/outgas/test_atmodeller_solve.py::test_a_noble_rest_beside_a_thin_atmosphere_adds_its_weight_and_the_vmrs_sum_to_one` holds the pressure, the mixing ratios and the mean molar mass of a rest when a solve runs. No test holds the table.

### When only oxygen is left

When no H, C, N or S inventory is above the [mass threshold](outgas.md#terms-used-on-this-page) and no noble gas is above 1000 mol, only oxygen is left. What atmodeller does then depends on `planet.fO2_source`:

- `"user_constant"`: it solves for a pure O$_2$ atmosphere at the IW buffer plus the configured offset;
- `"from_mantle_redox"`: it solves for a pure O$_2$ atmosphere at the IW buffer plus the offset of the melt redox state;
- `"from_O_budget"` (the [default](fo2_start.md)): the result depends on the oxygen in the [mass that the solve sees](outgas.md#what-escape-does-to-the-element-totals):
    - above the mass threshold: the O budget constrains a pure O$_2$ solve ([Start at a buffer offset and keep the oxygen](fo2_start.md));
    - at or below the mass threshold: atmodeller treats oxygen like H, C, N and S and leaves it out. It skips the solve and writes an empty atmosphere that keeps the last mixing ratios, as after desiccation. This holds in every stage of the run.

Under `"user_constant"` and `"from_mantle_redox"` CALLIOPE also keeps a pure O$_2$ atmosphere in this case. It has the same fO$_2$ as atmodeller, except under `"user_constant"` below 1000 K ([The iron-wüstite buffer of both modules](#the-iron-wustite-buffer-of-both-modules)).

The [status 19](../Reference/output.md#status-codes) stop does not apply in this case: it applies only while H, C, N or S is above the mass threshold ([When escape drains the oxygen budget](outgas.md#when-escape-drains-the-oxygen-budget)).

### When only noble gases are left

What is the atmosphere when escape has taken H, C, N, S and O but noble gases remain? With atmodeller under `planet.fO2_source = "from_O_budget"`, no solve runs when H, C, N, S and O are all at or below the mass threshold. If at least 1 noble gas is above 1000 mol, all the noble gases together are then the atmosphere; if none is, the surface pressure is 0. The surface pressure is their weight over the surface:

$$P_\mathrm{surf} = \frac{g \sum_i m_i}{4\pi R_\mathrm{int}^2},$$

with the total mass $m_i$ \[kg\] of each noble gas, the surface gravity $g$ \[m s$^{-2}$\] and the interior radius $R_\mathrm{int}$ \[m\]. A rest of H, C, N, S or O, for example from trapping, is [booked in the melt](outgas.md#where-an-element-below-the-mass-threshold-is-booked). The mixing ratios are the mole fractions. The IW offset and the O residual have no value in this state: the helpfile holds 0 in `fO2_shift_IW_derived`, `O_res` and `outgas_called`.

This neglects the noble gas that the melt dissolves, so the pressure is too high over a molten mantle. With the solubility of Jambon et al. (1986)[^cite-jambon1986], a fully molten planet of 1 Earth mass keeps 7 % of its He in the melt. A frozen mantle has no such error. In the initialisation stage the same state is an error, because the oxygen law has no oxygen to start from.

**Where this is checked.** `tests/outgas/test_atmodeller_empty_constraints.py::test_noble_gases_left_alone_are_the_atmosphere` holds the pressure, the mixing ratios and the mean molar mass.

### The iron-wüstite buffer of both modules

The iron-wüstite (IW) buffer is the fO$_2$ at which iron metal and FeO are in equilibrium. It is evaluated at 1 bar and at the magma temperature `T_magma`, raised to `outgas.T_floor` where it is lower. An offset from the buffer is given in dex: a difference of 1 dex is a factor of 10 in fO$_2$.

CALLIOPE uses the buffer of Hirschmann (2021)[^cite-hirschmann2021], calibrated from 1000 K to 3000 K, at every temperature. The atmodeller wrapper calls the same CALLIOPE function, `OxygenFugacity(IW_BUFFER)`. `IW_BUFFER` is `"sastre27"`, the name of a CALLIOPE buffer that gives the value of this fit at 1 bar. The wrapper adds the offset and passes the result to atmodeller as a fixed O$_2$ activity. So the two modules use one buffer:

- at every temperature under `"from_mantle_redox"`;
- from 1000 K up under `"user_constant"`.

Under `"user_constant"` below 1000 K, the wrapper passes atmodeller's own buffer at 1 bar plus the offset. Below 1000 K atmodeller's buffer is its `IronWustiteBufferHirschmann08` form, which rests on the Fe-FeO data of O'Neill & Pownceby (1993)[^cite-oneillpownceby1993] from 833 K to 1184 K. That buffer lies below CALLIOPE's by 0.019 dex at 999 K, 0.18 dex at 700 K (the default `outgas.T_floor`) and 0.505 dex at 500 K. Below 1000 K the same offset thus gives a lower fO$_2$ with atmodeller than with CALLIOPE, and the passed fO$_2$ steps up by 0.019 dex as the temperature rises through 1000 K.

The output column `fO2_shift_IW_derived` is the offset of the solved fO$_2$ from CALLIOPE's buffer under every `planet.fO2_source`. Below 1000 K under `"user_constant"` it therefore differs from the configured offset: 1.949 at 900 K for an offset of 2 ([One IW buffer for CALLIOPE and atmodeller](../Validation/outgas/atmodeller.md#one-iw-buffer-for-calliope-and-atmodeller)). It is NaN when atmodeller skips the solve under `"from_O_budget"`.

### Change from atmodeller 1.0.2

In the 8 states of [Change from atmodeller 1.0.2](../Validation/outgas/atmodeller.md#change-from-atmodeller-102) (an Earth-mass planet, 3000 K, IW+2), the 6 states with the default solubility laws differ from atmodeller 1.0.2 by less than 1 % in every partial pressure and dissolved mass. In the 2 states with an S$_2$ law that has a sulfate part (`S2_basalt_boulliung23`), the S$_2$ partial pressure falls by up to 8 %; that page gives the cause. In these 2 states H$_2$S and SO$_2$ fell by 1.3 to about 4 % in one measurement; the test of that case does not assert these 2 values.

### Warnings outside the calibrated range

Outside the calibrated range, PROTEUS logs a warning once per run: at the first outgassing step above 3000 K and at the first below 1000 K, with either module. The input configurations start above 3000 K, so the warning on the hot side is expected in most runs. With atmodeller under `"user_constant"`, the warning on the cold side says what rests on an extrapolated buffer:

- from 833 K to 1000 K, only `fO2_shift_IW_derived`, which is relative to CALLIOPE's buffer;
- below 833 K, also the fO$_2$ of the solve, because the data of atmodeller's own buffer start at 833 K.

### Warning when oxygen leaves a dry mantle

PROTEUS also warns when the oxygen that the outgassing derives from the fO$_2$ rises by more than 0.1 % of the mantle mass while the structure is solved again during the run. That oxygen leaves the mantle at the next structure solve. The warning needs all of these:

- `planet.fO2_source = "user_constant"` or `"from_mantle_redox"`;
- CALLIOPE or atmodeller as the outgassing module;
- the Zalmoxis structure with `interior_struct.zalmoxis.dry_mantle = true`.

A wet mantle is not covered by this check.

### Rock vapour: LavAtmos

**[LavAtmos](https://github.com/FormingWorlds/LavAtmos)** (Python) is an optional addition, enabled with `outgas.vapourise = true`, that computes the thermodynamic vapourisation equilibrium of the surface melt, as in van Buchem et al. (2023)[^cite-vanbuchem2023], and adds the resulting rock-vapour species to the volatile outgassing, as in van Buchem et al. (2025)[^cite-vanbuchem2025]. Vapourisation is a distinct process from outgassing. It uses the FastChem equilibrium chemistry solver and requires [ThermoEngineLite](https://github.com/FormingWorlds/ThermoEngineLite) for melt thermodynamics. 

### Volatile outgassing and rock vapourisation are combined

With `outgas.vapourise = true` the following steps run sequentially, at each PROTEUS iteration:

- The volatile outgassing backend runs first on its own
- The vapourisation step then re-equilibrates the volatile atmosphere **together with** the rock vapour
- Returns one combined composition

```text
 reset rock-vapour species and rock element reservoirs; M_vaps = 0
                          |
                          v
 [1] run_outgassing  (CALLIOPE / atmodeller / dummy)
     volatile equilibrium at the fO2 given by planet.fO2_source
     -> <gas>_bar, <gas>_vmr, <gas>_kg_*, atm_kg_per_mol
     -> P_surf = volatile total ;  P_vol = P_surf ;  P_vap = 0
     -> M_atm  = sum over gases of <gas>_kg_atm
     -> fO2_shift_IW_derived                       (volatile redox column)
                          |
          Phi_global < params.stop.solid.phi_crit ? ---- yes ---> stop here
                          | no                                   (no vapour)
                          v
 [2] run_vapourisation  (LavAtmos + FastChem)
     input  = melt at T = max(T_magma, outgas.lavatmos.T_min),
              P_volatile = P_vol from [1],
              element number fractions of: 
              (H, C, N, S, O + noble gases, from <e>_kg_atm),
              fO2 initial guess = 10 ** fO2_vapourise_derived (previous step)
     output = FastChem boa_chem: total pressure Pbar, mean mass mu,
              mixing ratios of ALL species
                          |
                          v
 [3] combine, in this order:
     P_vap  = max(Pbar - P_vol_from_[1], 0)        rock-vapour part
     P_surf = Pbar                                 combined total
     P_vol  = P_surf - P_vap                       volatile part (identity holds)
     M_atm  = Pbar * 4*pi*R_int^2 / gravity        hydrostatic column
     atm_kg_per_mol = mu                           combined MMW
     per gas:      <gas>_bar    = vmr * Pbar
                   <gas>_kg_atm = vmr * M_atm * W_gas / mu
                   <gas>_kg_total = 0 for rock-vapour species (kept in M_vaps),
                                    else atm + liquid + solid
     per element:  <e>_kg_atm = frac_e * M_atm * W_e / mmw_elements
                   O_kg_atm stays at the volatile-step
                   value and the vapour-derived excess goes to O_vapourised_kg
                   rock-forming elements accumulate into M_vaps
     fO2_vapourise_derived          = log10( vmr_O2 * (P_vol + P_vap) )
                                      absolute, log10 bar
     fO2_vapourise_shift_IW_derived = fO2_vapourise_derived - reference(T_magma)
                                      relative to the selected reference, dex
```

Some notable consequences of step 3:

- **Pressures add, compositions do not.** `P_surf = P_vol + P_vap`, with `P_vap` defined as the excess of the combined FastChem total. The per-gas and per-element amounts are taken from the combined equilibrium, not summed across the two steps since adding them would count the volatile inventory twice.

- **The vapourisation step reports its redox state twice**, as an absolute value and as an offset. The two must not be used interchangeably:

    | Column | Meaning | Units |
    |---|---|---|
    | `fO2_vapourise_derived` | **Absolute** fO2 of the combined atmosphere: the FastChem O$_2$ mixing ratio times the total pressure `P_vol + P_vap`. Zero means 1 bar of O$_2$. | log$_{10}$ bar |
    | `fO2_vapourise_shift_IW_derived` | **Offset** given by `fO2_vapourise_derived - reference(T_magma)`. The setting `outgas.lavatmos.fO2_buffer_model` selects the reference. The default, `"oneill"`, uses the liquid FeO reference in Table 6 of O'Neill & Eggins (2002)[^cite-oneill2002]. Zero means that the oxygen fugacity equals the reference value. The offset can change with temperature even at fixed absolute fO2. | dex |

    The absolute value is fed back to LavAtmos as the fO2 initial guess for the next iteration's LavAtmos call.

- **The vapourisation fO2 is separate from the volatile-chemistry fO2.**  `fO2_shift_IW_derived` is the redox buffer offset obtained from the volatile step (e.g. CALLIOPE or atmodeller rather than by LavAtmos). It is not expected
  to equal `fO2_vapourise_shift_IW_derived` since the two come from different solvers.

### Whole-planet mass is not conserved when vapourisation is enabled

- **Rock vapour is added to the atmosphere without being removed from the interior.** The vapourised rock mass is accumulated into `M_vaps` and enters `M_atm`, but no matching mass is subtracted from the interior: `M_int`, `M_mantle`.
- **Rock-vapour elements dilute the escape outflow but are not depleted by it.**  Rock-forming elements take part in the unfractionated escape partitioning and reduce the escape rate available to H/C/N/O/S. This applies when `escape.reservoir = "outgas"`, where the partitioning weights are atmospheric masses. Under `escape.reservoir = "pxuv"` the dispatcher sets each element's rate, and a solidified mantle keeps the rock-vapour gases at their masses. With `escape.reservoir = "bulk"` the rock-forming whole-planet totals are reset to zero on every outgassing step, so they carry no weight and do not dilute the outflow.

`utils.coupler.assert_mass_conservation` therefore checks two things separately. `M_atm <= M_planet` is enforced under `outgas.vapourise = false`. `M_vol_atm` equals the sum of the per-species atmospheric masses; rock vapour is excluded from `M_vol_atm` by definition.

## Tidal evolution: Obliqua, Lovepy

**[Obliqua](https://proteus-framework.org/Obliqua)** (Julia) computes the multi-phase tidal response of the planet. The tidal love-numbers of the planet is computed from its interior structure and rheology using various viscoelastic rheological models. Tidal heating power is distributed radially across the mantle and fed back into the interior energy equation. The model is valid for arbitrary eccentricity and spin-orbit misalignment, as it models arbitrary tidal degrees and modes.

**[Lovepy](https://github.com/nichollsh/LovePy)** (Julia) computes the solid-only tidal response of the planet using a Maxwell rheology. Tidal heating power is distributed radially across the mantle and fed back into the interior energy equation. It assumes spin-orbit synchronisation and a small eccentricity, as only the dominant degree-2 tidal modes are considered.

## Orbital evolution: PROTEUS (internal)

**[Orbital evolution](https://github.com/FormingWorlds/PROTEUS/tree/main/src/proteus/orbit)** (Python) computes the time evolution of the independent orbital parameters (semi-major axis, eccentricity, spin, apsidal precession) under the influence of tidal dissipation in both the primary and the perturbing body. The model combines spin-orbit dynamics with eccentricity evolution, based on a vectorial approach expressed in Hansen coefficients. The model allows for angular momentum draining through the evection resonance, but conserves it in all other cases.

Config section: `[orbit]`. Reference: [Star and orbit configuration](../Reference/config/star_orbit.md). For the full set of star-planet and planet-satellite models (sp0d/sp1d/parameterized/ps0d/ps1d/ps1d_evec), the evection resonance, and the satellite Love-number lookup workflow, see [Orbital dynamics and tides](orbit.md).

## Accretion: Morrigan

The accretion module supplies the giant impacts a planet experiences after the disk disperses, and PROTEUS applies each one to the planet it is evolving.

**[Morrigan](https://proteus-framework.org/Morrigan/)** (Python) follows a system of planetary embryos through the secular eccentricity oscillations, orbit crossings, scatterings, ejections and giant impacts by which they accrete, until the system settles into a Hill-stable configuration. It implements the semi-analytical Monte Carlo model of Kimura et al. (2025)[^cite-kimura2025], which predicts when a system goes unstable and resolves each instability with prescriptions calibrated against N-body simulations, rather than integrating the orbits. That makes one system cheap enough to run inside a coupled framework, at the cost of any single history being a statistical realisation rather than a trajectory: ensemble statistics are the meaningful comparison. PROTEUS follows one survivor of that system, chosen by the configured selector, and takes its impact history.

Each impact is applied at the timestep it falls in. The impactor's rock grows the planet and the interior structure is re-solved at the new mass, so radius, gravity and the core-mantle split follow the growth. The impactor's volatiles are delivered while the same collision fraction strips the target's atmosphere and the impactor's own, so a small impactor striking a heavily-clothed planet can leave it lighter than before. The impact also re-melts part of the mantle, set by `accretion.remelt` (see [how much of the mantle an impact melts](#how-much-of-the-mantle-an-impact-melts)). The orbit takes the collision's change in semi-major axis and eccentricity, clamped to a bound orbit.

Two further implementations take an impact history rather than derive one. `timeline` replays a table of impacts from a file, which reproduces a published history or drives PROTEUS from one computed elsewhere. `dummy` builds a history from scaling laws: the planet approaches an asymptotic mass exponentially, impacts are evenly spaced in time, and each delivers the mass the law accretes over its interval, so the increments decay and the largest impact is the first. With no accretion module selected the impact list is empty and the planet's mass is set by its initial condition alone.

Config section: `[accretion]`. Reference: [Accretion configuration](../Reference/config/accretion.md).

### How much of the mantle an impact melts

How much of the mantle does a giant impact melt, and where in the mantle does the melt go?

Each impact melts a fraction $f$ of the mantle mass, the melt mass fraction.
The melt fills the mantle from the surface down.
The Aragog interior solver divides the mantle into cells, thin spherical shells.
The outermost cells that hold this mass rise to the run's temperature-mode initial condition, and the deeper mantle keeps its state before the impact.

The setting `accretion.remelt` sets $f$:

- `full` gives $f = 1$: the whole mantle rises.
- `computed`, the default with Morrigan, takes the $f$ that Morrigan reports for each merger, or an `f_melt` column of a timeline file.
- Without a setting, a run with Morrigan uses `computed` and every other run `full`.
- An $f$ that is not a finite number from 0 to 1 is an error, also in an `f_melt` column.

The mantle mass here is the structural mass of the mantle before the impact.
Parts of the mantle that are already hotter than the initial condition keep their state.

For example, take a mantle of uniform density between the core-mantle boundary at $r_c$ = 3500 km and the surface at $R$ = 6400 km, and $f = 0.3$.
The melt front $r_f$ then follows from the mass of the outer shell, $r_f = (R^3 - f (R^3 - r_c^3))^{1/3}$:

$r_f^3 = 2.62144 \times 10^{11} - 0.3 \times (2.62144 \times 10^{11} - 4.2875 \times 10^{10}) = 1.963633 \times 10^{11}$ km$^3$, so $r_f$ = 5812 km.

The melt front lies 588 km below the surface.
A fill linear in radius would put it at $R - f (R - r_c)$ = 5530 km, 870 km deep and 282 km too deep, because the outer cells hold more mass per unit radius.

The cell at the melt front holds only the share $w$ of the melt, its weight, and takes the mass-weighted mean entropy of its melted and unmelted parts.
Its entropy therefore moves the share $w$ of the way from its entropy before the impact to the entropy of the initial condition; that distance is its jump (see the [terms of the re-melt validation page](../Validation/interior_energetics/remelt.md#what-this-page-checks)).

The rule has no memory of earlier melt.
Each impact fills its share from the surface down, also where the cells are already at the initial condition.
So two impacts of $f = 0.3$ in one step melt 0.3 of the mantle plus up to a quarter of the cell at the melt front, since the second impact moves that cell the share $w$ again.
For example, in a mantle of 4 equal cells the first impact melts the top cell in full and the next cell by $w = 0.2$.
The second impact melts the same share again, so that cell then holds $1 - 0.8^2 = 0.36$ of its jump instead of 0.2.
The extra share is $w (1 - w)$, at most 1/4 at $w = 0.5$.

The dummy interior carries one mantle temperature.
At each impact it moves that temperature the share $f$ of the way to the initial temperature, so its impacts compound.
The boundary interior and SPIDER cannot apply an impact, so an accretion run with either is refused when the configuration is loaded.

The tutorial [Giant impacts with a partial re-melt](../Tutorials/giant_impact_remelt.md) runs a full and a partial re-melt and reads their impact rows.

**Where this is checked.** [Partial giant-impact re-melt](../Validation/interior_energetics/remelt.md) on the Validation tab.

### The structure of the planet after an impact

Which radius and core pressure does the planet have right after a giant impact?

Hot rock and hot iron are less dense than cold ones, so the structure must have the temperature of the interior solver.
With Zalmoxis and Aragog, PROTEUS therefore solves the structure again after the re-melt:

1. PROTEUS adds the rock of the impactor and solves the structure at the new mass. The melted share is not applied yet: with `planet.temperature_mode = "liquidus_super"` this solve takes a fully molten mantle and the core temperature from before the impact. With the other modes it takes the initial temperature profile of the mode (isothermal, linear or adiabatic), and not the temperature of the interior.
2. The re-melt raises the outermost cells that hold the share $f$ of the mantle mass.
3. The interior moves to the new structure, as at every [structure update](#structure-interior-coupling): each share of the mantle mass keeps its entropy (of the mantle volume with `mass_coordinates = false`, see the limits below), and the temperature follows from this entropy at the new, higher pressure. The core takes the temperature of the core-mantle boundary, with `core_bc = "core_module"` only when the boundary is hotter.
4. PROTEUS solves the structure at the temperature of the interior and repeats step 3.
5. Step 4 repeats until the temperatures that the solve used are within 0.5 % of those of the interior, at the top of the core and in the mantle (the relative difference in each cell without its sign, as a mean over the mantle mass).

The output row of the impact holds the state at the end.
For example, 0.5 Earth masses of rock hit a planet of 1 Earth mass after 6000 yr, and the solve of step 1 gives a radius of 7578 km.
With $f = 0.3$ the planet has 7556 km after 1 new solve, because the mantle below the melted cells is cooler than the first solve assumed.
With $f = 1$ it has 7592 km after 1 new solve, because the core is about 1230 K hotter than before the impact.

Limits:

- **Number of solves.** The run stops with an error when a new solve fails, or when the temperatures still differ by more than 0.5 % after 3 new solves. The last structure then belongs to a planet with another temperature. The status is `Error (Interior model)`, as for every error of the structure or the interior solver during an impact; a missing data file gives `Error (generic case, or configuration issue)`.
- **Mesh in radius.** With `interior_energetics.aragog.mass_coordinates = false`, Aragog carries the entropy to a new structure by the share of the mantle volume and not of its mass, at each structure update. The melted share of the new planet is then not exactly $f$.
- **Surface pressure.** The solves take the surface pressure from before the impact, because outgassing comes later in the time step.
- **Other modules.** The dummy structure takes no temperature profile, so it needs no new solve. SPIDER and the boundary interior cannot apply an impact.

The functions are on the reference page [`impact_structure`](../Reference/api/interior_energetics_impact_structure.md).

**Where this is checked.** [Structure of the planet after a giant impact](../Validation/interior_energetics/impact_structure.md) on the Validation tab.

## Synthetic observations: petitRADTRANS

**[petitRADTRANS](https://petitradtrans.readthedocs.io/)** (Python) is a radiative transfer code for computing exoplanet transmission and emission spectra. PROTEUS uses petitRADTRANS as a forward model to synthesise what an observer would measure given the simulated atmospheric state.

For each active composition source PROTEUS runs two calculations:

- **Transit depth**: wavelength-dependent $(R_\mathrm{transit}/R_\star)^2$ in ppm, computed from the atmospheric scale height via `Radtrans.calculate_transit_radii`.
- **Eclipse depth**: wavelength-dependent thermal emission contrast $(F_\mathrm{planet}/F_\star)$ in ppm, computed via `Radtrans.calculate_flux`.

After computing the full-atmosphere baseline spectrum, PROTEUS can optionally
repeat the calculation once per included line species with that species
removed. This leave-one-out procedure quantifies the spectral contribution of
each gas and produces additional columns in the output CSV files.

The active source set is configured by `observe.source` (`all`, `outgas`,
`profile`, `offchem`). Leave-one-out spectra are controlled by
`observe.remove_one_gas`.
Whether transit, eclipse, or both products are generated is controlled by
`observe.spectrum_type`.

The atmosphere profile is interpolated onto a 100-point log-spaced pressure grid before being passed to petitRADTRANS, and temperature is clipped to the valid table range \[100.5 K, 3999.5 K\].

Before constructing the `Radtrans` object, PROTEUS moves the species with the
broadest opacity wavelength coverage to the front of the line-species list.

Config section: `[observe]`. Reference: [Observations configuration](../Reference/config/observe.md).

## Dummy modules

Every module slot has a **dummy** implementation for testing, debugging, and
hierarchical modelling. Dummy modules replace the full physics with minimal
parameterisations that capture qualitative behaviour at negligible
computational cost. They require no external solvers, no compiled code, and
no reference data, making them suitable for verifying the coupling
architecture and for quick parameter exploration.

| Module | Dummy behaviour |
|--------|----------------|
| Structure | Noack & Lasbleis (2020)[^cite-noack2020] analytical scaling laws for interior radius, density, and gravity as a function of planet mass and iron content |
| Interior energetics | Heat-capacity integrator with prescribed solidus/liquidus; cooling driven by atmospheric flux |
| Atmosphere climate | Grey-body model: $F_\mathrm{OLR} = \sigma [T_\mathrm{surf}(1-\gamma)]^4$. Optionally a fixed-flux mode |
| Atmosphere chemistry | Parameterised vertical profiles with cold trap and approximate photolysis products |
| Star | Fixed effective temperature and luminosity; Planck-function spectrum at a user-specified $T_\mathrm{eff}$ |
| Escape | Constant bulk mass loss rate (user-specified kg/s), distributed proportionally across elements |
| Outgassing | Melt-fraction-dependent volatile partitioning with fixed stoichiometry, no equilibrium chemistry |
| Orbit & Tides | Fixed semi-major axis and eccentricity; configurable parameterised tidal heating |
| Accretion | Exponential approach to an asymptotic mass, delivered as evenly spaced impacts; Noack & Lasbleis (2020)[^cite-noack2020] radii and momentum-conserving mergers |


The [Quick start tutorial](../Tutorials/quick_start_dummy.md) runs PROTEUS with
every physics module set to dummy. Accretion is left out of that configuration,
so the planet keeps the mass its initial condition gives it; add an
`[accretion]` section with `module = "dummy"` to let it grow.

---

## Structure-interior coupling

The structure and interior modules serve complementary roles.
The *interior* module (SPIDER or Aragog) evolves the mantle temperature and melt fraction in time, while the *structure* module (Zalmoxis) solves for the hydrostatic equilibrium of the planet given a temperature profile and equation of state.

When `interior_struct.module = 'zalmoxis'` and `interior_struct.zalmoxis.update_interval > 0`, PROTEUS can dynamically recompute the planetary structure during a simulation.
Structure updates are governed by a hybrid trigger that combines physics-based criteria with timing constraints:

- **Floor** (`update_min_interval`): minimum time between updates, preventing excessive recomputation during rapid cooling. Every trigger below waits for it, the recovery included. Only mesh convergence skips it: the extra re-solves, spaced by `mesh_convergence_interval`, that follow an update whose mesh shift was limited to `mesh_max_shift`.
- **Ceiling** (`update_interval`): the time since the last structure update after which PROTEUS starts a new update. Each re-solve in the time loop restarts this count, also a failed one or one whose radius increase PROTEUS rejects; a failed one-time baseline solve at the start of the time loop does not. On resume the count continues from the last update before the stop, which the helpfile row stores (`struct_ref_time`). PROTEUS checks it once per time step, so in a run with no failed or rejected re-solve the gap between 2 updates can exceed the ceiling by up to 1 time step.
- **Temperature trigger** (`update_dtmagma_frac`): fires when the relative change in mantle surface temperature since the last update exceeds the threshold.
- **Melt fraction trigger** (`update_dphi_abs`): fires when the absolute change in global melt fraction since the last update exceeds the threshold.
- **Recovery** (`update_stale_ceiling`): a failed re-solve keeps the previous structure, which is then called stale (see [Steps with a failed solve](coupling_loop.md#steps-with-a-failed-solve)). If no other trigger fires, a new re-solve starts once this time has passed since the last re-solve attempt; the other triggers can start one sooner, after the floor. On resume the last attempt before the stop counts, as the helpfile row stores it. It has an effect only when `update_stale_ceiling` is smaller than `update_interval`, because the ceiling re-solves first otherwise. It does nothing while no re-solve has failed.

Setting `update_interval = 0` disables dynamic updates entirely; the structure is computed only at initialisation.

## The core temperature in the structure solve

Which temperature does Zalmoxis give the core when it solves the structure? The core follows an adiabat through the core-mantle boundary (CMB) temperature. A hotter core is less dense, so this temperature sets part of the core radius and the central pressure.

PROTEUS gives every Zalmoxis solve that has a mantle temperature profile a core temperature table: pressure and temperature pairs on a core adiabat. The mantle keeps the temperature profile of the interior module. The table follows one of 2 cores:

- The live core: the Aragog core with `interior_energetics.aragog.core_bc = "core_module"`, at its own core temperature.
- A Gaussian core: a core density profile fitted to the core mass, core radius, central pressure and CMB pressure of the last structure. In the default mode its constant expansion coefficient and heat capacity come from `interior_energetics.aragog.core_module.alpha` and `.c_p`; PROTEUS reads these 2 values for every `core_bc` and also with SPIDER.

| Solve | Core | Temperature of the adiabat at the CMB |
|---|---|---|
| Structure update, Aragog with `core_bc = "core_module"` | live core | the live core temperature |
| Structure update, any other `core_bc`, or SPIDER | Gaussian core | `T_cmb` of the last output row |
| Start of the run | Gaussian core | the deepest mantle temperature |
| Mass added by a giant impact | Gaussian core | `T_cmb` at the end of the time step, before the re-melt |
| New solve after the re-melt of an impact | Gaussian core | `T_cmb` of the row after the re-melt, at the CMB pressure of the grown planet |

When the last output row has no positive `T_cmb`, the 2 solves that read it, a structure update with the Gaussian core and the solve that adds the mass of an impactor, take the deepest mantle temperature. When the previous structure cannot be sampled, the start-up solve and the solve that adds the mass of an impactor without a positive `T_cmb` get no core table.

The solves at the start of the run and the solve that adds the mass of an impactor have a mantle temperature profile, and so a core table, only with `planet.temperature_mode = "liquidus_super"` and an interior module other than SPIDER.

Zalmoxis reads the table at the pressure of each core node. Past the ends of the table it extrapolates linearly from the end interval.

The [structure comparison with PALEOS v2](../Validation/interior_struct/core_temperature.md#the-core-table-gives-the-structure-of-2-independent-paths) uses the first structure update of a 1 Earth-mass planet at 102 yr. With the core table the core radius is 0.80 % larger and the central pressure is 4.6 % lower than with an isothermal core at the temperature of the deepest mantle node.

### How pressure sets the core temperature

How does the core temperature rise with pressure? The core follows an adiabat, so it is hotter at the centre than at the CMB. The setting `interior_energetics.aragog.core_module.adiabat_mode` selects 1 of 2 laws.

The default `"exact"` uses a constant expansion coefficient $\alpha$ and heat capacity $c_p$. It integrates $d\ln T/dr=-\alpha g/c_p$ over the radius $r$, with the gravity $g$. In liquid iron $\alpha$ falls with pressure, and `"power_law"` follows that change.

With `"power_law"` the temperature $T$ at pressure $P$ follows from the CMB temperature $T_\mathrm{cmb}$ and the CMB pressure $P_\mathrm{cmb}$:

$$
T=T_\mathrm{cmb}\left(\frac{P+P_h}{P_\mathrm{cmb}+P_h}\right)^{n_\infty}.
$$

Pressures are in Pa and temperatures in K. The exponent at high pressure is $n_\infty$, set by the key `adiabat_exponent`. The pressure shift is $P_h$, set by the key `adiabat_pressure_shift`. The local exponent $d\ln T/d\ln P = n_\infty P/(P+P_h)$ approaches $n_\infty$ at high pressure and is half of it at $P=P_h$.

The defaults $n_\infty = 0.37$ and $P_h = 21$ GPa are a [fit of Aragog](https://proteus-framework.org/aragog/Validation/core_adiabat.html) to the pure liquid iron of Li et al. (2022)[^cite-li2022] over 15 to 2000 GPa, with an error of at most 0.0093 in the local exponent. They take no account of light elements. For a CMB at 133.3 GPa and a centre at 367.6 GPa, the centre is 1.4074 times as hot as the CMB.

The core table of a Zalmoxis structure solve follows the selected law with every `core_bc` and interior module. The Aragog core energy budget follows it only with `core_bc = "core_module"`.

- An exponent that is not finite or not above 0 stops config load.
- A negative or nonfinite shift stops config load. A zero shift gives a constant exponent. The key is in Pa: with `"power_law"` a shift of 21 loads without an error, so write `2.1e10` for 21 GPa.
- With `"exact"`, an exponent or a shift that differs from its default stops config load, because that law reads neither. A grid over both modes therefore cannot also set another exponent or shift.
- Outside 15 to 2000 GPa the law extrapolates, without a warning.
- The fit is for liquid iron. PROTEUS also uses the law where the core is solid, for example in an inner core.

[At a structure update](../How-to/usage_core_evolution.md#at-a-structure-update) the Aragog core keeps its total entropy. With `"power_law"`, $T_\mathrm{cmb}/(P_\mathrm{cmb}+P_h)^{n_\infty}$ of a liquid core then stays constant.

The [interior reference](../Reference/config/interior.md#core-evolution-interior_energeticsaragogcore_module) lists the keys, and the [tutorial](../Tutorials/core_table.md#the-pressure-law-for-pure-iron) shows a run.

**Where this is checked.** [The core table follows the pressure law](../Validation/interior_struct/core_temperature.md#the-core-table-follows-the-pressure-law) and [liquid core temperature after a pressure change](../Validation/interior_struct/core_temperature.md#liquid-core-temperature-after-a-pressure-change).

### When the core table stops a solve or a run, and when it is ignored

- A solve stops when a core node lies past the table by more than 0.1 of the table pressure range. It also stops when the Zalmoxis result lacks one of its 2 core table outputs, `core_T_used` and `core_T_max_excess`. What PROTEUS does next depends on the solve:
    - At a structure update with a core node past the table, PROTEUS fits a new core table to the structure of the stopped solve and solves once more. This happens for example after an impact that melts a small part of a cooled mantle, because the structure before the update has a fully molten mantle and so a much lower pressure in the core. When the update still has no structure, PROTEUS keeps the previous one. The run stops after 8 failed structure updates in a row, and at once when the solve after the re-melt of an impact fails.
    - At the start of the run, and when it adds the mass of an impactor, Zalmoxis solves the structure twice: first with its own temperature guess and no core table, then on the mantle temperature profile with the core table. When the second solve stops, PROTEUS keeps a structure solved without the core table: the first solve or, in the start-up loop that iterates the structure with the outgassing, a new solve on the temperature guess.
- The run stops when PROTEUS cannot build the core table, for example when the Gaussian core cannot be fitted to the last structure. PROTEUS builds the table before the solve, so this error keeps no earlier structure.
- The run stops when a core temperature of an accepted solve differs from the table temperature at the node pressure by more than a relative 1e-9, or is not finite, not positive or rises outward.
- A core equation of state (EOS) that does not depend on temperature ignores the table; `struct_core_T_used` is then 0.

### Limits of the core temperature table

- **Heat content at an update.** With a `core_bc` other than `"core_module"`, the table takes the `T_cmb` of the row before the update. The update then changes the core heat content. With `core_bc = "energy_balance"`, `step_dE_struct_core_J` books that change (`step_dE_impact_core_J` at the update after a giant impact); with the other modes no output column books it.
- **Constant expansion coefficient.** With the default `adiabat_mode = "exact"`, the core adiabat assumes that the thermal expansion coefficient (`interior_energetics.aragog.core_module.alpha`) and specific heat capacity (`.c_p`) are constant.
- **No tabulated isentrope.** An isentrope is the curve of temperature against pressure at constant entropy. With the default `core_eos` the structure solve takes the core density from the PALEOS iron table of Attia et al. (2026)[^cite-attia2026]. Neither the structure solve nor the core energy budget takes the core temperature from the liquid isentrope of that table. In [2 examples](../Validation/interior_struct/core_temperature.md#what-the-table-does-not-include), the temperature at the centre differs from that isentrope by 7 to 19 %.
- **After a giant impact.** The solve that adds the mass of the impactor takes the core temperature before the impact. The new solve after the re-melt takes the core temperature after it (see [the structure of the planet after an impact](#the-structure-of-the-planet-after-an-impact)).

**Where this is checked.** [The core table gives the structure of 2 independent paths](../Validation/interior_struct/core_temperature.md).

**Try it.** [The core temperature of the structure solve](../Tutorials/core_table.md) runs a planet with both `core_bc` settings and reads the core of each structure update.

## Time evolution vs equilibrium

Only the interior and star modules have an explicit notion of time-evolution. All other modules are applied at equilibrium, such that the quantities calculated by these modules are effectively updated instantaneously at each time-step. This assumes that the physical processes handled by these equilibrium modules reach steady-state on time-scales shorter than the physics considered by interior and stellar evolution modules.

## Further reading

- [Coupling loop](coupling_loop.md): how the modules exchange data at each timestep
- [Code architecture](code_architecture.md): source code layout and module patterns
- [Configuration reference](../Reference/config/params.md): all configuration parameters
- [Observations configuration](../Reference/config/observe.md): synthetic spectrum options
- [Tutorials](../Tutorials/quick_start_dummy.md): worked examples from dummy to production
- [Bibliography](../Reference/bibliography.md): published references for PROTEUS and its modules

[^cite-lichtenberg2021]: T. Lichtenberg, D. J. Bower, M. Hammond, R. Boukrouche, P. Sanan, S.-M. Tsai, R. T. Pierrehumbert, *[Vertically Resolved Magma Ocean-Protoatmosphere Evolution: H<sub>2</sub>, H<sub>2</sub>O, CO<sub>2</sub>, CH<sub>4</sub>, CO, O<sub>2</sub>, and N<sub>2</sub> as Primary Absorbers](https://doi.org/10.1029/2020je006711)*, Journal of Geophysical Research: Planets, 126, e2020JE006711, 2021. [SciX](https://scixplorer.org/abs/2021JGRE..12606711L/abstract).

[^cite-hirschmann2021]: M. M. Hirschmann, *[Iron-wüstite revisited: A revised calibration accounting for variable stoichiometry and the effects of pressure](https://doi.org/10.1016/j.gca.2021.08.039)*, Geochimica et Cosmochimica Acta, 313, 74-84, 2021. [SciX](https://scixplorer.org/abs/2021GeCoA.313...74H/abstract).
[^cite-oneillpownceby1993]: H. St. C. O'Neill, M. I. Pownceby, *[Thermodynamic data from redox reactions at high temperatures. I. An experimental and theoretical assessment of the electrochemical method using stabilized zirconia electrolytes, with revised values for the Fe-"FeO", Co-CoO, Ni-NiO and Cu-Cu$_2$O oxygen buffers, and new data for the W-WO$_2$ buffer](https://doi.org/10.1007/BF01046533)*, Contributions to Mineralogy and Petrology, 114, 296-314, 1993. [SciX](https://scixplorer.org/abs/1993CoMP..114..296O/abstract).
[^cite-oneill2002]: H. St. C. O'Neill, S. M. Eggins, *[The effect of melt composition on trace element partitioning: an experimental investigation of the activity coefficients of FeO, NiO, CoO, MoO$_2$ and MoO$_3$ in silicate melts](https://doi.org/10.1016/S0009-2541(01)00414-4)*, Chemical Geology, 186, 151-181, 2002. [SciX](https://scixplorer.org/abs/2002ChGeo.186..151O/abstract).
[^cite-stixrude2014]: L. Stixrude, *[Melting in super-earths](https://doi.org/10.1098/rsta.2013.0076)*, Philosophical Transactions of the Royal Society A: Mathematical, Physical and Engineering Sciences, 372, 20130076, 2014. [SciX](https://scixplorer.org/abs/2014RSPTA.37230076S/abstract).
[^cite-wolf2018]: A. S. Wolf, D. J. Bower, *[An equation of state for high pressure-temperature liquids (RTpress) with application to MgSiO$_3$ melt](https://doi.org/10.1016/j.pepi.2018.02.004)*, Physics of the Earth and Planetary Interiors, 278, 59-74, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..278...59W/abstract).
[^cite-zhangduan2009]: C. Zhang, Z. Duan, *[A model for C-O-H fluid in the Earth's mantle](https://doi.org/10.1016/j.gca.2009.01.021)*, Geochimica et Cosmochimica Acta, 73, 2089-2102, 2009. [SciX](https://scixplorer.org/abs/2009GeCoA..73.2089Z/abstract).

[^cite-bower2018]: D. J. Bower, P. Sanan, A. S. Wolf, *[Numerical solution of a non-linear conservation law applicable to the interior dynamics of partially molten planets](https://doi.org/10.1016/j.pepi.2017.11.004)*, Physics of the Earth and Planetary Interiors, 274, 49-62, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..274...49B/abstract).

[^cite-bower2019]: D. J. Bower, D. Kitzmann, A. S. Wolf, P. Sanan, C. Dorn, A. V. Oza, *[Linking the evolution of terrestrial interiors and an early outgassed atmosphere to astrophysical observations](https://doi.org/10.1051/0004-6361/201935710)*, Astronomy & Astrophysics, 631, A103, 2019. [SciX](https://scixplorer.org/abs/2019A%26A...631A.103B/abstract).

[^cite-bower2025]: D. J. Bower, M. A. Thompson, K. Hakim, M. Tian, P. A. Sossi, *[Diversity of low-mass planet atmospheres in the C-H-O-N-S-Cl system with interior dissolution, nonideality, and condensation: application to TRAPPIST-1e and sub-Neptunes](https://doi.org/10.3847/1538-4357/ae1479)*, The Astrophysical Journal, 995, 59, 2025. [SciX](https://scixplorer.org/abs/2025ApJ...995...59B/abstract).

[^cite-nicholls2024]: H. Nicholls, T. Lichtenberg, D. J. Bower, R. Pierrehumbert, *[Magma Ocean Evolution at Arbitrary Redox State](https://doi.org/10.1029/2024je008576)*, Journal of Geophysical Research: Planets, 129, e2024JE008576, 2024. [SciX](https://scixplorer.org/abs/2024JGRE..12908576N/abstract).

[^cite-vanbuchem2023]: C. P. A. van Buchem, Y. Miguel, M. Zilinskas, W. van Westrenen, *[LavAtmos: An open-source chemical equilibrium vaporization code for lava worlds](https://doi.org/10.1111/maps.13994)*, Meteoritics & Planetary Science, 58, 1149-1161, 2023. [SciX](https://scixplorer.org/abs/2023M%26PS...58.1149V/abstract).

[^cite-vanbuchem2025]: C. P. A. van Buchem, M. Zilinskas, Y. Miguel, W. van Westrenen, *[LavAtmos 2.0: Incorporating volatile species in vaporisation models](https://doi.org/10.1051/0004-6361/202450992)*, Astronomy & Astrophysics, 695, A154, 2025. [SciX](https://scixplorer.org/abs/2025A%26A...695A.154V/abstract).

[^cite-spada2013]: F. Spada, P. Demarque, Y.-C. Kim, A. Sills, *[The radius discrepancy in low-mass stars: Single versus binaries](https://doi.org/10.1088/0004-637x/776/2/87)*, The Astrophysical Journal, 776, 87, 2013. [SciX](https://scixplorer.org/abs/2013ApJ...776...87S/abstract).

[^cite-baraffe2015]: I. Baraffe, D. Homeier, F. Allard, G. Chabrier, *[New evolutionary models for pre-main sequence and main sequence low-mass stars down to the hydrogen-burning limit](https://doi.org/10.1051/0004-6361/201425481)*, Astronomy & Astrophysics, 577, A42, 2015. [SciX](https://scixplorer.org/abs/2015A%26A...577A..42B/abstract).

[^cite-noack2020]: L. Noack, M. Lasbleis, *[Parameterisations of interior properties of rocky planets. An investigation of planets with Earth-like compositions but variable iron content](https://doi.org/10.1051/0004-6361/202037723)*, Astronomy & Astrophysics, 638, A129, 2020. [SciX](https://scixplorer.org/abs/2020A%26A...638A.129N/abstract).

[^cite-kimura2025]: T. Kimura, H. Hoshino, E. Kokubo, Y. Matsumoto, M. Ikoma, *[Semi-analytical Model for the Dynamical Evolution of Planetary Systems via Giant Impacts](https://doi.org/10.3847/1538-4357/ade992)*, The Astrophysical Journal, 989, 109, 2025. [SciX](https://scixplorer.org/abs/2025ApJ...989..109K/abstract).

[^cite-attia2026]: M. Attia, T. Lichtenberg, E. Jungová, M. Sastre, *[PALEOS: Multiphase equations of state and mass-radius relations for exoplanet interiors](https://doi.org/10.1051/0004-6361/202660790)*, Astronomy & Astrophysics, 713, A225, 2026. [SciX](https://scixplorer.org/abs/2026A%26A...713A.225A/abstract).
[^cite-scott2006]: T. Scott, D. L. Kohlstedt, *[The effect of large melt fraction on the deformation behavior of peridotite](https://doi.org/10.1016/j.epsl.2006.04.027)*, Earth and Planetary Science Letters, 246, 177-187, 2006. [SciX](https://scixplorer.org/abs/2006E%26PSL.246..177S/abstract).
[^cite-erkaev2007]: N. V. Erkaev, Yu. N. Kulikov, H. Lammer, F. Selsis, D. Langmayr, G. F. Jaritz, H. K. Biernat, *[Roche lobe effects on the atmospheric loss from “Hot Jupiters”](https://doi.org/10.1051/0004-6361:20066929)*, Astronomy & Astrophysics, 472, 329-334, 2007. [SciX](https://scixplorer.org/abs/2007A%26A...472..329E/abstract).
[^cite-jambon1986]: A. Jambon, H. Weber, O. Braun, *[Solubility of He, Ne, Ar, Kr and Xe in a basalt melt in the range 1250-1600 °C. Geochemical implications](https://doi.org/10.1016/0016-7037(86)90193-6)*, Geochimica et Cosmochimica Acta, 50, 401-408, 1986. [SciX](https://scixplorer.org/abs/1986GeCoA..50..401J/abstract).

[^cite-li2022]: Q. Li, J.-W. Xian, Y. Zhang, T. Sun, L. Vočadlo, *[Thermal properties of liquid iron at conditions of planetary cores](https://doi.org/10.1029/2021JE007015)*, Journal of Geophysical Research: Planets, 127, e2021JE007015, 2022.
[^cite-belonoshko2005]: A. B. Belonoshko, N. V. Skorodumova, A. Rosengren, R. Ahuja, B. Johansson, L. Burakovsky, D. L. Preston, *[High-pressure melting of MgSiO$_3$](https://doi.org/10.1103/PhysRevLett.94.195701)*, Physical Review Letters, 94, 195701, 2005. [SciX](https://scixplorer.org/abs/2005PhRvL..94s5701B/abstract).
[^cite-fei2021]: Y. Fei, C. T. Seagle, J. P. Townsend, C. A. McCoy, A. Boujibar, P. Driscoll, L. Shulenburger, M. D. Furnish, *[Melting and density of MgSiO$_3$ determined by shock compression of bridgmanite to 1254 GPa](https://doi.org/10.1038/s41467-021-21170-y)*, Nature Communications, 12, 876, 2021. [SciX](https://scixplorer.org/abs/2021NatCo..12..876F/abstract).
[^cite-kowalski2004]: P. M. Kowalski, D. Saumon, *[Radiative Transfer in the Refractive Atmospheres of Very Cool White Dwarfs](https://doi.org/10.1086/386280)*, The Astrophysical Journal, 607, 970-981, 2004. [SciX](https://scixplorer.org/abs/2004ApJ...607..970K/abstract).
[^cite-carnahan1969]: N. F. Carnahan, K. E. Starling, *[Equation of State for Nonattracting Rigid Spheres](https://doi.org/10.1063/1.1672048)*, The Journal of Chemical Physics, 51, 635-636, 1969. [SciX](https://scixplorer.org/abs/1969JChPh..51..635C/abstract).
