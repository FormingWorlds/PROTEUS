# Stabilising PROTEUS simulations

As new regimes of planetary physics are explored, many research projects push the PROTEUS code to its limits. For science, this is great, but sometimes the code struggles with numerical issues. When a simulation fails to converge, systematic adjustments to numerical
settings, module complexity, or initial conditions usually resolve it. This
page contains some tips to help stabilise your simulations.

!!! tip "Check the logs first"
    The PROTEUS output log identifies which module triggered the failure and
    at which iteration. Look for `ERROR` or `WARNING` lines to narrow down
    where to start before trying anything below.

---

## AGNI fails

Try the following in roughly this order.

**1. Reduce atmospheric grid resolution**

```toml
[atmos_clim]
    num_levels = 50     # or even lower
```

**2. Disable optional physics**

Disable all of these first, then re-enable one at a time to identify the
culprit:

```toml
[atmos_clim]
    cloud_enabled    = false
    aerosols_enabled = false

[atmos_clim.agni]
    latent_heat = false     # disable latent heating
    chemistry   = "none"    # disable atmospheric chemistry
    real_gas    = false     # use ideal gas EOS
```

**3. Relax Newton solver tolerances**

Giving AGNI more room to converge might resolve edge cases:

```toml
[atmos_clim.agni]
    solution_atol = 1.0    # default: 0.5  [W m^-2]
    solution_rtol = 0.1    # default: 3e-3
```

A larger `solution_rtol` lets AGNI accept a profile whose level fluxes are further from the skin flux. With 50 layers, a level flux can differ from the skin flux by up to $0.057\,c_\mathrm{max}$ at 3e-3 and $1.9\,c_\mathrm{max}$ at 0.1, plus $51^{3/4}$ times `solution_atol` (51 is the number of levels, the layers plus 1), which is 19 W m$^{-2}$ at 1.0. Here $c_\mathrm{max}$ is the largest absolute net flux of the 4 deepest levels (see [Atmosphere climate](../Explanations/model.md#atmosphere-climate-agni-janus)). After you relax the tolerances, check the result. With a skin surface and no lid ([Sub-grid lid and the surface skin](../Explanations/lid_coupling.md)), compare `F_atm` in the helpfile with the skin flux $k\,(T_\mathrm{magma} - T_\mathrm{surf})/d$. Take $k$ and $d$ from the helpfile columns `boundary_layer_conductivity` and `boundary_layer_thickness`.

**4. Increase spectral resolution**

More spectral bands give the radiative transfer solver a better-resolved
spectrum to work with, which can improve convergence, at the cost of
longer runtimes:

```toml
[atmos_clim]
    spectral_group = "Proudspire"
    spectral_bands = "256"    # or "2048" for maximum resolution
```

Not every group has every band count; [The spectral file](../Explanations/model.md#the-spectral-file) explains how to choose them.

---

## SPIDER fails 

Reduce the interior grid resolution:

```toml
[interior_energetics]
    num_levels = 50          
```

---

## Tidal Love-number resonances (Obliqua)

If Obliqua's Love-number spectrum (`plot_lovenumber.png`) shows a point
ringed red ("seismic resonance", `Re(k2) > 1.5` or `Im(k2) > 1.0`), or
the orbit/spin state jumps abruptly over one or a few iterations, the
tidal forcing frequency likely crossed one of the interior's own dynamic
normal-mode resonances. These resonances occur at the same time the 
mantle is partially molten, hence to properly resolve them reduce the 
mushy-regime timestep limit: 

```toml
[params.dt]
    mushy_maximum = 1.0e4   # or lower; these resonances only occur while
                            # part of the mantle is molten/mushy, so a
                            # tighter mushy-regime cap gives PROTEUS more
                            # chances to re-sample Obliqua during a crossing
    mushy_upper   = 0.99
```

Alternatively, PROTEUS is able to cap the Love number Obliqua
returns as a safety net. This suppresses divergences that arise at large
timesteps, by limiting the overall tidal response:

```toml
[orbit.obliqua]
    cap_LN = true   # clamp each mode's Re(k2)/Im(k2) to 3x/2x the fluid Love-number limit for its degree n
```


---

## The surface temperature swings from row to row

If `F_atm` and `T_surf` jump up and down from row to row, the time step can be longer than the response time of the surface. [Heat loss of the mantle during a step](../Explanations/surface_heat_loss.md) explains why. There are 2 remedies.

**Let the heat loss follow the magma temperature.** Set:

```toml
[interior_energetics]
    surface_flux_law = "follow"
```

With `"follow"`, the config loads only if all of these hold:

- `interior_energetics.module = "aragog"`
- `interior_energetics.surface_bc_mode = "flux"`
- `interior_energetics.const_properties = false`
- `interior_energetics.aragog.solver_method = "cvode"`
- `interior_energetics.aragog.core_bc = "quasi_steady"`, `"energy_balance"` or `"core_module"`
- `interior_energetics.aragog.lid_mush_base = false`
- `atmos_clim.module = "agni"`, with `surf_state = "skin"`
- `atmos_clim.surface_d`: a number or `"convection"`
- `planet.prevent_warming = false`

The run stops at its first step if Aragog cannot import CVODE (the package `sundials4py`). The [tutorial](../Tutorials/surface_heat_loss_steps.md) runs a planet with `"follow"` and with `"held"`.

**Or shorten the steps.** With the held loss, set `params.dt.maximum`, and set `params.dt.maximum_rel` to 0. Its default of 1 adds the model time to `maximum`, so the steps of an old planet stay long. How short the step must be depends on the layer that responds:

- A thin molten layer on top of a mush answers in about 10 yr. In a coupled run with such a layer, steps of 50 yr still swung and steps of 10 yr did not.
- A planet that gains heat needs even shorter steps. The top cell of the mantle then [no longer mixes with the magma below](../Explanations/surface_heat_loss.md#why-can-the-heat-loss-stay-near-zero-for-a-long-time) and answers alone. A cell of 1 km answers in about 3 yr, and steps of 10 yr swung.

## General tips

**Use the `--deterministic` flag**

If a simulation fails on noise-floor floating-point divergence, for example when you get the message `proteus.interior_energetics.aragog.RetryLadderExhaustedError: Aragog retry ladder exhausted` or with T_core jumping warnings, the `--deterministic` flag enforces stricter numerical reproducibility via JAX and XLA settings:

```console
proteus start -c my_config.toml --deterministic
```

!!! warning "Do not enable by default"
    Only enable the `--deterministic`-flag when a config shows noise-floor divergence; do not enable by default.

**For parameter grids**

Simulations that converge in isolation can fail at the edges of a
parameter grid. If grid runs are failing, first identify which parameter
combination is causing the issue using:

```console
proteus grid-summarise -o output/my_grid/ --status error
```

Then apply the relevant fix from this page to that region of parameter space.

