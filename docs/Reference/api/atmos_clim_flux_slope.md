# `proteus.atmos_clim.flux_slope`

These functions say how much the net flux of an atmosphere column changes when the magma below it is 1 K hotter.

- `solved_flux_slope` gives the slope of a row after the AGNI solve. The row stores it as `F_atm_slope`.
- `black_body_slope` gives the slope of a surface without gas, in series with the surface layer.
- `first_heat_loss` gives the heat loss at the start of the next step. The time step control reads it.

For how this part works, see [Heat loss of the mantle during a step](../../Explanations/surface_heat_loss.md).

::: proteus.atmos_clim.flux_slope
    options:
      show_source: true
      show_root_heading: true
