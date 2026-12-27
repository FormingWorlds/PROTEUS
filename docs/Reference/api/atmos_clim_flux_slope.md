# `proteus.atmos_clim.flux_slope`

These functions say how much the net flux of an atmosphere column changes when the magma below it is 1 K hotter.

- `solved_flux_slope` gives the slope of a row after the AGNI solve. The row stores it as `F_atm_slope`.
- `black_body_slope` gives the slope of a surface without gas, in series with the surface layer.
- `flux_law` gives the slope and the reference temperature of a row, also of a row that was written with the held flux.
- `follows_surface` says if a row holds such a law.
- `line_change` gives the change of the magma temperature in which the line loses a given share of its flux.
- `near_reference` says if the line holds at another magma temperature.
- `first_heat_loss` moves `F_atm` along the slope to the `T_magma` of the row. The top-cell drain cap of the time step reads it.

For how this part works, see [Heat loss of the mantle during a step](../../Explanations/surface_heat_loss.md).

::: proteus.atmos_clim.flux_slope
    options:
      show_source: true
      show_root_heading: true
