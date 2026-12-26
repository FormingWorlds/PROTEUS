# `proteus.atmos_clim.surface_skin`

These functions give the conductive layer between the magma and the atmosphere its thickness and conductivity, and check that it carries the atmosphere flux.

- `update_surface_skin` writes the 2 values into the output row at each step.
- `convective_layer_thickness` gives the thickness in metres for `surface_d = "convection"`.
- `assert_skin_carries_flux` checks the flux after each converged atmosphere solve.

For how this part works, see [Surface layer of the magma ocean](../../Explanations/surface_layer.md).

::: proteus.atmos_clim.surface_skin
    options:
      show_source: true
      show_root_heading: true
