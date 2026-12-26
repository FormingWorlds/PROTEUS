# `proteus.atmos_clim.surface_skin`

These functions give the conductive layer between the magma and the atmosphere its thickness and conductivity, and check the heat flux through it.

- `update_surface_skin` writes the 2 values into the output row at each step.
- `convective_layer_thickness` gives the thickness in metres for `surface_d = "convection"`.
- `assert_skin_carries_flux` compares the flux through the layer with the flux that the atmosphere solved. PROTEUS calls it after each converged solve of AGNI or the dummy atmosphere with `surface_d = "convection"`.

For how this part works, see [Surface layer of the magma ocean](../../Explanations/surface_layer.md).

::: proteus.atmos_clim.surface_skin
    options:
      show_source: true
      show_root_heading: true
