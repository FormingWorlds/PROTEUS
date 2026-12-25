# `proteus.atmos_clim.gas_shell`

The gas mass of a hydrostatic shell over that of a flat layer, from an AGNI column.

For how this part works, see [Gas mass of an extended atmosphere](../../Explanations/gas_mass.md#how-the-mass-factor-follows-from-a-column).

The integral does not use the gravity and the layer masses that AGNI stores. Those hold the rotation of the planet, and AGNI keeps their gravity above a lower limit where a layer is not bound.

::: proteus.atmos_clim.gas_shell
    options:
      show_source: true
      show_root_heading: true
