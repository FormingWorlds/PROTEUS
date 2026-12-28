# `proteus.interior_struct.gas_pressure`

These functions give the Aragog mantle the pressure of the gas between two structure solves, for `interior_struct.zalmoxis.gas_pressure = "follow"`.
They also check that the mantle holds the change of the gas once.
Pressures are in Pa, except `P_surf` in the output row, which is in bar.

For the formula in words, see [the gas between 2 structure solves](../../Explanations/model.md#the-gas-between-2-structure-solves).
For the comparison with real structure solves and coupled runs, see the [validation page](../../Validation/interior_struct/gas_pressure.md).

::: proteus.interior_struct.gas_pressure
    options:
      show_source: true
      show_root_heading: false
      show_root_toc_entry: false
      members_order: source
      filters:
        - "!^_"
