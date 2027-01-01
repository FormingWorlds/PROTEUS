# `proteus.interior_struct.gas_pressure`

These functions give the Aragog mantle the pressure of the gas between two structure solves, for `interior_struct.zalmoxis.gas_pressure = "follow"`.
They also check that the mantle holds the change of the gas once.
Pressures are in Pa, except `P_surf` in the output row, which is in bar.

For the formula in words, see [the gas between 2 structure solves](../../Explanations/model.md#the-gas-between-2-structure-solves).
For the comparison with real structure solves and a coupled run, see the [validation page](../../Validation/interior_struct/gas_pressure.md).

## Checks and limits

The run stops with an error when a check fails.

- **The surface pressure differs from that of the solve.** Each node and cell must be at the pressure of the formula within 10 mbar, and the top node at the surface pressure within 5 bar. A pressure that would fall below the surface pressure gets the surface pressure.
- **The surface pressure is that of the solve.** Each node and cell must be at the pressure of the structure file within 10 mbar. The pressure in the last row of a file can be lower than the surface pressure.
- **A structure file without the surface pressure of its solve.** The mantle keeps the pressures of the file, which are not compared with the formula, and the log warns once.
- **Tables.** No pressure can lie above the end of an entropy table or of a melting curve. Below the first pressure of the tables (1 bar) a node gets the values at 1 bar, which changes its temperature by about 0.01 K at most for rock below 4500 K.

## Functions

::: proteus.interior_struct.gas_pressure
    options:
      show_source: true
      show_root_heading: false
      show_root_toc_entry: false
      members_order: source
      filters:
        - "!^_"
