# `proteus.interior_struct.held_volatiles`

These functions set the volatile mass fractions of a wet Zalmoxis structure, so that the solved mantle holds the dissolved mass that the output row books.
They also check the solved structure against this mass.
All masses are in kg, pressures in Pa, temperatures in K, and mass fractions and melt shares run from 0 to 1.

For the calculation in words, see [the dissolved mass in the structure](../../Explanations/model.md#the-dissolved-mass-in-the-structure).
For the comparison with the booked mass on real structures, see the [validation page](../../Validation/interior_struct/held_volatiles.md).

::: proteus.interior_struct.held_volatiles
    options:
      show_source: true
      show_root_heading: false
      show_root_toc_entry: false
      members_order: source
      filters:
        - "!^_"
