# `proteus.interior_struct.silicate_fraction`

These functions give the silicate mass fraction of a mantle that holds dissolved volatiles, and check the silicate mass that follows from it.
`zalmoxis_solver` calls both when a structure solve has converged, and then writes the fraction to column 6 of the [structure profile](../output.md#structure-profile).
[The radiogenic heat of a wet mantle](../../Explanations/model.md#the-radiogenic-heat-of-a-wet-mantle) explains why Aragog needs it.

::: proteus.interior_struct.silicate_fraction
    options:
      show_source: true
      show_root_heading: false
      show_root_toc_entry: false
      members_order: source
      filters:
        - "!^_"
