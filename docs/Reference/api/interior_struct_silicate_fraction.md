# `proteus.interior_struct.silicate_fraction`

`silicate_mass_fraction` gives the share of each mantle node that is silicate and makes radiogenic heat.
`check_silicate_mass` compares the silicate mass of the whole mantle with the mass budget of the outgassing step.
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
