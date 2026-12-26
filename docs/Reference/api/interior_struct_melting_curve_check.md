# `proteus.interior_struct.melting_curve_check`

A run with `interior_struct.zalmoxis.mantle_melting_curve = "equilibrium"` must read this melting curve everywhere. This module checks that, and stops the run when a module or a table has another curve. With the default curve it only checks that Zalmoxis has the default curve too.

PROTEUS calls the check at the start, at a resume, and for each set of pressure-entropy tables that it makes or takes from a store. It checks new tables before they replace older ones.

| What is compared | Pressures \[GPa\] | Largest difference \[K\] |
|---|---|---|
| liquidus and solidus of the structure solve | 5, 25, 60, 135 and 21.6, 21.7, 149, 151 | 0.01 |
| liquidus and solidus of the melt model (`interior_energetics/adiabat.py`, for the `boundary` interior) | the same | 0.01 |
| liquidus of the rheology | the same | 0.01 |
| melt table at the liquidus entropy | the first pressures of the table above 5, 25, 60 and 135 | 5 |

The pressures 21.6, 21.7, 149 and 151 GPa lie on both sides of the 2 joints of the curve. The tables are compared at their own pressures and away from the joints. Between 2 pressures of a table the interpolation adds an error, which is largest at 21.64 GPa, where the slope of the curve changes. It is 3.7 K at 10 Earth masses with the default `lookup_nP`, and a smaller `lookup_nP` can make it larger.

The check does not compare the solidus of the tables, because a resumed run keeps its tables when `mushy_zone_factor` changes.

An error of the check names the place, the pressure and both temperatures.

::: proteus.interior_struct.melting_curve_check
    options:
      show_source: true
      show_root_heading: false
      show_root_toc_entry: false
      members_order: source
      filters:
        - "!^_"
