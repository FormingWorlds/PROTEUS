# `proteus.interior_struct.melting_curve_check`

This module stops a run with `interior_struct.zalmoxis.mantle_melting_curve = "equilibrium"` in which a module or a table reads another melting curve. PROTEUS calls it at the start, at a resume, and for each set of pressure-entropy tables that it makes or takes from a store. With the default curve the check does nothing.

| What is compared | Pressures \[GPa\] | Limit \[K\] |
|---|---|---|
| liquidus and solidus of the structure solve | 5, 25, 60, 135 and 21.6, 21.7, 149, 151 | 0.01 |
| liquidus and solidus of the melt model | the same | 0.01 |
| liquidus of the rheology | the same | 0.01 |
| melt table at the liquidus entropy, solid table at the solidus entropy | 5, 25, 60, 135 | 5 |

The last 4 pressures of the first row lie on both sides of the 2 joints of the curve. The tables are compared away from the joints, because the slope of the curve changes at 21.64 GPa between 2 pressures of a table, which costs up to about 10 K there at 10 Earth masses.

An error of the check names the place, the pressure and both temperatures.

::: proteus.interior_struct.melting_curve_check
    options:
      show_source: true
      show_root_heading: false
      show_root_toc_entry: false
      members_order: source
      filters:
        - "!^_"
