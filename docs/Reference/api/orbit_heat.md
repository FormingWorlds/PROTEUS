# `proteus.orbit.heat`

The interior solves its step before the orbit advances. This module sets the tidal heat of each interior step from the energy that orbit and spin will lose, and keeps the difference for the next step. It needs `sp1d`, `obliqua`, Aragog or SPIDER, and `interior_energetics.heat_tidal = true`.

- `keep_call_heat` stores the heating profile (W/kg) of a tidal call and the heated mass (kg) of each layer.
- `plan_heat` sets the heating profile for one attempt of the interior solver, with the length of that attempt in yr.
- `settle_heat` updates the heat still owed, `tidal_heat_owed` (J), after the orbit has advanced.

For how this part works, see [Heat of a step of the star orbit](../../Explanations/orbit.md#heat-of-a-step-of-the-star-orbit). For its check, see [Energy balance of a despinning planet](../../Validation/orbit/response.md#energy-balance-of-a-despinning-planet).

::: proteus.orbit.heat
    options:
      show_source: true
      show_root_heading: true
