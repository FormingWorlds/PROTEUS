# `proteus.interior_energetics.surface_flux_law`

These functions give Aragog a heat loss that follows the temperature of its surface during a step, and check the heat that the row books.

- `start_flux_law` sets the flux, its slope and the reference temperature before a step.
- `check_step_heat` compares the booked mean heat loss with the sum over the internal steps of the solver, and stops the run when they differ.

For how this part works, see [Heat loss of the mantle during a step](../../Explanations/surface_heat_loss.md).

::: proteus.interior_energetics.surface_flux_law
    options:
      show_source: true
      show_root_heading: true
