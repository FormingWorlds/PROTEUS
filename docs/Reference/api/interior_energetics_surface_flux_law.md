# `proteus.interior_energetics.surface_flux_law`

These functions prepare Aragog for a heat loss that follows the magma temperature during a step, and check the result.

- `start_flux_law` gives the solver the slope and the reference temperature of the row, and limits the change of the surface temperature in the step: to 100 K, or to 0.3 of the change that takes the line to zero (at least 5 K). Where the atmosphere heats the mantle at the start of the step, the limit is also the rise that the row keeps (`tmagma_atol` + `tmagma_rtol` $\times\ T_\mathrm{magma}$), divided by 1.05 and at least 5 K. With the held flux, and before the first atmosphere solve, it changes nothing.
- `check_step_heat` computes the mean heat loss of the step a second time, from the internal steps of the solver. When it differs from the booked one, `StepHeatError` stops the run.

For how this part works, see [Heat loss of the mantle during a step](../../Explanations/surface_heat_loss.md).

::: proteus.interior_energetics.surface_flux_law
    options:
      show_source: true
      show_root_heading: true
