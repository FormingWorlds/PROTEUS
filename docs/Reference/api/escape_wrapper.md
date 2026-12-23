# `proteus.escape.wrapper`

Escape modules give a rate. These functions turn the rate into the mass that leaves in a step: they hold the loss to a share of the reservoir, set the rates to 0 when nothing leaves, and check the booked loss against the reported rate.

For how escape changes the element totals, see [What escape does to the element totals](../../Explanations/outgas.md#what-escape-does-to-the-element-totals).

::: proteus.escape.wrapper
    options:
      show_source: true
      show_root_heading: true
      members:
        - requested_loss
        - clear_escape_rates
        - limit_escape_step
        - check_reported_loss
