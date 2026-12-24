# `proteus.escape.step_rate`

The escape rate that sizes the loss of one step (`escape.step_rate`), and the values of the column `esc_rate_state`:

| Value | Constant | Meaning |
|---:|---|---|
| 0 | `NO_RATE` | No rate that the next step can use |
| 1 | `RATE_EXCHANGING` | The atmosphere exchanges gas with the mantle |
| 2 | `RATE_FROZEN` | The atmosphere loses gas on its own: frozen mantle or closed crust |

For the rule and its limits, see [The escape rate over a step](../../Explanations/outgas.md#the-escape-rate-over-a-step).

::: proteus.escape.step_rate
    options:
      show_source: true
      show_root_heading: true
