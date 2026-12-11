# `proteus.outgas.fo2_start`

The fO$_2$ start mode: the first outgassing call solves at the offset `outgas.fO2_shift_IW` and stores the O it holds as `O_kg_seed`; every later call conserves that O.

For how this part works, see [Start at a buffer offset and keep the oxygen](../../Explanations/fo2_start.md).

::: proteus.outgas.fo2_start
    options:
      show_source: true
      show_root_heading: true
