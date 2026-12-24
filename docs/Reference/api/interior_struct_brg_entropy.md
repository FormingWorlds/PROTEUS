# `proteus.interior_struct.brg_entropy`

This module selects the entropy of bridgmanite that Zalmoxis uses when it reads the PALEOS MgSiO$_3$ tables. The choice holds for the whole Python process, so PROTEUS makes it before it reads a table: a new run takes `interior_struct.zalmoxis.brg_entropy`, a resumed run keeps [the entropy it was started with](../../How-to/usage_running.md#entropy-tables-on-resume).

Zalmoxis explains [why it corrects the entropy](https://proteus-framework.org/Zalmoxis/Explanations/bridgmanite_entropy.html).

::: proteus.interior_struct.brg_entropy
    options:
      show_source: true
      show_root_heading: false
      show_root_toc_entry: false
      members_order: source
      filters:
        - "!^_"
