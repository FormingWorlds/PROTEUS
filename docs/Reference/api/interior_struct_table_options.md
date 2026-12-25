# `proteus.interior_struct.table_options`

This module selects the entropy of bridgmanite and post-perovskite that Zalmoxis uses when it reads the PALEOS MgSiO$_3$ tables. The choice holds for the whole Python process. PROTEUS makes it before it reads a table, so that the structure and the interior solver use one entropy:

- A new run takes `interior_struct.zalmoxis.brg_entropy`.
- A resumed run with PALEOS tables keeps [the entropy it was started with](../../How-to/usage_running.md#entropy-tables-on-resume), because the entropies in its snapshots match only these tables.
- A resumed run that needs the PALEOS MgSiO$_3$ tables but has no pressure-entropy tables reads the value from its `init_coupler.toml`.
- A run that reads no PALEOS MgSiO$_3$ table takes the value of the configuration, also on a resume.

Zalmoxis explains [why it corrects the entropy](https://proteus-framework.org/Zalmoxis/Explanations/bridgmanite_entropy.html).

::: proteus.interior_struct.table_options
    options:
      show_source: true
      show_root_heading: false
      show_root_toc_entry: false
      members_order: source
      filters:
        - "!^_"
