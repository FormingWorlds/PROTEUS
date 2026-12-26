# `proteus.interior_struct.table_options`

This module selects 3 options of the tables that come from PALEOS MgSiO$_3$. Zalmoxis applies the first 2 when it reads the PALEOS files, and the third when it writes the pressure-entropy tables:

- `interior_struct.zalmoxis.brg_entropy`, the entropy of bridgmanite and post-perovskite.
- `interior_struct.zalmoxis.melt_heat`, the melt of the 2-phase tables.
- `interior_struct.zalmoxis.liquidus_curve`, the form of the [liquidus](../../Validation/interior_struct/zalmoxis.md#liquidus-that-aragog-reads) that SPIDER and Aragog read.

The choice holds for the whole Python process. PROTEUS makes it before it reads a table, so that the structure and the interior solver use one entropy and one melt, and the tables of a run have one liquidus:

- A new run takes the values of the configuration. It stops when `melt_heat` is not `"paleos"` and `mantle_eos` is the unified MgSiO$_3$ table.
- A resumed run with PALEOS tables keeps [the values it was started with](../../How-to/usage_running.md#entropy-tables-on-resume), because the entropies in its snapshots match only these tables.
- A resumed run that needs the PALEOS MgSiO$_3$ tables but has no pressure-entropy tables reads the values from its `init_coupler.toml`.
- A run that reads no PALEOS MgSiO$_3$ table takes the values of the configuration, also on a resume.

Zalmoxis explains [why it corrects the entropy](https://proteus-framework.org/Zalmoxis/Explanations/bridgmanite_entropy.html) and [why it calculates the melt](https://proteus-framework.org/Zalmoxis/Explanations/melt_heat.html).

::: proteus.interior_struct.table_options
    options:
      show_source: true
      show_root_heading: false
      show_root_toc_entry: false
      members_order: source
      filters:
        - "!^_"
