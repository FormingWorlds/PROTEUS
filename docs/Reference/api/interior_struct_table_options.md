# `proteus.interior_struct.table_options`

This module selects 4 options of the tables that come from PALEOS MgSiO$_3$. Zalmoxis applies the first 2 when it reads the PALEOS files, the third when it writes the pressure-entropy tables, and the fourth wherever it needs the liquidus of the mantle:

- `interior_struct.zalmoxis.brg_entropy`, the entropy of bridgmanite and post-perovskite.
- `interior_struct.zalmoxis.melt_heat`, the melt of the 2-phase tables.
- `interior_struct.zalmoxis.liquidus_curve`, the form of the [liquidus](../../Validation/interior_struct/zalmoxis.md#liquidus-that-aragog-reads) that SPIDER and Aragog read.
- `interior_struct.zalmoxis.mantle_melting_curve`, the [melting curve](../../Explanations/model.md#which-melting-curve-does-the-mantle-have) of the mantle.

The choice holds for the whole Python process. PROTEUS makes it before it reads a table. The structure and the interior solver then use one entropy, one melt and one melting curve, and the tables of a run have one form of the liquidus:

- A new run takes the values of the configuration. It stops when `melt_heat` is not `"paleos"` and `mantle_eos` is the unified MgSiO$_3$ table. It also stops when `mantle_melting_curve` is `"equilibrium"` and one of these is not set:
    - `interior_struct.module = "zalmoxis"`
    - `mantle_eos = "PALEOS-2phase:MgSiO3"`, alone, as the high-resolution pair, or in a mixture
    - `melt_heat = "twostate"`
    - `brg_entropy = "debye893"`
    - `liquidus_curve = "exact"`
- A resumed run with PALEOS tables keeps [the values it was started with](../../How-to/usage_running.md#entropy-tables-on-resume), because the entropies in its snapshots match only these tables. It stops when the configuration names another `mantle_melting_curve` than the run was started with.
- A resumed run that needs the PALEOS MgSiO$_3$ tables but has no pressure-entropy tables reads the values from its `init_coupler.toml`.
- A run that reads no PALEOS MgSiO$_3$ table takes the values of the configuration, also on a resume.

Zalmoxis explains [why it corrects the entropy](https://proteus-framework.org/Zalmoxis/Explanations/bridgmanite_entropy.html), [why it calculates the melt](https://proteus-framework.org/Zalmoxis/Explanations/melt_heat.html) and [where the melting curve comes from](https://proteus-framework.org/Zalmoxis/Explanations/mantle_melting_curve.html).

::: proteus.interior_struct.table_options
    options:
      show_source: true
      show_root_heading: false
      show_root_toc_entry: false
      members_order: source
      filters:
        - "!^_"
