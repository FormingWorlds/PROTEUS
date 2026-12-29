# Initial thermal conditions

A PROTEUS run starts the planet as a hot magma ocean and follows it as it
cools. The **initial thermal conditions** fix the mantle's starting
temperature and entropy profile, which is the state the interior solver
evolves forward in time. This page explains what that starting state controls,
how to set it through the `[planet]` section of the configuration file, and
which option to favour.

The parameters described here are listed with their types and defaults in the
[planet and volatiles reference](../Reference/config/planet.md#initial-temperature-profile).
For the physics of the interior modules that consume this state, see the
[model description](../Explanations/model.md).

## What the initial conditions do

PROTEUS does not model planet formation. Instead it begins from a chosen
thermal state and integrates the coupled interior-atmosphere system forward.
The initial conditions therefore set:

- **The starting melt fraction.** A hot enough profile starts the mantle fully
  molten; a cooler profile starts it partially crystallised. The magma-ocean
  stage only exists while melt is present, so a fully molten start is the
  usual intent.
- **The thermal energy budget.** The hotter the initial mantle, the more energy
  has to be radiated away before the planet solidifies, and the longer the
  cooling track.
- **The initial atmosphere.** A hotter mantle outgasses more vigorously, so the
  starting surface pressure and composition depend on the initial temperature.

The chosen mode is converted into an initial entropy (or temperature) profile
that the interior solver (Aragog or SPIDER) carries forward. What the initial
conditions do **not** do is move the long-term endpoint: the planet still cools
toward its solidus or toward radiative balance regardless of where it started.
The initial state sets the transient and the total cooling time, not the
destination.

## How to set the initial state

The first structure solve gives the planet its radius and pressure profile.
Aragog and SPIDER then use the initial entropy to find the mantle temperature at each pressure.
An **adiabat** is a profile along which the specific entropy stays constant.

| `planet.temperature_mode` | How Aragog and SPIDER set the initial entropy | Parameters |
|------|---------------------|------------------------|
| `liquidus_super` (default) | Find the coolest adiabat that clears the liquidus by the requested temperature margin throughout the mantle | `delta_T_super` |
| `adiabatic_from_cmb` | Set the temperature of the adiabat at the core-mantle boundary (CMB) | `tcmb_init` |
| `adiabatic` | Set the temperature of the adiabat at the surface | `tsurf_init` |
| `isothermal` | Same surface anchor as `adiabatic`. Zalmoxis normally starts with a uniform temperature | `tsurf_init` |
| `linear` | Same surface anchor as `adiabatic`. Zalmoxis starts with a temperature linear in radius | `tsurf_init`, `tcenter_init` |
| `accretion` | Anchor the adiabat at the surface temperature that Zalmoxis calculates with the model of White & Li (2025)[^cite-white2025] from the energy retained during accretion and core formation. With the dummy structure the anchor is `tsurf_init`. The SPIDER structure rejects this mode. | `f_accretion`, `f_differentiation` |
| `isentropic` | Take the specific entropy directly | `ini_entropy` |

Both solvers then add the radial entropy gradient `ini_dsdr` in **every** mode.

### Why three modes share a curve

At a given `tsurf_init`, `isothermal` and `linear` change the temperature profile that Zalmoxis uses to calculate the structure.
Zalmoxis uses this profile at the start, during equilibration and after a giant impact.
Aragog and SPIDER start from the same surface adiabat as in `adiabatic`.
The temperature rises with pressure even when the structure solver starts with a uniform temperature.
For an example, see the [giant impact tutorial](../Tutorials/giant_impact_remelt.md#step-2-write-the-configurations).

The modules use these temperatures in different ways.

- In `linear`, Zalmoxis puts `tcenter_init` at the centre of the planet. The dummy structure puts it at the base of the mantle. Its radius does not depend on the temperature profile.
- In `isothermal`, SPIDER with a WolfBower2018 or RTPress100TPa mantle uses an adiabat for the first Zalmoxis call. The default equilibration (`equilibrate_init = true`) then uses the uniform temperature.
- The boundary module starts both the mantle potential temperature and the surface temperature at `tsurf_init`.

<figure markdown="span">
  ![Aragog mantle temperature and melt fraction against pressure for seven starts. The three modes with a 3000 K surface anchor share a curve.](../assets/start_options.avif#only-light){ width="100%" }
  ![Aragog mantle temperature and melt fraction against pressure for seven starts. The three modes with a 3000 K surface anchor share a curve.](../assets/start_options_dark.avif#only-dark){ width="100%" }
  <figcaption><strong>Initial mantle of a planet of 1 Earth mass</strong> with a core mass fraction of 0.325 and the default PALEOS MgSiO<sub>3</sub> tables.
  Pressure increases downwards.
  (a) Aragog cell temperatures with the solidus and liquidus in grey.
  (b) Melt fraction, from 0 (solid) to 1 (liquid).
  The <code>adiabatic</code> curve represents the three starts with a surface temperature of 3000 K.
  They share an entropy anchor. The deepest cell lies at 130 GPa for <code>adiabatic</code>, 139 GPa for <code>linear</code> and 144 GPa for <code>isothermal</code>.
  The first <code>linear</code> structure uses 6000 K at the centre.
  For <code>isentropic</code> and <code>accretion</code>, Zalmoxis starts with a 4000 K surface adiabat.
  This sets the base pressure of about 117 GPa even for the colder <code>isentropic</code> profile.
  At the first update, the radius grows by 3.49% in the coupled <code>isothermal</code> run.
  Separate structure calculations with the initial Aragog temperatures give increases of 2.4% for <code>linear</code> and 0.6% for <code>adiabatic</code>.
  The configured planet mass stays the same.
  The interior mass in the output changes by less than 0.1% in each radius comparison.
  The default radial entropy gradient of −4.698 × 10<sup>−6</sup> J/(kg K m) raises cell temperatures in all seven starts.
  At the same pressures, the largest increase over the corresponding adiabat is about 12 K for the three surface starts.
  It is 13 K for <code>isentropic</code>, 42 K for <code>adiabatic_from_cmb</code>, 44 K for <code>liquidus_super</code> and 57 K for <code>accretion</code>.</figcaption>
</figure>

The `liquidus_super`, `adiabatic_from_cmb` and `accretion` curves coincide at a melt fraction of 1 in panel (b).
The first partially molten cells below the surface lie at about 6 GPa for `isentropic` and 20 GPa for the three surface starts.
The default `liquidus_super` adiabat comes closest to the liquidus at about 95 GPa, where the difference is 500 K.
After Aragog adds the gradient, the smallest difference on the cell grid is about 531 K at 72 GPa.

Run `python -m tools.figures.start_options` from the repository root with the PALEOS tables in `FWL_DATA` to reproduce the figure.

### How the first update changes the radius

The first `isothermal` and `linear` structures in this example have a colder deep mantle than the one Aragog starts with.
To reproduce the coupled example, set `temperature_mode = "isothermal"` and `tsurf_init = 3000` (K) under `[planet]` in `input/minimal.toml`.
Keep `update_interval = 0` under `[interior_struct.zalmoxis]`.
The initial structure has a uniform temperature of 3000 K, including the core.

1. Zalmoxis takes the mantle temperatures from Aragog and the core temperatures from a [separate core adiabat](../Explanations/model.md#the-core-temperature-in-the-structure-solve).
   Both the core and the mantle expand.
   The radius grows by 3.49% at 2 years and the pressure at the core boundary falls by 13%.
2. Aragog uses the new mesh in the next step, which ends at 32 years.
   The radius stays the same.
   At the lower pressure, the base of the mantle is about 200 K cooler.

At 2 years, `M_int` gives the interior mass that Zalmoxis calculated.
At 32 years, it gives the sum of the core mass and the mantle mass that Aragog calculated on the new mesh.
The second value is 0.12% larger. The planet accretes no rock in this run.

With `core_bc = "energy_balance"`, the core boundary temperature follows the mantle temperature there.
PROTEUS records the change in core heat content due to the new structure in [`step_dE_struct_core_J`](../Explanations/model.md#limits-of-the-core-temperature-table).
The heat transferred across the boundary is too small to account for the temperature drop.

With Aragog and `liquidus_super`, Zalmoxis starts from the superheated adiabat before Aragog adds `ini_dsdr`.
PROTEUS skips this first update and keeps the initial radius.
With SPIDER it requests an update even for `liquidus_super`.
If your result depends on the radius in the first few years, use `liquidus_super` with Aragog.
For a prescribed surface temperature, use `adiabatic` (a 0.6% increase in the separate structure calculation).

### Set the superheat

The default needs nothing beyond the mode name, because `delta_T_super` already
defaults to 500 K:

```toml
[planet]
    temperature_mode = "liquidus_super"   # the default; shown here for clarity
    delta_T_super    = 500.0              # [K] minimum margin above the mantle liquidus
```

!!! note "Accretion mode: which temperature starts the interior"
    Aragog and SPIDER take only the surface temperature of the accretion state
    (`T_surf_accr`) and start on the adiabat of their P-S tables, which hold the
    [corrected entropy](../Explanations/model.md#interior-structure-zalmoxis) of solid
    bridgmanite. The accretion state itself does not use this correction: with
    `mantle_eos = "PALEOS:MgSiO3"` it reads the heat capacity from the PALEOS table file,
    and with a 2-phase mantle table it takes a constant 1250 J/(kg K). With the table file,
    the heat capacity of solid bridgmanite is slightly too low, so `T_surf_accr` is slightly
    too high where the first estimate of the mantle temperature is below the melting curve.
    The log also prints `T_CMB` of the accretion state, which the interior does not read.

### Where `tsurf_init` enters

In every mode, `planet.tsurf_init` is the initial magma temperature of the dummy
and boundary energetics, the floor of their full re-melt after a giant impact (a partial re-melt with melt fraction $f$ moves the temperature the share $f$ of the way to it), and
the temperature of the initial flux guess when `interior_energetics.flux_guess`
is negative. Its other uses depend on the mode:

| Mode | Structure solve | Spider and Aragog energetics |
|------|-----------------|------------------------------|
| `isothermal`, `linear`, `adiabatic` | Zalmoxis uses this surface temperature at the start, during equilibration and after a giant impact. The dummy structure also uses it at the surface. | initial magma surface temperature; the Aragog re-melt after an impact takes it again in the melted share of the mantle |
| `isentropic` | surface temperature of the Zalmoxis solve and of the dummy structure | not used (except the Aragog cross-check below); they start from `ini_entropy` |
| `accretion` | Zalmoxis uses this surface temperature at the start, during equilibration and after a giant impact. The dummy structure ignores it. The SPIDER structure rejects this mode. | the surface temperature from the Zalmoxis accretion state, or `tsurf_init` with the dummy structure |
| `adiabatic_from_cmb` | Zalmoxis: surface end of the first-guess profile, temperature of zero-pressure nodes, and temperature of the structure nodes below the CMB; not used by the dummy structure | not used (except the Aragog cross-check below); the entropy comes from `tcmb_init` at the CMB |
| `liquidus_super` | Zalmoxis takes the surface and CMB temperatures of the solved super-liquidus adiabat in the `adiabatic_from_cmb` roles, see below for `tsurf_init`; not used by the dummy structure | not used; they start on the solved adiabat |

In `liquidus_super`, the structure solve takes `tsurf_init` together with
`tcmb_init` only when no super-liquidus pair was solved for the same
`delta_T_super` and mantle EOS: on a call driven by an external temperature
source (in a resumed run until the next anchor solve), where the external
profile sets $T(r)$, and on a P-T anchor failure that a later step re-solves (a
PALEOS mantle with spider or aragog energetics).

The structure nodes below the CMB are part of the Zalmoxis profile only; the
energetics set their own core temperature. With Aragog and a Zalmoxis PALEOS
mantle, a fresh run also compares its entropy initial condition with an
adiabat anchored at `tsurf_init` (at the accretion surface temperature when
Zalmoxis wrote one), in every mode but `liquidus_super`; this check only logs and
writes a diagnostic file.

## What to favour

**Use the default `liquidus_super` for most runs.** It starts the mantle on the
coolest single adiabat that reaches the requested
$\Delta T_\mathrm{super}$ (`delta_T_super`, in K) of superheat above the
silicate liquidus:

$$\min_{P}\,\bigl\lbrack\,T_\mathrm{ad}(P) - T_\mathrm{liq}(P)\,\bigr\rbrack = \Delta T_\mathrm{super}$$

where $T_\mathrm{ad}$ is the (isentropic) initial adiabat and $T_\mathrm{liq}$
is the configured silicate liquidus. PROTEUS solves for the surface temperature,
and hence the uniform initial entropy, that satisfies this at the
pressure with the smallest sampled margin. The margin between sampled pressures can be smaller.
On PALEOS v2, at 500 K of superheat, the binding pressure (where the margin is smallest) lies between 93 and
100 GPa for planets of 1, 5 and 10 Earth masses. All 3 mantles include
this pressure range, and their initial entropies agree to within 1 %.

Whether the default `delta_T_super = 500` K is reachable depends on the P-S
tables, the core-mantle boundary pressure and `planet.ini_dsdr`. On
PALEOS-generated tables it is reached at 1 and 10 Earth masses. On the Wolf & Bower (2018)[^cite-wolf2018] tables from FWL_DATA, with `ini_dsdr = 0`, it is reached up to a
core-mantle boundary pressure of about 355 GPa. Above that the solve clamps to
a smaller superheat (443 K at 360 GPa, 85 K at 390 GPa), and above about
397 GPa the table liquidus entropy exceeds the table maximum, so no fully
molten state exists and PROTEUS raises. With the Noack & Lasbleis (2020)[^cite-noack2020]
pressure and radius estimates and a core mass fraction of 0.325, this means
500 K up to 2.75 Earth masses, 194 K at 3 Earth masses, and a raise above
about 3.1 Earth masses (398 GPa at 3.15 Earth masses). With the default
`ini_dsdr = -4.698e-6` J/kg/K/m the usable entropy is lower by
`|ini_dsdr|` times the mantle thickness (about 19.5 J/kg/K at 3 Earth masses):
2.75 Earth masses clamp to 417 K, 3 Earth masses to 73 K, 3.05 Earth masses
to 3 K, and 3.1 Earth masses (392 GPa) raise.

The molten check uses the uniform entropy of the initial adiabat. With
`ini_dsdr < 0` the initial profile is hotter at depth, so the check is
conservative: it can report a smaller superheat, or raise, where the deepest
node is molten. The clamp warnings also give the superheat at the deepest
node (194 K instead of 73 K at 3 Earth masses above). When the check raises
but the adiabat at the deepest-node entropy is molten, the message names the
`ini_dsdr` allowance as the cause and gives that margin. Setting
`delta_T_super = 0` makes the mantle marginally molten, just touching the
liquidus at the binding depth.

!!! note "Requires a silicate liquidus"
    For every structure module, the initial entropy is solved on the interior
    P-S tables against their own liquidus (`liquidus_P-S.dat`), the same curve
    the interior solver uses for its melt fraction. Where those tables come
    from depends on the structure module:

    - `"zalmoxis"` with a PALEOS mantle EOS (`interior_struct.zalmoxis.mantle_eos`,
      default `"PALEOS:MgSiO3"`): Zalmoxis generates the tables from that EOS,
      with a liquidus derived from the PALEOS curve based on
      Belonoshko et al. (2005)[^cite-belonoshko2005] and Fei et al. (2021)[^cite-fei2021], and
      Aragog builds its phase-property tables from PALEOS too.
      `interior_struct.melting_dir` is not used. A mixture (a `+` in
      `mantle_eos`) follows its MgSiO$_3$ component, so a mixture with
      `PALEOS:MgSiO3` gets the tables of a `PALEOS:MgSiO3` mantle; a PALEOS
      mixture without an MgSiO$_3$ component gets the MgSiO$_3$ two-phase
      tables of its PALEOS family.
    - `"spider"` and `"dummy"`, or `"zalmoxis"` when no PALEOS table set is
      generated, which includes a mixture whose MgSiO$_3$ component is not
      PALEOS (for example `"WolfBower2018:MgSiO3:0.9+PALEOS:H2O:0.1"`): the
      tables come from FWL_DATA (SPIDER also falls back to its own lookup
      data), Aragog also takes its phase-property files from that Wolf & Bower (2018) set or `interior_struct.eos_dir`, `interior_struct.melting_dir`
      must be set (the run stops when it is unset, except for
      `interior_energetics.module = "spider"` with `const_properties = true`),
      and PROTEUS derives `liquidus_P-S.dat` from that P-T curve.

    Aragog takes its thermodynamics and melt fraction from the P-S tables. With
    `"zalmoxis"`, which gives the core-mantle boundary pressure, Aragog logs a
    warning when that pressure is above the highest pressure of the P-S table
    set in use (about 1 TPa for the fetched Wolf & Bower (2018) set).

    With `"zalmoxis"`, the structure solve also anchors its temperature profile
    on a P-T adiabat that is `delta_T_super` above the P-T liquidus, while the
    initial entropy is solved on the P-S tables. The initial entropy solves
    this anchor again at the core-mantle boundary pressure of the current
    structure, before and after the structure equilibration. When it raises
    there, no molten state exists and the run stops at the initial entropy;
    the same error is raised when the anchor integration fails numerically.
    With a PALEOS mantle and `"spider"` or `"aragog"` energetics, a failed
    anchor in a structure solve or in the adiabat structure re-solve, at the
    estimated or an intermediate pressure, only logs a warning: the structure
    solve uses the last solved anchor for the same `delta_T_super` and mantle
    EOS, or `tcmb_init` otherwise, as its core-mantle boundary temperature,
    and the re-solve keeps the linear-guess structure. The initial entropy
    then decides at the core-mantle boundary pressure of that fallback
    structure. In other cases no later step solves the anchor again, so a
    failed anchor stops the run there. A resumed run that restores the
    entropy snapshot solves neither the anchor nor the initial entropy
    again. When Aragog cannot restore the snapshot (no snapshot, or a
    snapshot length that does not match the mesh), it sets a fresh initial
    entropy, which solves the anchor again at the current core-mantle
    boundary pressure and can raise. When
    the anchor clamps at the PALEOS table below `delta_T_super`, the initial
    entropy is capped at the anchor entropy, and
    a warning names the superheat the anchor reached. The generated P-S tables
    fill cells where PALEOS has no valid state, so on their own they can
    report a superheat that PALEOS does not support. For both 1 and 10 Earth masses
    (core-mantle pressures of 142 and 1474 GPa), a request of
    `delta_T_super = 5000` K reaches a maximum superheat of 2958 K on
    PALEOS v2. Both adiabats start at 5248 K at the surface. At 10 Earth
    masses the temperature at the core-mantle boundary is 20033 K.

    The capped initial entropy is the anchor entropy less the `ini_dsdr`
    allowance, and the molten check uses that uniform value. If the P-S
    adiabat at that entropy is below the P-S liquidus somewhere, PROTEUS
    raises instead of going above the anchor entropy, where the P-S tables
    hold filled cells. When the P-S adiabat at the anchor entropy itself is
    molten, the message names the `ini_dsdr` allowance as the cause; when it
    is not, the message gives its P-S superheat and the anchor superheat
    against the P-T liquidus.

    The cap applies only when the anchor clamps. The anchor measures the
    superheat against the P-T liquidus, but the initial entropy calculation
    uses the P-S table liquidus. The curves differ, so the two calculations
    can give different superheats at the same entropy. If the request lies between the two, the P-S calculation can place the initial entropy above the edge of the anchor table.

    The superheat is checked exactly at every pressure where the margin can
    change slope: the table pressure nodes, the liquidus-file nodes, and the
    pressures where the liquidus entropy crosses a table entropy node.
    Between these pressures the margin can fall below the values at both ends.
    This check does not bound the difference inside the interval.

    The core-mantle boundary pressure must lie inside the table; PROTEUS raises
    if it is above the table maximum or if the table liquidus is undefined at
    any evaluated pressure. If the requested superheat exceeds what the tables
    reach, the entropy is clamped to the highest usable table entropy (the
    table maximum, lowered by the entropy a negative `ini_dsdr` adds at the
    core-mantle boundary) and a warning reports the achieved superheat. A
    positive `ini_dsdr` is rejected with `liquidus_super`. For a run built only
    from placeholder modules, use `adiabatic_from_cmb` instead, which needs no
    melting-curve lookup.

!!! note "Very deep mantles"
    A sufficiently deep mantle cannot be made molten with an arbitrarily large
    superheat: past a point the adiabat would exceed the equation-of-state
    table. If the requested `delta_T_super` cannot be reached, PROTEUS clamps
    to the largest achievable superheat and logs a warning that reports it. If
    no adiabat inside the table is fully molten at all, PROTEUS raises a
    `RuntimeError` rather than start from a partially molten mantle; lower the
    planet mass or change the equation of state in that case.

**Use `adiabatic_from_cmb` for a fixed CMB temperature.** This mode anchors the
adiabat at a user-set core-mantle-boundary temperature `tcmb_init` and
integrates it upward to the surface:

```toml
[planet]
    temperature_mode = "adiabatic_from_cmb"
    tcmb_init        = 6000.0   # [K] adiabat anchor at the core-mantle boundary
```

It needs no melting curve, so it is also the mode used by the all-dummy
quick-start configuration, which runs without any external structure solver.

**Avoid the surface-anchored modes unless you have a specific reason.** Under
the current equation of state, an adiabat pinned at the surface (`adiabatic`,
`isothermal` or `linear`) can drop the deep mantle below its liquidus at `t = 0`, leaving a
partially solid base that is not a clean magma-ocean start. The default
`liquidus_super` avoids this by solving for full melt directly, and
`adiabatic_from_cmb` avoids it when you supply a hot enough `tcmb_init`. The
`linear` mode is intended for controlled tests where you set the surface and
centre temperatures of the first Zalmoxis structure directly.

!!! note "Matching a published interior protocol"
    The `isentropic` mode sets the initial specific entropy directly through
    `ini_entropy` and `ini_dsdr`, bypassing the melting-curve lookup. Use it
    when reproducing a reference protocol that specifies the entropy IC, such
    as the [Solar System CHILI intercomparison](../Tutorials/chili_intercomparison.md).
    Check the solidus and liquidus entropies for the chosen tables. At fixed
    `ini_entropy`, a change in either curve can change the initial melt fraction.
    With SPIDER, keep `ini_entropy` below the top of the melt table, 3236 J/kg/K
    for the Wolf & Bower (2018) tables. Above it, SPIDER holds the temperature
    at the edge of the table until the entropy falls below the top, so the magma
    ocean loses heat but does not cool.

---

**See also:** [Planet and volatiles reference](../Reference/config/planet.md) | [Configuration file](config.md) | [Running and output](usage_running.md) | [Earth analogue tutorial](../Tutorials/earth_analogue.md) | [Model description](../Explanations/model.md)

[^cite-white2025]: N. I. White, J. Li, *[Initial thermal states of super-Earth exoplanets and implications for early dynamos](https://doi.org/10.1029/2024JE008550)*, Journal of Geophysical Research: Planets, 130, e2024JE008550, 2025. [SciX](https://scixplorer.org/abs/2025JGRE..13008550W/abstract).

[^cite-wolf2018]: A. S. Wolf, D. J. Bower, *[An equation of state for high pressure-temperature liquids (RTpress) with application to MgSiO$_3$ melt](https://doi.org/10.1016/j.pepi.2018.02.004)*, Physics of the Earth and Planetary Interiors, 278, 59-74, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..278...59W/abstract).

[^cite-noack2020]: L. Noack, M. Lasbleis, *[Parameterisations of interior properties of rocky planets. An investigation of planets with Earth-like compositions but variable iron content](https://doi.org/10.1051/0004-6361/202037723)*, Astronomy & Astrophysics, 638, A129, 2020. [SciX](https://scixplorer.org/abs/2020A%26A...638A.129N/abstract).

[^cite-belonoshko2005]: A. B. Belonoshko, N. V. Skorodumova, A. Rosengren, R. Ahuja, B. Johansson, L. Burakovsky, D. L. Preston, *[High-pressure melting of MgSiO$_3$](https://doi.org/10.1103/PhysRevLett.94.195701)*, Physical Review Letters, 94(19), 195701, 2005. [SciX](https://scixplorer.org/abs/2005PhRvL..94s5701B/abstract).

[^cite-fei2021]: Y. Fei, C. T. Seagle, J. P. Townsend, C. A. McCoy, A. Boujibar, P. Driscoll, L. Shulenburger, M. D. Furnish, *[Melting and density of MgSiO$_3$ determined by shock compression of bridgmanite to 1254 GPa](https://doi.org/10.1038/s41467-021-21170-y)*, Nature Communications, 12, 876, 2021. [SciX](https://scixplorer.org/abs/2021NatCo..12..876F/abstract).
