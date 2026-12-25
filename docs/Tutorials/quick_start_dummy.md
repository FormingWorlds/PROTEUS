# Quick start: all-dummy run

This tutorial runs PROTEUS with every module set to its dummy version, a simple
parameterised stand-in for the full module. No
external solvers (AGNI, SPIDER, SOCRATES) are needed; the run completes
in under a minute and exercises the full coupling architecture. Use this
to verify your installation and understand the code flow before moving
to production runs.

## Prerequisites

- PROTEUS installed with `bash install.sh` (see the
  [installation guide](../How-to/installation.md)); the installer sets
  `FWL_DATA` in the `proteus` conda environment

No external solvers, spectral files, or EOS data are required.

## The configuration file

PROTEUS ships with an all-dummy config at `input/dummy.toml`. The key
settings are:

- **Planet**: 1 M$_\oplus$, starting fully molten (T$_\mathrm{magma}$ = 4000 K,
  melt fraction $\Phi$ = 1). Volatile budget of 10,000 ppmw (parts per million by mass of
  the mantle) H, 1000 ppmw C, 500 ppmw N, 500 ppmw S.
- **Star**: fixed solar luminosity (no evolution)
- **Orbit**: 0.5 AU, no tidal heating
- **Interior structure**: Noack & Lasbleis (2020)[^cite-noack2020] analytical
  scaling laws
- **Interior energetics**: heat-capacity integrator with prescribed solidus
  (1700 K) and liquidus (2700 K)
- **Outgassing**: melt-fraction-dependent partitioning; 10% of volatiles are
  always in the atmosphere (finite solubility floor), with the atmospheric
  fraction increasing as the mantle solidifies
- **Atmosphere**: grey-body opacity ($\gamma$ = 0.5)
- **Escape**: disabled (rate = 0), so the run reaches solidification
- **Chemistry**: parameterised vertical profiles (offline)

The simulation terminates when the global melt fraction drops below the
solidification threshold.

## Running the simulation

```bash
conda activate proteus
proteus start --offline -c input/dummy.toml
```

The `--offline` flag skips data downloads. The run takes less than a minute,
including the plots.

## Expected output

The run creates a directory inside `output/` named with a timestamp
(`run_<timestamp>_xxxx`, called `<run folder>` below). Check
`output/<run folder>/plots/plot_global_lin.png` for a multi-panel overview.
Your output should look similar to this. A run writes its plots in the default
matplotlib style; the figures of the tutorial pages show the same plots in the
PROTEUS visual language, in a light and a dark variant.

<figure markdown="span">
  ![Dummy tutorial output](../assets/tutorials/dummy_global_lin.avif#only-light){ width="100%" }
  ![Dummy tutorial output](../assets/tutorials/dummy_global_lin_dark.avif#only-dark){ width="100%" }
  <figcaption><b>All-dummy tutorial output.</b> (a) Heat fluxes: the interior and
  atmospheric fluxes track each other as the planet cools; absorbed stellar
  flux (ASF) is constant. (b) Surface partial pressures: H<sub>2</sub>O dominates
  (~10<sup>4</sup> bar), with CO<sub>2</sub>, N<sub>2</sub>, and SO<sub>2</sub> as minor species; pressures
  increase as solidification forces dissolved volatiles into the atmosphere.
  (c) Surface temperature: monotonic cooling to ~1700 K (solidus).
  (d) Atmospheric mole fractions: H<sub>2</sub>O at ~95%, stable throughout.
  (e) Mantle evolution: melt fraction drops from 1 (fully molten) to ~0
  (solidified) over ~22,000 yr; the rheological front (orange) moves toward
  the surface as the melt fraction drops. (f) Volatile partitioning: dissolved fraction decreases from
  ~90% to ~0% as the melt fraction drops, transferring volatiles from the
  interior to the atmosphere.</figcaption>
</figure>

To regenerate these plots from your own output, pass the resolved config
that the run wrote into its folder:

```bash
proteus plot -c output/<run folder>/init_coupler.toml all
```

`input/dummy.toml` sets `params.out.path = "auto"`, so the plot command
with that file would look for a new run folder.

## Understanding the helpfile

Open `runtime_helpfile.csv` in the output directory to see the full time
series. Key columns:

| Column | Units | What to expect |
|--------|-------|----------------|
| `Time` | yr | 0 on the first 3 rows and 1 on the 4th. These 4 rows are the init stage, the coupling iterations that set up the planet. After them `Time` advances to ~22,000 yr |
| `T_magma` | K | Decreases monotonically from 4000 to ~1700 |
| `Phi_global` | 1 | Drops from 1.0 to ~0.01, triggering the solidification stop |
| `P_surf` | bar | Increases from ~7,000 to ~70,000 as volatiles outgas |
| `F_atm` | W m$^{-2}$ | Net flux at the top of the atmosphere; decreases as the surface cools |
| `F_int` | W m$^{-2}$ | Interior heat flux; the dummy interior takes the `F_atm` of the step before, so it is a few percent above `F_atm` while the flux falls |
| `M_planet` | kg | Equal to `planet.mass_tot` (1 Earth mass) on every row |
| `M_int`, `M_ele` | kg | Interior mass (0.943 Earth masses) and volatile inventory (0.057 Earth masses); they add up to `M_planet` |

## What to look for

1. **Cooling and solidification**: `T_magma` decreases smoothly from 4000 K.
   When it crosses the solidus (~1700 K), `Phi_global` approaches zero and
   the run terminates with "Planet solidified!!".

2. **Outgassing**: as the melt fraction drops, volatiles transfer from the
   interior to the atmosphere. `P_surf` increases and the dissolved fraction
   in panel (f) decreases. This is the core coupling feedback that the
   production modules (CALLIOPE, Aragog) compute with full thermodynamics.

3. **Energy balance**: the net atmospheric flux `F_atm` (grey line in panel
   a, with the OLR in red just above it) and the interior flux (orange
   dashed) track each other. `F_int` is slightly above `F_atm` because the
   dummy interior takes the `F_atm` of the step before, and the flux falls
   with time. The absorbed stellar flux (blue dashed) is
   constant because the star is fixed.

4. **Mass conservation**: `M_planet` equals `planet.mass_tot` on every row.
    The volatiles are part of the planet mass, and the interior holds the rest
    ([how the dummy structure holds the planet mass](../Explanations/dummy_modules.md#how-the-dummy-structure-holds-the-planet-mass)).
    `M_planet` stays at `planet.mass_tot` here because no atmospheric escape occurs in this configuration.
    Escape, desiccation, a giant impact, or CALLIOPE and atmodeller with an oxygen total set by the oxygen fugacity (fO2) can move it ([limits](../Explanations/dummy_modules.md#when-the-planet-mass-moves-after-the-init-stage)).
    Check it with:

    ```python
    import pandas as pd
    from proteus.utils.constants import M_earth

    df = pd.read_csv('output/<run folder>/runtime_helpfile.csv', sep=r'\s+')
    print((df['M_planet'] / M_earth).agg(['min', 'max']))
    print(((df['M_int'] + df['M_ele']) / df['M_planet']).agg(['min', 'max']))
    # Row 2 is an init row; the ppmw budget holds on the init rows
    print(df['H_kg_total'].iloc[2] / df['M_mantle'].iloc[2] * 1e6)  # H, ppmw of the mantle
    ```

    The first and second prints show 1.0 as minimum and maximum; the third
    prints 10000 up to rounding, the H budget of `input/dummy.toml`.

5. **Equilibrium temperature**: `T_eqm` is 383.9 K on every row, because the star is fixed.
    It is the temperature of a black body that emits as much as the starlight brings in.
    With the default geometry the column gets 1/4 of the stellar flux
    ([how much starlight the planet absorbs](../Explanations/model.md#how-much-starlight-the-planet-absorbs)).
    Check it with the table `df` from above:

    ```python
    from math import cos, radians
    from proteus.utils.constants import const_sigma

    row = df.iloc[-1]
    share = 0.375 * cos(radians(48.19))  # orbit.s0_factor and orbit.zenith_angle
    starlight = row['F_ins'] * (1 - row['albedo_pl']) * share  # W m-2
    temperature = (starlight / const_sigma) ** 0.25  # K
    print(round(starlight, 1), round(temperature, 1), round(row['T_eqm'], 1))
    ```

    It prints 1231.2 W m$^{-2}$, the blue dashed line of panel (a), and 383.9 K twice.
    To heat the column like the mean day side, add the line `s0_factor = 0.75` below
    `[orbit]` in `input/dummy.toml` and run again. Read the table of the new run folder into
    `df` and replace 0.375 by 0.75 in the line `share`: both temperatures are then 456.5 K.

## A planet that loses its atmosphere

The run above has no escape. This second run takes the atmosphere of a molten planet away until the surface pressure is 0.001 bar.

1. Write the config. The planet has trace volatiles and a constant escape rate, and the run stops at a low pressure:

    ```python
    import toml

    config = toml.load('input/dummy.toml')
    config['params']['out']['path'] = 'thin_atmosphere'
    config['params']['dt'].update(initial=30.0, minimum=30.0, maximum=30.0)  # [yr]
    config['params']['stop']['time'].update(minimum=0.0)
    config['params']['stop']['solid'].update(enabled=False)
    config['params']['stop']['escape'].update(enabled=True, p_stop=0.001)  # [bar]
    config['planet']['elements'].update(H_budget=0.01, C_budget=0.03, N_budget=0.01, S_budget=0.01)
    config['escape']['dummy'].update(rate=3e7)  # [kg s-1]
    with open('input/thin_atmosphere.toml', 'w') as file:
        toml.dump(config, file)
    ```

2. Run it. It takes about 1 minute:

    ```bash
    proteus start --offline -c input/thin_atmosphere.toml
    ```

3. Compare the last row before escape starts (row 5, counted from 0) with the final row. `Time` is in yr, `P_surf` in bar and the masses are in kg:

    ```python
    import pandas as pd

    df = pd.read_csv('output/thin_atmosphere/runtime_helpfile.csv', sep=r'\s+')
    print(df[['Time', 'P_surf', 'M_atm', 'esc_kg_cumulative']].iloc[[5, -1]])
    ```

The run ends with status 15, "Completed (volatiles escaped)". The pressure falls from about 0.018 bar to just below 0.001 bar in about 890 yr. Escape takes about 8.3 $\times$ 10$^{17}$ kg, 9 times the first atmosphere, because the melt holds 9/10 of the volatiles and outgasses them as the atmosphere shrinks.

The key `params.stop.time.minimum = 0` matters: with its default of 1000 yr the run goes on after it reaches the stop pressure. [The mass threshold of a thin atmosphere](../Explanations/outgas.md#the-mass-threshold-of-a-thin-atmosphere) explains how escape can reach such a low pressure.

## Next steps

- **Vary the greenhouse effect**: increase `atmos_clim.dummy.gamma` toward
  1.0 to slow cooling (more opaque atmosphere traps more heat) or decrease
  it toward 0 for faster cooling (more transparent)
- **Enable escape**: set `escape.dummy.rate = 1e4` and
  `params.stop.escape.enabled = true` to see atmospheric mass loss
- **Change the volatile inventory**: set `planet.elements.H_budget` to 50,000 ppmw for a thicker steam atmosphere, or to 1,000 ppmw for a thinner one. Compare with the default run:
    - Surface pressure at the end of the run: ~11,000 bar at 1,000 ppmw, against ~70,000 bar here.
    - Solidification time: 22,594 yr at 1,000 ppmw and 20,030 yr at 50,000 ppmw.
    - Reason: a larger inventory leaves a lighter interior ([how the dummy structure holds the planet mass](../Explanations/dummy_modules.md#how-the-dummy-structure-holds-the-planet-mass)). Its heat capacity falls by a larger fraction than its surface area, so it cools faster (see the [parameter grid tutorial](parameter_grid.md)).
    - At 50,000 ppmw the interior is 0.774 Earth masses, below the 0.8 to 2 Earth-mass fit range of the dummy structure, and the run logs a warning ([limits](../Validation/interior_struct/dummy_mass.md#limits-of-the-solve)).
- **Move to production modules**: the [Earth analogue tutorial](earth_analogue.md)
  uses Aragog, Zalmoxis, CALLIOPE, and AGNI for a quantitatively meaningful
  simulation

---

**See also:** [Model description](../Explanations/model.md) | [Dummy modules](../Explanations/dummy_modules.md) | [Coupling loop](../Explanations/coupling_loop.md) | [Configuration reference](../Reference/config/params.md) | [Output format](../Reference/output.md)

[^cite-noack2020]: L. Noack, M. Lasbleis, *[Parameterisations of interior properties of rocky planets. An investigation of planets with Earth-like compositions but variable iron content](https://doi.org/10.1051/0004-6361/202037723)*, Astronomy & Astrophysics, 638, A129, 2020. [SciX](https://scixplorer.org/abs/2020A%26A...638A.129N/abstract).
