# Earth analogue

This tutorial simulates the thermal and atmospheric evolution of an
Earth-mass planet at 1 AU from a Sun-like star. It follows the nominal
Earth case of the CHILI intercomparison of Lichtenberg et al. (2026)[^cite-lichtenberg2026].
Oxygen fugacity is given relative to the iron-wüstite buffer (IW), in log10 units: a reference
solve at IW+2 sets the oxygen budget of the planet, and the fugacity then follows from that budget.
The PROTEUS intercomparison runs hold the offset at IW+4.

It uses the production-quality module combination:
[Aragog](https://proteus-framework.org/aragog/) (interior energetics),
[Zalmoxis](https://proteus-framework.org/Zalmoxis/) (interior structure),
[CALLIOPE](https://proteus-framework.org/CALLIOPE/) (outgassing), and
[AGNI](https://www.h-nicholls.space/AGNI/) (atmosphere climate).

## Prerequisites

- Full PROTEUS installation with AGNI and SOCRATES compiled
- `FWL_DATA` and `RAD_DIR` environment variables set
- Spectral files downloaded (`proteus get spectral -n Proudspire -b 64`)
- Solar spectrum downloaded (`proteus get stellar`)
- Interior data downloaded, including the PALEOS EOS tables for the
  structure solver
  (`proteus get interiordata --config-path input/tutorials/tutorial_earth.toml`)

Reference data is also fetched automatically when `proteus start` runs
without the `--offline` flag, so the download commands above are only
required for offline use.

## Physical setup

This case takes its orbit, albedo, volatile inventories and initial thermal
state from Table 2 of the CHILI protocol paper. It departs from the protocol in
the following points. IW+2 determines the initial oxygen inventory. Zalmoxis solves the interior
structure from a core mass fraction instead of the fixed planet radius and core
radius fraction of the protocol, with the MgSiO$_3$ equation of state of PALEOS
for the mantle, where the protocol names a bulk silicate Earth (BSE)
composition. The star follows the Spada tracks with the
solar spectrum, where the protocol asks for the Baraffe et al. (2015) [^cite-baraffe2015] track
with a blackbody spectrum for models that evolve the stellar luminosity. The
instellation is ~1005 W m$^{-2}$ at the start; the 920 W m$^{-2}$ of Table 2
is the value of the protocol for models with a constant luminosity. Radiogenic heating is on
(~0.2 W m$^{-2}$), while the baseline cases of the protocol have none:

| Parameter | Value |
|-----------|-------|
| Planet mass | 1 M$_\oplus$ |
| Core mass fraction (CHILI: core radius fraction 0.55) | 0.325 |
| Mantle composition (CHILI: BSE) | MgSiO$_3$ (PALEOS equation of state) |
| Stellar mass | 1 M$_\odot$ |
| Starting stellar age | 50 Myr |
| Stellar track and spectrum (CHILI: Baraffe et al. (2015) track, blackbody spectrum) | Spada tracks, solar spectrum |
| Instellation at the start (CHILI: 920 W m$^{-2}$ for a constant luminosity) | ~1005 W m$^{-2}$ |
| Radiogenic heating (CHILI baseline: none) | On |
| Semi-major axis | 1 AU |
| Bond albedo | 0.1 |
| Oxygen fugacity | IW+2 in the reference solve (the PROTEUS intercomparison runs hold IW+4) |
| Hydrogen inventory | 4.7 $\times$ 10$^{20}$ kg (3 Earth oceans H$_2$O) |
| Carbon inventory | 2.73 $\times$ 10$^{20}$ kg (10$^{21}$ kg CO$_2$) |
| Initial thermal state | Fully molten |
| Termination (stop of this config) | Melt fraction $\Phi$ < 5% |

The planet starts fully molten and cools through a magma ocean stage.
Volatiles partition between the atmosphere and silicate melt as the mantle
solidifies. The atmosphere is solved at each timestep
using correlated-k radiative transfer (AGNI). Atmospheric escape comes from
the ZEPHYRUS escape regime dispatcher, at 30% heating efficiency.

## Running the simulation

```bash
conda activate proteus
mkdir -p output/tutorial_earth
nohup proteus start -c input/tutorials/tutorial_earth.toml \
    > /tmp/proteus_earth_launch.log 2>&1 & disown
```

Add `--offline` to skip the reference-data check on later runs; the first
run must be able to download any missing data (or download it beforehand,
see the prerequisites above).

Monitor progress with `tail -f output/tutorial_earth/proteus_00.log`
(the log appears once PROTEUS has initialized).

!!! warning "Runtime"
    This run takes several hours depending on hardware (about 3.5 h of
    wall time on 1 cluster core for the run below, including the initialization). The
    initialization, with the first Zalmoxis structure solve, costs ~15 min.
    After that the run time follows the solidification time: from
    ~7 $\times$ 10$^4$ yr on the mushy mantle is advanced mostly at the largest
    timestep that the config allows there (`params.dt.mushy_maximum` = 4000 yr),
    down to the 5% termination.

## Configuration

The config at `input/tutorials/tutorial_earth.toml` sets:

- **Star**: Sun on Spada [^cite-spada2013] tracks starting at 50 Myr. The solar
  spectrum is used for radiative transfer. Stellar luminosity, radius, and
  XUV flux evolve with age.
- **Interior**: Aragog solves the mantle energy equation on an 80-node radial
  grid using SUNDIALS CVODE with JAX Jacobian. Zalmoxis computes the
  hydrostatic structure using PALEOS EOS tables.
- **Outgassing**: CALLIOPE partitions H$_2$O, CO$_2$, H$_2$, CH$_4$, and CO
  between atmosphere and melt. A [reference solve](../Explanations/fo2_start.md)
  at IW+2 and 2173 K sets the oxygen inventory for a fully molten mantle.
  The oxygen fugacity then follows the available oxygen.
- **Atmosphere**: AGNI solves the radiative-convective equilibrium with
  Proudspire 64-band correlated-k opacities, a conductive skin layer at the
  surface, and real-gas corrections.
- **Escape**: the ZEPHYRUS dispatcher selects the escape regime at each step
  from the atmosphere column and returns a mass loss rate for each element,
  at 30% heating efficiency where the rate is energy-limited.

### Check the pressure grid at the default limit

The grid test uses a grey atmosphere at the default limit and at the nearest pressures on either side. It runs independently of the Earth example. Run it from the repository root with AGNI installed.

```console
PROTEUS_CI_NIGHTLY=1 pytest -q tests/integration/test_integration_agni_transparent_limit.py::test_real_agni_grid_at_transparency_limit
```

The test checks that the full column reaches the surface at 0.0001 bar. A row just below this pressure uses a transparent column. To see the effect on heat loss, compare the [paired columns](../Validation/atmos_clim/agni.md#gas-opacity-near-the-transparent-limit).

## Results

### Check the radiogenic power

This example sets `interior_struct.zalmoxis.update_interval = 0.0` to disable periodic structure updates.
This run uses Aragog with `planet.temperature_mode = "liquidus_super"`.
Zalmoxis already uses the fully molten adiabat during initialisation, so PROTEUS skips the structure update at the first evolution step.
Other temperature modes, such as `"adiabatic_from_cmb"`, require another structure solve at that step.
Once it converges, the structure stays fixed.

Skip the 4 initialisation rows.
Also skip any row where Zalmoxis updates the structure after Aragog calculates the flux.
On such a row, the model time `Time` equals the time of the last structure update `struct_ref_time`, both in years.
On the remaining rows, `R_int` in metres is the radius at the top of the Aragog mesh.
Multiply `F_radio` in W m$^{-2}$ by $4\pi R_\mathrm{int}^2$ to recover the [radiogenic power](../Reference/output.md#heat-sources-in-aragog-and-spider) in W.
Run this check from the PROTEUS directory.
It prints nothing when the relative difference is at most $10^{-9}$ on every selected row.

```python
import numpy as np
import pandas as pd

rows = pd.read_csv("output/tutorial_earth/runtime_helpfile.csv", sep="\t")
rows = rows.iloc[4:]
rows = rows.loc[rows["Time"] > rows["struct_ref_time"]]
assert not rows.empty
area = 4 * np.pi * rows["R_int"] ** 2
assert (rows["Q_radio_W"] > 0).all()
np.testing.assert_allclose(rows["F_radio"] * area, rows["Q_radio_W"], rtol=1e-9, atol=0)
```

### Heat fluxes and temperatures

After the run completes, generate plots:

```bash
proteus plot -c input/tutorials/tutorial_earth.toml all
```

!!! note "Versions of the run below"
    The figure and the numbers below are the output of `input/tutorials/tutorial_earth.toml` as it is in the repository,
    with Aragog 26.12.28, Zalmoxis 26.12.28, CALLIOPE 26.12.28 and AGNI 1.15.2.

<figure markdown="span">
  ![Earth tutorial output](../assets/tutorials/earth_global_log.avif#only-light){ width="100%" }
  ![Earth tutorial output](../assets/tutorials/earth_global_log_dark.avif#only-dark){ width="100%" }
  <figcaption><b>Multi-panel overview of the PROTEUS Earth analogue tutorial run.</b>
  (a) Upward heat flux components: radiogenic heating (magenta, ~0.2 W m<sup>-2</sup>), net interior flux (dashed orange), net atmospheric flux (solid, grey/white), outgoing longwave radiation (OLR, red), and absorbed stellar flux (ASF, dashed blue, ~226 to ~227 W m<sup>-2</sup>). Tidal heating (dark yellow) is zero in this run. The net fluxes decline from ~1.5 &times; 10<sup>5</sup> W m<sup>-2</sup> at 10<sup>3</sup> yr, where the time axis starts, to ~34 W m<sup>-2</sup> at ~3.4 Myr.
  (b) Surface partial pressures: at the start of the time axis the total surface pressure (dashed) is ~110 bar and CO<sub>2</sub> (orange, ~59 bar) is the largest species, before CO (gold, ~43 bar). O<sub>2</sub> (yellow-green) falls from ~6 bar to below 0.1 bar at ~5 &times; 10<sup>3</sup> yr as the surface cools. CO<sub>2</sub> stays between ~59 and ~78 bar; H<sub>2</sub>O (blue) rises from ~2.5 bar to ~315 bar as it exsolves during solidification. CO falls to ~9 bar and H<sub>2</sub> (green) rises from ~0.2 bar to ~14 bar.
  (c) Surface temperature (solid) declining from ~2800 K to ~1655 K at termination; the magma temperature (dashed orange) starts near 3500 K on this axis.
  (d) Surface gas mole fractions: CO<sub>2</sub> (orange) is the largest species from the start and peaks near 66% at ~6 &times; 10<sup>3</sup> yr. CO (gold) falls from ~39% and O<sub>2</sub> (yellow-green) from ~6%. H<sub>2</sub>O (blue) overtakes CO<sub>2</sub> around 3.4 &times; 10<sup>5</sup> yr and reaches ~78%.
  (e) Mantle evolution: the dashed purple line marks the core mass fraction (0.325); the rheological front (orange) stays at the core-mantle boundary in radius (~0.50 of the planet radius, above the mass-fraction reference) until ~7 &times; 10<sup>4</sup> yr, when the global melt fraction is ~0.5, and then moves outward to ~0.98 of the planet radius by 10<sup>6</sup> yr; the global melt fraction (dotted) decreases from 1.0 to 0.05.
  (f) Volatile partitioning into the interior: H<sub>2</sub>O (blue) starts almost fully dissolved in the melt (~99.8%) and falls to ~57% at the &Phi; = 5% termination, the residual melt still retaining much of the water. CO<sub>2</sub> (orange) is far less soluble, starting at ~18% interior and dropping to ~0.7%.</figcaption>
</figure>

### Thermal evolution (a, c)

The planet starts fully molten. At t = 0, before the time axis of the figure starts at 10$^3$ yr, it has a surface temperature
T$_\mathrm{s}$ $\approx$ 2900 K and a magma temperature near 3700 K.
The magma ocean radiates through a thick atmosphere, with the net
interior and atmospheric fluxes reaching ~1.7 $\times$ 10$^5$ W m$^{-2}$ in the first
years, before the axis of (a) starts. Radiogenic heating (magenta) provides a constant ~0.2 W m$^{-2}$
baseline, negligible compared to the interior cooling flux. The absorbed
stellar flux (ASF, dashed blue) is ~226 W m$^{-2}$ at 1 AU
(instellation F$_\mathrm{ins}$ $\approx$ 1005 W m$^{-2}$ at 50 Myr,
reduced by the geometry factor, Bond albedo, and zenith angle).

The surface temperature (c, solid) decreases from ~2900 K to
~1655 K at termination over ~3.4 Myr; the magma temperature (dashed
orange) tracks above it, starting near 3700 K. Most of the cooling is over at
~3 $\times$ 10$^5$ yr, when the surface is at ~1700 K and the melt fraction is ~0.19.
From there the OLR comes close to the absorbed stellar flux while H$_2$O takes over the atmosphere,
and the net atmospheric flux drops below 100 W m$^{-2}$ at ~8 $\times$ 10$^5$ yr.
The last melt therefore freezes slowly: the melt fraction needs 2.7 Myr to fall from 0.1 to 0.05.
At termination the net interior and
atmospheric fluxes have fallen to ~34 W m$^{-2}$ (OLR ~259 W m$^{-2}$,
absorbed stellar flux ~227 W m$^{-2}$). The difference is ~32 W m$^{-2}$; the other ~2 W m$^{-2}$
are starlight that the atmosphere scatters back to space, which the dashed line does not subtract.

### Atmospheric evolution (b, d)

The atmosphere passes through three compositional stages as the mantle
solidifies:

1. **Superheated initial state** (t $\lesssim$ 5 $\times$ 10$^3$ yr, until O$_2$ falls below
   0.1 bar): at the fully molten, superheated initial condition (t = 0) the atmosphere holds
   ~111 bar. CO$_2$ (~52 bar) and CO (~48 bar) are its largest species, and
   O$_2$ holds ~9 bar (~8 mol%). This O$_2$ collapses as the surface cools
   from ~2900 K to ~2500 K. It falls below 1 bar at ~3 $\times$ 10$^3$ yr and
   below 10$^{-4}$ bar at ~2 $\times$ 10$^4$ yr.

2. **CO$_2$-dominated phase** (~5 $\times$ 10$^3$ to ~3.4 $\times$ 10$^5$ yr): the CO$_2$ mole
   fraction peaks near 66% around 6 $\times$ 10$^3$ yr, where the CO$_2$ partial pressure is
   ~73 bar and CO is ~31 mol%. The CO$_2$ partial
   pressure then rises to a broad maximum of ~78 bar
   near 1.2 $\times$ 10$^5$ yr (b, d). H$_2$O begins at only ~2.5 bar, with
   nearly all water dissolved in the silicate melt (~99.8% interior at the
   start, f), and rises through this phase as the crystallizing mantle
   exsolves it.

3. **H$_2$O-dominated phase** (t > ~3.4 $\times$ 10$^5$ yr): H$_2$O overtakes
   CO$_2$ in mole fraction around 3.4 $\times$ 10$^5$ yr (d) and keeps
   rising as the melt crystallizes. It dominates the final atmosphere at
   ~78 mol% (~315 bar), with CO$_2$ at
   ~16 mol% (~64 bar) and H$_2$ at ~4 mol%
   (~14 bar). The total surface pressure at termination is
   ~400 bar.

The reduced species CO and H$_2$ are not negligible: CO falls from
~48 bar at t = 0 to ~9 bar (~2 mol% at the end), while H$_2$ climbs
from ~0.3 bar to ~14 bar as the mantle solidifies. CH$_4$ is negligible.
The oxygen fugacity follows the oxygen budget of the planet: it starts at IW+1.9 and ends at IW+2.8.
The buffer is calibrated up to 3000 K, so until ~4 $\times$ 10$^3$ yr, while the magma is hotter, the offset is relative to an extrapolated buffer.

### Mantle evolution (e, f)

The Zalmoxis structure solver computes the hydrostatic profile at
initialization: R$_\mathrm{planet}$ = 6.80 Mm (1.07 R$_\oplus$),
core radius = 3.42 Mm (0.54 R$_\oplus$, 0.50 of the planet radius),
surface gravity = 8.62 m s$^{-2}$, CMB pressure = 120 GPa,
center pressure = 362 GPa.

In (e), the dashed purple line is drawn at the core mass fraction
(0.325). The rheological front (orange), defined as the radius where
$\Phi$ = 0.4, stays at the core-mantle boundary in radius (~0.50 of the
planet radius, above the mass-fraction reference) until ~7 $\times$ 10$^4$ yr,
when the global melt fraction is ~0.5. It then moves outward, to ~0.85 of
the planet radius at 10$^5$ yr and ~0.98 at 10$^6$ yr. The global melt fraction (dotted)
decreases from 1.0 to 0.05, at which point the run terminates.

In (f), H$_2$O (blue) starts with nearly all of its mass dissolved in the
interior melt (~99.8%) and falls to ~57% at the $\Phi$ = 5% termination.
Because water is highly incompatible, the shrinking melt stays water-rich
even at low melt fraction; the remaining water is released to the
atmosphere only as crystallization completes. CO$_2$ (orange) is far less
soluble in silicate melt, starting at ~18% interior and dropping
to ~0.7%.

## Check the start of a second atmosphere attempt

The Earth run can converge on the first attempt, and then it never needs the [start temperature of a second attempt](../Explanations/coupling_loop.md#how-agni-starts-a-second-attempt). To see this temperature, use 2 separate test columns. With Julia and AGNI installed, run this command from the repository root. It sets the start temperature of each column and compares it with the flux balance. It does not run the energy solve.

```bash
PROTEUS_CI_NIGHTLY=1 pytest tests/integration/test_integration_agni_retry.py -m reference_pinned
```

For the oxygen-rich planet in case 26, the test checks that a 1 cm skin with conductivity 2 W m$^{-1}$ K$^{-1}$ gives 1723.770 K for melt at 4227.054 K. Compare this with the [dry oxygen example](../Validation/atmos_clim/agni.md#the-second-attempt-in-agni). Cooler melt at 3663.299 K gives 1635.367 K. Both are starting temperatures. For the surface temperature after a solve, read `T_surf` in the helpfile from the Earth run. This test writes no helpfile.

## Next steps

- **Venus analogue**: Run the Venus tutorial
  (`input/tutorials/tutorial_venus.toml`), which sets `planet.mass_tot = 0.815`
  and `orbit.semimajoraxis = 0.723`, to explore the effect of higher
  instellation on solidification. That run ends at ~2.35 Myr with a mantle that is still
  ~14% molten: its net atmospheric flux (`F_atm`) falls to ~1.2 W m$^{-2}$, which balances the internal
  heating within the tolerance of ~1 W m$^{-2}$, and the
  [radiative equilibrium criterion](../Reference/config/params.md#radiative-equilibrium-paramsstopradeqm) stops the run.
  The reference solve at IW+2 sets the initial oxygen budget, which the Venus run
  conserves apart from oxygen lost to space.
- **CHILI comparison**: See the
  [CHILI intercomparison tutorial](chili_intercomparison.md) for
  multi-model comparison plots.
- **Volatile sensitivity**: Vary `H_budget` between 1.6$\times$10$^{20}$
  and 1.6$\times$10$^{21}$ kg to explore the effect of hydrogen inventory
  on cooling time.
- **Reduced mantle**: Set `outgas.fO2_shift_IW = -2` to explore a more
  reduced mantle.

---

**See also:** [Model description](../Explanations/model.md) | [Coupling loop](../Explanations/coupling_loop.md) | [Configuration reference](../Reference/config/params.md) | [Output format](../Reference/output.md)

[^cite-lichtenberg2026]: T. Lichtenberg, L. Schaefer, J. Krissansen-Totton, Y. Miguel, D. E. Sergeev, P. Baumeister, J. Cmiel, L. J. Janssen, T. G. Nguyen, Y. Miyazaki, H. Nicholls, A. Papesh, H. Pelissard, B. Peng, J. Perez, E. Postolec, M. Sastre, A. Salvador, H. Spreeuw, A. Zorzi, T. J. Fauchez, K. Hamano, J. Leconte, M. Maurice, L. Noack, L. Soucasse, *[Coupled atmospHere Interior modeL Intercomparison (CHILI): Protocol Version 1.0: A CUISINES Intercomparison Project of Magma Ocean Models](https://doi.org/10.3847/psj/ae593b)*, The Planetary Science Journal, 7, 108, 2026. [SciX](https://scixplorer.org/abs/2026PSJ.....7..108L/abstract).

[^cite-spada2013]: F. Spada, P. Demarque, Y.-C. Kim, A. Sills, *[The radius discrepancy in low-mass stars: Single versus binaries](https://doi.org/10.1088/0004-637x/776/2/87)*, The Astrophysical Journal, 776, 87, 2013. [SciX](https://scixplorer.org/abs/2013ApJ...776...87S/abstract).

[^cite-baraffe2015]: I. Baraffe, D. Homeier, F. Allard, G. Chabrier, *[New evolutionary models for pre-main sequence and main sequence low-mass stars down to the hydrogen-burning limit](https://doi.org/10.1051/0004-6361/201425481)*, Astronomy & Astrophysics, 577, A42, 2015. [SciX](https://scixplorer.org/abs/2015A%26A...577A..42B/abstract).
