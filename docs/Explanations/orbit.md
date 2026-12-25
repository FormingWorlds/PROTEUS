<div align="center">
<p align="center" style="margin-top: -85px; margin-bottom: 10px;">
<!-- Resize width here (e.g., 60%, 80%, or fixed pixel width like 500px) -->
<video width="60%" autoplay muted playsinline style="max-width: 600px; height: auto;">
<source src="../assets/orbit/orbit_system.webm" type="video/webm">
Your browser does not support the video tag.
</video>
</p>
</div>

# Orbital dynamics

Tides change the spin of a planet, its orbit around the star and the orbit of a satellite. The interior gains heat as tides dissipate energy. This page explains how the orbit models use the tidal response of each body. For the input fields, see
[Star and orbit configuration](../Reference/config/star_orbit.md). For the
one-paragraph summaries of each tidal module, see
[Tidal evolution: Obliqua, Lovepy](model.md#tidal-evolution-obliqua-lovepy)
and [Orbital evolution: PROTEUS (internal)](model.md#orbital-evolution-proteus-internal).

## Two independent evolution families

PROTEUS evolves an orbit around exactly one body at a time:

<div class="grid cards" markdown>

-   ![Star-planet orbit](../assets/orbit/orbit_sp.png)

    **Star-planet** 

    Evolve the planet's own orbit around its host star.

    [Star-planet models](#star-planet-models-orbitstar_planet_model){ .md-button .md-button--primary }

-   ![Planet-satellite orbit](../assets/orbit/orbit_ps.png)

    **Planet-satellite**

    Evolve a satellite's orbit around the planet.

    [Planet-satellite models](#planet-satellite-models-orbitplanet_satellite_model){ .md-button .md-button--primary }

</div>

These are mutually exclusive (a config error is raised if both are set).
A satellite can still be *tracked* (`orbit.satellite.include_satellite`)
without its own evolution model, in which case its semi-major axis and
eccentricity stay fixed at their configured initial values while the
planet's orbit around the star evolves independently. The reverse also
works: `planet_satellite_model` can evolve the satellite while the
planet-star orbit stays fixed at its initial `semimajoraxis`/`eccentricity`.

## Tidal response modules (`orbit.module`)

The tidal module supplies two things every evolution model needs: a
heating profile to add to the interior's energy equation, and a Love-number 
description of the dissipation (`hf_row['Imk2']` and/or the full mode 
spectrum in `tides_o`).

| Module | What it computes | Assumptions |
|---|---|---|
| `dummy` | A fixed heating rate `H_tide` applied where the local melt fraction satisfies an inequality (`Phi_tide`, e.g. `"<0.3"`); returns a fixed `Imk2`. | No physical rheology; a parameterised heat source for testing the interior's response. |
| `lovepy` | Solid-only viscoelastic (Maxwell) Love number from the topmost region above a viscosity threshold. | Degree-2 only, small eccentricity, spin-orbit synchronisation. |
| `obliqua` | Multi-phase (solid/mushy/fluid) Love-number spectrum from the full interior profile, for arbitrary tidal degree/mode (`orbit.obliqua.n`/`m`) and eccentricity. | The only module that can compute a satellite-side response (see [Satellite Love-number lookup](#satellite-love-number-lookup-obliqua-only) below); requires `orbit.perturber` set explicitly. |

**Where the heat goes.** The zero-dimensional Obliqua models (`solid0d` and `fluid0d`) give one power for a whole layer.
Obliqua spreads that power evenly over the volume of the layer, so the heating rate per kilogram is inversely proportional to the local density.
The dummy interior has one mantle layer, and so does the boundary interior under its linear melt model.
Obliqua (dummy interior only) and LovePy divide that layer into 2 shells, and PROTEUS heats it at the mass-weighted mean of the 2 shell rates.

**Where this is checked.** [Tidal work and mantle heat](../Validation/orbit/obliqua.md#energy-lost-to-tides-in-the-planet) covers SPIDER and Aragog, and [heat as a function of depth](../Validation/orbit/obliqua.md#heat-as-a-function-of-depth) covers the profiles of 2 Obliqua models.
The unit tests in `tests/orbit/test_obliqua.py` and `tests/orbit/test_lovepy_mocked.py` check the mean over the 2 shells of a single mantle layer.

??? note "dummy in a nutshell - van Dijk et al. (2026)[^cite-vandijk2026]"
    Grew out of a study of the Hadean Earth-Moon system, asking how long
    tidal heating could keep a magma ocean from fully solidifying without
    modelling the rheology in detail: heating is simply switched on below
    a melt-fraction threshold and scaled linearly with the remaining
    solid fraction. Sweeping that heating rate reveals quasi-steady
    "global radiative equilibrium" epochs, where interior heating and
    atmospheric cooling balance.

??? note "lovepy in a nutshell - Nicholls et al. (2025)[^cite-nicholls2025]"
    Solves for the planet's actual viscoelastic (Maxwell) response by
    propagating the tidal deformation through radial layers, rather than
    prescribing a heating rate. Applied to the L 98-59 system, it revealed
    a self-limiting "radiation-tide-rheology" feedback: as tidal heating
    softens the mantle, dissipation efficiency drops too, capping heating
    at levels up to two orders of magnitude below earlier estimates -
    while still being enough to sustain magma oceans for billions of
    years.

??? note "obliqua in a nutshell"
    Obliqua generalises the same viscoelastic idea beyond `lovepy`'s
    single solid layer and low-eccentricity limit: it resolves solid,
    mushy, and fluid regions together, at arbitrary tidal degree, mode,
    and eccentricity. The dummy-module study above hinted at how much
    tidal heating can matter for early evolution, but only for one
    fixed, simplified regime; Obliqua exists to track the tidal response
    self-consistently across the much wider range of thermal and
    orbital states real exoplanets occupy.

A static tide dissipates no energy. With `obliqua`, at zero forcing
frequency PROTEUS sets the imaginary part of the planet's Love number to
zero and keeps any finite real part. For a missing real part it stores
zero at degree 1 and the homogeneous fluid value $3/[2(n-1)]$ at degree
$n \geq 2$. `ps1d` and `ps1d_evec` keep the Love numbers of the last
`obliqua` call, so a mode that is static at that call gives no torque
until the next call, even if the spin leaves the resonance. `sp1d`
follows the [present rotation](#response-at-the-present-rotation) instead.

The instantaneous degree-2 rates at zero frequency are independent of
this stored real part because `sp1d` and `ps1d` use only the imaginary
part and `ps1d_evec` uses 1.5 for the real part in the precession term.

!!! warning "Dynamic-tide resonances (Obliqua)"
    Setting `orbit.obliqua.solid.inertial_terms` to `true` solves the full 
    finite-frequency problem instead of the quasi-static ($\omega \to 0$) approximation. 
    When tidal forcing matches a normal-mode frequency of the body, it produces a 
    bounded peak in the Love number at that frequency.

    * **When they occur:** Only when parts of the mantle are molten or mushy.
    * **Control knob:** Use `params.dt.mushy_maximum` to tighten timesteps during solidification.
    This forces PROTEUS to re-sample Obliqua frequently enough to resolve resonance crossings.
    * **Safety cap:** `orbit.obliqua.cap_LN` clamps each mode's Love number to a fixed multiple 
    of the classical fluid limit for its degree n. This prevents extreme heating spikes while 
    macro-steps are too large to fully resolve the resonance timescale.

## Star-planet models (`orbit.star_planet_model`)

| Model | Evolves | Reference | Notes |
|---|---|---|---|
| `sp0d` | `semimajorax`, `eccentricity`, `axial_period` (locked to the orbital period) | Driscoll & Barnes (2015)[^cite-driscoll2015], Eq. 15-16 | Closed-form two-ODE system in `(a, e)` only; no spin dynamics, so it is **not** angular-momentum-conserving by construction. The spin stays synchronous, so `orbit.axial_period` must be unset. |
| `sp1d` | `axial_period`, `semimajorax`, `eccentricity`, `plan_star_am` | Correia & Valente (2022)[^cite-correia2022] | Vectorial, Hansen-coefficient formulation restricted to planetary tides (star assumed non-dissipative). Tests check conservation of angular momentum. |
| `parameterized` | `semimajorax`, `eccentricity`, `axial_period` (locked to the orbital period), `dEdt_orb` | Postolec et al. (2026)[^cite-postolec2026], Eq. 1-4 | Prescribed migration track, not a tidal model: the orbit is a closed-form function of time, no tidal force is computed, and no angular momentum is exchanged with the interior (no tidal heating). Use it to impose a migration history, not to derive one. Giant impacts are rejected (`accretion.module = 'none'` is required). |

??? note "sp0d in a nutshell - Driscoll & Barnes (2015)"
    Written for rocky planets around M dwarfs, where the habitable zone
    sits close enough in that tides matter. Treats the planet as a
    passive, non-rotating "equilibrium tide" bulge dragged slightly
    behind (or ahead of) the star: that lag drains eccentricity and
    trades orbital energy for heat inside the planet. No spin, no
    resonances -- just a slow circularisation clock coupled to whatever
    the interior does with the heat.

??? note "sp1d in a nutshell - Correia & Valente (2022)"
    Instead of one lumped tidal bulge, the tidal potential is decomposed
    into its individual Fourier harmonics (Hansen coefficients), each
    oscillating at its own forcing frequency and dissipating
    independently. This removes the low-eccentricity assumption baked
    into classical tidal theory, and it means spin and orbit are evolved
    together as one system, exchanging angular momentum internally.

`sp0d` and `sp1d` integrate with `scipy.solve_ivp` (`orbit.solver.*` controls
method and tolerances). `parameterized` solves nothing: after `time_migration` it sets the orbit from a
closed form in time, with parameters chosen by the user.

??? note "parameterized in a nutshell"
    The other two star-planet models derive the orbit from a tidal
    torque. This parameterized one imposes one instead, and does not compute 
    any physics. The user chooses where the planet starts, where it ends up, 
    when the migration happens and how long it takes. After `time_migration`
    the orbit follows that closed form. It is the right tool to use when 
    testing the influence of a migration history in a simulation without 
    computing any tidal forces, for instance when asking how an atmosphere 
    responds to a prescribed change in instellation.

Configured under `[orbit.parameterized]`:

| Key | Meaning | Unit |
|---|---|---|
| `migration` | `none`, `instant`, `sigmoid` or `high_ecc` | -- |
| `sma_final` | semi-major axis approached after it | au |
| `time_migration` | epoch at which migration begins | yr |
| `tau_migration` | length of the migration window for `sigmoid`, decay constant for `high_ecc` | yr |

The track starts from `a_0 = orbit.semimajoraxis` and `orbit.eccentricity`,
which seed the orbit at the initial condition as for every other star-planet
model; the track is evaluated from the first step after it. The initial
condition spans `Time <= 1` yr, so `time_migration` must be greater than 1 yr. Setting the orbit
from a target flux (`orbit.instellation_method = 'inst'`) is rejected at
config load, since it would give the run a second starting orbit.

A law writes only the orbital elements it sets: `instant` and `sigmoid` the
semi-major axis, `high_ecc` the semi-major axis and the eccentricity. `none`,
and every law before `time_migration`, leave the orbit as the previous step
left it. 

`sigmoid` holds the orbit until `time_migration`, carries it to `sma_final`
over the following `tau_migration` along the cubic `3u^2 - 2u^3`, and holds
it there afterwards.

`high_ecc` circularises at constant orbital angular momentum, as in Postolec et al. (2026): it excites the
eccentricity to `sqrt(1 - sma_final / a_0)` at the migration epoch and
then decays it, until the orbit reaches `sma_final`. The eccentricity jumps discontinuously at
`time_migration` from `orbit.eccentricity` to its excited value. That step is
physical, since a scattering or Kozai event is fast compared with the orbital
evolution that follows.

The migration window must also be resolved by the timestep. `sigmoid` and
`high_ecc` are sampled wherever the coupled loop happens to step, and nothing
aligns a step to `time_migration`. If `tau_migration` spans fewer than three
timesteps the track is sampled at little more than its endpoints and silently
degenerates to `instant`; the orbit module logs a warning when that happens.

### Spin, stellar flux and impacts on a prescribed track

No torque acts on the spin, so the planet stays synchronous: `axial_period`
is set to the current orbital period at every step, and AGNI and the breakup
check read that value. `orbit.axial_period` must be unset, for `sp0d` as well,
which evolves no spin either.

On an eccentric orbit the stellar flux is averaged over the orbit as
`<1/r^2> = 1 / (a^2 sqrt(1 - e^2))`, which is the flux at the distance
`a (1 - e^2)^(1/4)`. Every module that scales a flux by distance uses that
distance: the bolometric and XUV instellation, the stored stellar spectrum,
the eclipse depth, VULCAN's `star.dat` and `orbit_radius`, and the
stellar-surface flux petitRADTRANS recovers from the stored spectrum.
F_ins is refreshed every `params.dt.starinst` and the stored spectrum every
`params.dt.starspec`. While the orbit evolves, petitRADTRANS and VULCAN undo
the latest stored spectrum at the current distance, so their stellar flux is
off by the square of the ratio of the current distance to the one the file
was written at. AGNI is not affected: it takes only the spectral shape from
the file and its heating from F_ins.
The time-averaged separation `a (1 + e^2 / 2)` stays in use for geometry
only (the Roche-limit checks and the orbit plots). This applies to every
eccentric run, not only to `parameterized`.

Giant impacts are rejected at config load (`accretion.module = 'none'` is
required): after `time_migration` the track sets the semi-major axis from
its own parameters every step, so an impact's new semi-major axis would be
overwritten while its change in eccentricity persisted.

### Where the orbital energy goes

The track changes the orbital energy `E = -G M_star M_planet / (2 a)` but
deposits that energy nowhere: no tidal heating reaches the interior and the
energy balance of the planet does not include it. The helpfile column
`dEdt_orb` \[W\] records the rate the track implies,
`dE/dt = G M_star M_planet (da/dt) / (2 a^2)`, negative while the orbit
shrinks. It is zero for `none`, outside the migration window and for
`instant`, whose step releases its energy at a single time.

For `high_ecc` the rate is largest in magnitude at `time_migration`, where
it equals `2 dE / tau_migration`, with `dE = E(sma_final) - E(a_0) =
-(G M_star M_planet / 2) (1/sma_final - 1/a_0)` the whole energy change
(negative for inward migration), and it then decays as
`exp(-2 (t - time_migration) / tau_migration)`. The eccentricity step at
`time_migration` changes the orbital angular momentum instantly while
leaving the energy unchanged, since `a` is still `a_0` there.

### Visualizing the four parameterized regimes

Each regime was run as a dummy PROTEUS simulation and compared against the
closed form in `src/proteus/orbit/parameterized.py`:

![Parameterized orbital migration regimes](../assets/orbit/orbit_parameterized_migration.avif#only-light){ width="100%" }
![Parameterized orbital migration regimes](../assets/orbit/orbit_parameterized_migration_dark.avif#only-dark){ width="100%" }

Semi-major axis (top) and eccentricity (bottom) for the four regimes, with
`orbit.semimajoraxis = 2.0` au, `sma_final = 0.8` au, `time_migration = 1e3` yr and
`tau_migration = 1e4` yr. The dashed vertical line marks the migration epoch
and the shaded band spans one `tau_migration` after it. The dotted horizontal
lines in the top panel mark the starting and final orbits, `a_0 = orbit.semimajoraxis`
and `a_f = sma_final`.

### Response at the present rotation

How does the tidal torque change when the spin changes within an orbit step? At a spin-orbit resonance, the forcing frequency of one tidal mode is zero. The torque of this mode changes sign there and can hold the spin.

The Love number $k_2$ measures how much the planet deforms. Its loss, $-\mathrm{Im}(k_2)$, depends on the forcing frequency of each mode:

$$
\sigma = m\,\omega - k\,n
$$

Here, $\omega$ is the spin and $n$ is the orbital frequency, all in rad/s. The order $m$ and the harmonic $k$ name the mode.

With `obliqua`, `sp1d` keeps the Love numbers of the last `obliqua` call unless the frequency of a mode:

- was zero at the call and is not zero now;
- is not zero, but so small that the solver smooths the loss;
- differs by more than 2 % from its value at the call.

PROTEUS checks each point of the step. When a point fails, it takes the whole step again, with the loss as a function of frequency.

One extra `obliqua` call gives $k_2$ at 4 frequencies per factor of 10, and PROTEUS interpolates between them. Below the lowest sample, the loss is proportional to $\sigma$. Above the highest sample, it stays constant or falls. The loss is odd: $-\mathrm{Im}\,k_2(-\sigma) = \mathrm{Im}\,k_2(\sigma)$. The modes with $m = 0$ and $m = 2$ use the same values, because the models of `obliqua` do not include the rotation of the planet.

A planet with a magma ocean and an eccentricity of 0.1 settles at 1.06 orbital frequencies. A cold planet that spins down can stop at 1.5 instead.

Limits of a repeated step:

- `solid1d` loses its precision at low frequencies. PROTEUS starts at the lowest factor of 10 in frequency where the samples follow a relaxing body: with rising $\sigma$, the power $\sigma \times$ loss does not fall, and loss $/\,\sigma$ does not rise. It drops all samples below. If a loss maximum lies there, the loss at low $\sigma$ is too small.
- `solid1d` fails when viscosity $\times\,\sigma$ is below about $10^4$ Pa in a soft layer, for example in a mush below a magma ocean. PROTEUS then samples only the frequencies where this product is above $10^8$ Pa in every solid layer.
- With fewer than 2 good samples, PROTEUS keeps the Love numbers of the last call and writes a warning to the log. The spin can then miss a resonance.
- `solid1d-relax` needs about 1 minute.
- The samples can miss a narrow resonance of a fluid layer.
- A frequency below $10^{-12}\,n$ counts as zero. An Earth-size planet with a period of 9 days and a viscosity above $3 \times 10^{27}$ Pa s has its loss maximum below this value. A resonance then does not hold its spin.
- `Radau` replaces an explicit `orbit.solver.method`.
- The run stops when spin and orbit together change their angular momentum by more than $10^{-4}\,C w$, or gain more than $10^{-4}\,C w^2$ of energy, in 1 substep. Here, $C$ is the moment of inertia and $w$ the larger of $\omega$ and $n$. Both limits also include 100 times the tolerance of the solver in the orbit, which is about $10^{-6}$ of the change of the orbit. This matters for a small or distant planet, whose orbit can have $10^7$ times the angular momentum of its spin.

**Where this is checked.** [Validation of the tidal response](../Validation/orbit/response.md).

### Heat of a step of the star orbit

How much tidal heat does the mantle take in a step? It must take the energy that orbit and spin lose.

The interior solves its step before the orbit advances, so it cannot know this energy. The heating rate of the last `obliqua` call is a poor estimate: a magma ocean that starts at 1.5 orbital frequencies can lose its extra spin in less than 1 step. PROTEUS therefore first tries the orbit step on a copy. The interior then heats with the constant power $P$ in W:

$$
P = \frac{\max(E_\mathrm{trial} + D,\ 0)}{\max(\Delta t,\ t_\mathrm{lag})}
$$

- $\Delta t$ is the planned interior step in s.
- $t_\mathrm{lag}$ is the time in s by which the interior is behind the orbit. It is zero for Aragog. SPIDER starts a run 1 yr behind and falls back further after a failed solve.
- $E_\mathrm{trial}$ is the energy in J that orbit and spin lose in the trial. The trial covers the part of the step that the orbit has not made yet, $\max(\Delta t - t_\mathrm{lag},\ 0)$.
- $D$ is the heat in J that the mantle must still take from earlier steps. With a lag of 4 yr, a step of 1 yr takes a quarter of $D$.

The heat keeps the depth profile of the last `obliqua` call. If that call gave no heat, each kg takes the same power. When a solver fails and tries a shorter step, PROTEUS plans the heat again for that step.

The interior can stop early or fail. After the real step, PROTEUS adds the energy $E$ that orbit and spin lost, and subtracts the heat $Q$ that the interior took, both in J:

$$
D \leftarrow D + E - Q
$$

The column `tidal_heat_owed` records $D$. If $D$ is negative, the mantle took too much heat. It then takes less, or none, until the orbit has lost as much. The tide never cools the mantle.

When `obliqua` cannot sample the response, the step repeats with the Love numbers of the last call. $E$ is then the integral of the tidal power over the step. The difference of the orbital energies before and after the step is too coarse for a weak tide. For an Earth-mass planet at 0.05 au from the Sun, the last digit of $a$ that the computer stores stands for about $7\times10^{18}$ J.

**Where this is checked.** [Energy balance of a despinning planet](../Validation/orbit/response.md#energy-balance-of-a-despinning-planet).

### Limits of the planned heat

- PROTEUS plans the heat only for `sp1d` with `obliqua`, `interior_energetics.heat_tidal = true`, and Aragog or SPIDER. Other combinations keep the heat of the `obliqua` call for the whole step. So does a step whose trial covers no time while $D$ is zero, as at the start of a SPIDER run.
- The run stops if the trial breaks a conservation law or if `obliqua` fails in it.
- A new structure can change the radius of the planet between the interior step and the orbit step. The orbit then loses the energy of the new radius, and the difference goes into $D$.
- The mantle takes the mean power of the planned step. If the interior stops early many times in a row, as SPIDER does at a fast change of the surface temperature, this mean can stay far from the present power. The difference waits in $D$, which falls over about 1 planned step length.
- After a failed solve, SPIDER can stay behind the model time for many steps; see [Which interval supplies the heat?](#which-interval-supplies-the-heat). Each step then takes a part of $D$, and the rest waits until SPIDER catches up.
- After a giant impact, the orbit step uses the response of the molten mantle, but the interior has already taken the heat of the mantle before the impact. The difference goes into $D$.

## Planet-satellite models (`orbit.planet_satellite_model`)

| Model | Evolves | Reference | Notes |
|---|---|---|---|
| `ps0d` | `semimajorax_sat`, `axial_period` | Zahnle et al. (2015)[^cite-zahnle2015] | Circular orbit with reduced mass. Only the planet dissipates heat. |
| `ps1d` | `axial_period`, `axial_period_sat`, `semimajorax_sat`, `eccentricity_sat`, `plan_sat_am` | Correia & Valente (2022)[^cite-correia2022] | Same vectorial approach as `sp1d`, extended to track both planet-raised and satellite-raised tidal contributions separately. Requires satellite-side Love-numbers (see below). |
| `ps1d_evec` | Everything `ps1d` evolves, plus `evection_angle` | `ps1d` physics plus Rufu & Canup (2020)[^cite-rufu2020] evection-resonance terms | Adds a J2-driven apsidal-precession term and a resonant forcing term. See [Evection resonance](#evection-resonance-ps1d_evec) below. |

### How heat changes a circular orbit

How can tides heat a planet while its moon moves outwards?
The planet loses more spin energy than the moon gains in orbital energy.

In `ps0d` the spin axis is perpendicular to the orbit.
The masses of the planet and moon are $M$ (`M_planet`) and $m$ (`M_sat`) in kg. Both stay fixed during a tidal step. Between steps, the [planet mass can change](#how-a-change-in-planet-mass-affects-the-moon).
Their separation is $a$ (m) and their reduced mass is $\mu=Mm/(M+m)$.
The mean motion is $n=\sqrt{G(M+m)/a^3}$ (rad/s).
The moon feels the gravity of the whole planet, including the volatiles dissolved in magma. With a dry mantle, `M_int` excludes this volatile inventory.
The reported `orbital_period_sat` is $2\pi/n$ in seconds. Compute it with `M_planet_ps0d`, the mass at the orbital advance. Escape or outgassing can change `M_planet` later in the same row.

Let $I$ be the planet's moment of inertia (`C_int`, kg m²) and $\Omega$ its spin rate (rad/s).
The moon's spin does not enter the total angular momentum `plan_sat_am`.
With orbital angular momentum $h=\mu n a^2$, the total during a tidal step is $L=I\Omega+h$.
At fixed $I$, each unit of angular momentum that the orbit gains costs the spin $\Omega$ units of energy.
The orbit receives $n$ units. The difference heats the planet.
For a tidal power $P$ (`Q_tidal_W`, W) from the interior, the rates of change are

$$
\dot h=\frac{P}{\Omega-n},\qquad \dot\Omega=-\frac{\dot h}{I},\qquad \dot a=\frac{2a\dot h}{h}.
$$

This follows the minus sign in Zahnle et al. (2015), [manuscript Eq. 27](https://arxiv.org/pdf/1508.01467#page=17).
Korenaga (2023)[^cite-korenaga2023] prints a plus in Eq. 58. Both papers use $m$ in place of $\mu$.

For positive power the orbit expands when $\Omega>n$ and shrinks when $\Omega<n$.
A step that reaches synchronism stops with status 26. At zero power there is no tidal torque, but a change in $I$ can change the day at fixed $I\Omega$.
See the [circular example](../Tutorials/orbit_tides.md#circular-orbit) and [energy check](../Validation/orbit/satellite.md#where-the-spin-energy-goes).

### How a change in planet mass affects the moon

How does the orbit change when the planet slowly loses mass?
The moon moves outwards even without tides.

A slow isotropic wind gives the planet no thrust. Gravity acts along the line between the bodies, so the specific orbital angular momentum $j=h/\mu$ stays constant.
For a circular orbit $j^2=G(M+m)a$. Veras et al. (2011)[^cite-veras2011] give the expansion law in Eq. 18.

In the initial loops, the configured distance refers to the mass before outgassing.
Before each tidal advance, `ps0d` compares the current mass $M_1$ with the mass $M_0$ at the last accepted orbit (`M_planet_ps0d`).
The subscripts 0 and 1 denote the states before and after the mass change, with the lunar mass fixed.
The separation $a$ (m) and the total angular momentum $L$ (kg m²/s) change according to

$$
a_1=a_0\frac{M_0+m}{M_1+m},\qquad L_1=L_0+(\mu_1-\mu_0)j.
$$

The gas carries away orbital angular momentum. The model omits the spin angular momentum that the gas takes from the planet.

- The orbit adjusts even at zero power or when the interior skips a step. Only a step with positive tidal work must stop at synchronism.
- A numerical change in the mass estimate affects the distance in the same way as a physical change.
- The same rule applies to mass gains, including those from impacts. It does not model the impulse of a collision.

**Where this is checked.** See the [comparison with two-body motion](../Validation/orbit/satellite.md#slow-loss-of-planet-mass).

### Satellite tides from a spectrum

The models `ps1d` and `ps1d_evec` use the tidal responses of both bodies to evolve the separation, the orbital eccentricity and both spin rates.

??? note "ps1d in a nutshell - Correia & Valente (2022)"
    The same Hansen-coefficient decomposition as `sp1d`, but with two
    dissipating bodies instead of one: both the planet's and the
    satellite's tidal responses pull on the shared orbit, so each of
    their spins, the semi-major axis, and the eccentricity all evolve
    together, coupled through one exchange of angular momentum.

??? note "ps1d_evec in a nutshell - Rufu & Canup (2020)"
    As a moon recedes by tides, the precession of its perigee (the
    closest point of its orbit) slows. When the precession period equals
    1 year, the moon can be captured into the evection resonance with
    the Sun, and the solar torque raises its eccentricity.

    Rufu & Canup (2020) ask whether this can remove the excess angular
    momentum of a giant impact that leaves about 2 times the present
    Earth-Moon value or more. The Moon soon leaves the resonance itself,
    which removes little angular momentum. It can then enter a
    quasi-resonance. There the resonance angle no longer librates
    (swings about one value). The solar torque still keeps the
    eccentricity above a minimum value, and angular momentum moves from
    the Earth-Moon pair to Earth's orbit around the Sun. The final
    angular momentum depends on when the quasi-resonance ends. When
    Earth's tidal dissipation increases as its mantle solidifies, the
    Moon leaves the quasi-resonance early, and the final angular
    momentum stays well above the Earth-Moon value.

    `ps1d_evec` adds 2 equations of Rufu & Canup (2020) to the `ps1d`
    model: the solar term of the eccentricity rate (Eq. 10) and the rate
    of the resonance angle φ (Eq. 11). φ is the angle between the
    perigee of the moon and the direction of the Sun, seen from the
    planet; the helpfile stores it as `evection_angle`. Eq. 11 has 3
    parts: the precession from the oblateness of the spinning planet,
    the apparent motion of the Sun, and the solar forcing. The solar
    forcing has a steady part and a part that oscillates with cos 2φ.
    PROTEUS keeps the steady part on at all times. It applies the
    oscillating solar terms, the cos 2φ part of Eq. 11 and the sin 2φ
    term of Eq. 10, only inside the resonance band (see [Evection
    resonance](#evection-resonance-ps1d_evec)). It also adds the tidal
    part of the precession to Eq. 11. In place of the time-lag tidal
    model of the paper, the planet tides come from the tidal module that
    `orbit.module` sets. The satellite tides come from the Obliqua
    lookup table (see [Satellite Love-number
    lookup](#satellite-love-number-lookup-obliqua-only)).

!!! warning "Satellite Love-number lookup"
    Both `ps1d` and `ps1d_evec` need the satellite's own Love-number spectrum as a
    function of forcing frequency, which only `orbit.module='obliqua'` can
    supply (via [`LN_from_lookup`](#satellite-love-number-lookup-obliqua-only)).
    Using `ps1d`/`ps1d_evec` unconditionally populates the satellite's tidal
    parameters in `tides_o` through Obliqua's `lookup_from_interior` at the 
    start of the run.

!!! warning "Length of the model step"
    `ps1d` and `ps1d_evec` keep the Love numbers of the last tidal call for a whole
    model step. A satellite that starts with a synchronous spin has no loss in its
    mode $m = k = 2$ at this call, so nothing holds the spin while the other modes
    accelerate it. For a moon at 3.5 planet radii with an eccentricity of 0.05, the spin
    goes to 1.5 orbital frequencies in 1 step of 1 yr and returns in the next one. With
    steps of 0.1 yr it stays within 0.3 % of 1. The eccentricity then falls to 0.0003 in
    2 yr, against 0.027 with the long steps. The separation differs by less than 0.5 %.
    Use short steps (`params.dt.maximum`) while the eccentricity of the satellite is high.

## Compatibility between orbit models and tidal modules

The star-planet model `sp0d` reads the scalar `Imk2`.
The circular satellite model `ps0d` reads the tidal power `Q_tidal_W` from the interior.
With Obliqua or LovePy, set `orbit.perturber = "satellite"` so that the power comes from tides raised by the moon.
LovePy assumes synchronous rotation and gives zero tidal heat on a circular orbit.
Use Obliqua to calculate the heat from asynchronous rotation.
The spectral models read the response at each frequency from `tides_o`.

**What each tidal module provides:**

| `orbit.module` | `Imk2` | `tides_o` | `hf_row['Q_tidal_W']` |
|---|---|---|---|
| `dummy` | Yes | No | Yes |
| `lovepy` | Yes | Yes | yes |
| `obliqua` | Yes, only when `orbit.obliqua.n == [2]` (`0.0` otherwise) | Yes, planet always, satellite too when `orbit.perturber='satellite'` | yes |

**What each orbit model reads:**

| Model | Reads | Compatible `orbit.module` |
|---|---|---|
| `sp0d` | `hf_row['Imk2']` | `dummy`, `lovepy`, `obliqua` (requires `orbit.obliqua.n == [2]`) |
| `sp1d` | `tides_o`, (`primary='planet', perturber='star'`) | `lovepy`, `obliqua` |
| `parameterized` | -- | none (`orbit.module = 'none'` is required) |
| `ps0d` | `hf_row['Q_tidal_W']` | `dummy`, or `lovepy` and `obliqua` with `orbit.perturber = 'satellite'` |
| `ps1d` | `tides_o`, (both `primary='planet', perturber='satellite'` and `primary='satellite', perturber='planet'`) | `lovepy`, `obliqua` |
| `ps1d_evec` | Same as `ps1d`, plus `evection_angle` | `lovepy`, `obliqua` (Note that `lovepy` breaks down at high eccentricities, so it is not recommended for this case) |

!!! warning "Note on `*1d` models"
    `sp1d`, `ps1d`, and `ps1d_evec` are rejected at config load when
    `orbit.module` is not `'obliqua'` or `'lovepy'`. Prefer
    `orbit.module='obliqua'` for any `*1d` orbit model.

---

### Satellite Love-number lookup (Obliqua only)

Unlike the planet, whose interior structure evolves and is re-queried
every coupling step, the satellite's interior is treated as static for
the lifetime of a run. `orbit.obliqua.lookup_from_interior` builds a full
frequency-spectrum Love-number table once, from a fixed satellite
interior description (`orbit.satellite.love_number_sat`, a JSON initial
condition read by a simplified 0-D solid/fluid Obliqua configuration),
and writes it to a NetCDF file (`sat_tides.nc`). Alternatively, the user
can provide their own pre-computed table (`orbit.satellite.love_number_sat`, 
a NetCDF file), which will be used instead of the one generated by 
`lookup_from_interior`. Every subsequent coupling step, `LN_from_lookup` 
computes the satellite's own forcing frequencies from its current spin and
orbital state and interpolates the satellite's Love numbers from that fixed 
table (linear in frequency, per tidal degree). 

### Evection resonance (`ps1d_evec`)

Evection resonance happens when the perigee of a moon's orbit precesses
with the same period as the orbit of the planet around its star. Capture
into it can pump the satellite's eccentricity well above what tides
alone would produce. `ps1d_evec` uses a band detector to decide when the
satellite is in the resonance band around `a'_res`, which Rufu & Canup
(2020) define below their Eq. 11. Here `a'` is the semi-major axis of the
satellite divided by the Earth radius, and the relative distance is
`(a' - a'_res) / a'_res`. The satellite is in the band when the mean of
the last 2 relative distances is at most the margin in absolute value,
and each of the 2 is at most 1.5 times the margin in absolute value.
With the defaults, the detector uses a narrower margin to enter the band
(`orbit.solver.resonance_margin_enter`, default 0.10) than to leave it
(`orbit.solver.resonance_margin_exit`, default 0.50), to reduce
switching on and off at the band edge. Only inside the band does the
model apply the 2 oscillating solar terms: the `sin 2φ` term of the
eccentricity rate (Eq. 10) and the `cos 2φ` term of the rate of the
resonance angle φ (Eq. 11). The steady apsidal precession and the
evolution of φ are always on. With the 2 oscillating terms off,
`ps1d_evec` evolves the spins, the semi-major axis and the eccentricity
with the same equations as `ps1d`.

<div align="center">
<p align="center" style="margin-top: 10px; margin-bottom: 10px;">
<!-- Resize width here (e.g., 60%, 80%, or fixed pixel width like 500px) -->
<video width="100%" autoplay loop muted playsinline style="max-width: auto;">
<source src="../assets/orbit/evection_animation.webm" type="video/webm">
Your browser does not support the video tag.
</video>
<p align="center" style="max-width: 600px; margin: 0 auto 1.5rem; font-size: 0.85em; line-height: 1.5; text-align: justify;">
<b>Example evection-resonance episode.</b> The satellite starts outside
the resonance band, evolving freely; capture into the band locks the
evection angle to the resonant condition and pumps up the eccentricity;
escape from the band later returns the system to free, non-resonant
precession.
</p>
</div>

While in or near the band, two additional controls apply:

- **Rate cap** (`params.dt.evection_*`): bounds the next PROTEUS coupling
  step so the fractional change in `eccentricity_sat` stays near
  `evection_target_rel_de`, since Obliqua's own adaptive spectrum window
  is chosen once per step from the eccentricity at that step's start.
- **Growth limiter**: caps how fast the step size can grow relative to
  the previous step while inside the band, or for `evection_cooldown_iters`
  iterations after leaving it, so the coupling step does not snap back to
  its ordinary size the instant the band is exited.

Both are folded into the single exported column `evection_dt_cap_yr`,
which `interior_energetics.timestep.next_step` applies as one of several
caps on the next main-loop step.

**Reproducing capture and peak eccentricity** against Rufu & Canup (2020)
Figure 3 is validated in
[`tests/integration/test_slow_orbit_evection_ctl.py`](../../tests/integration/test_slow_orbit_evection_ctl.py)
(`@pytest.mark.slow`): the real `ps1d_evec` model, driven by a Mignard
constant-time-lag tidal spectrum, reproduces the paper's resonance-capture
timing window and peak-eccentricity location to better than 0.1% in
semi-major axis.

### The "three clocks"

Fine-grained diagnostics for `ps1d_evec` (`fine_evection_data.csv`)
distinguish three different notions of "step":

1. **PROTEUS main-loop clock**: one `evolve_orbit_satellite` call per
   coupling iteration, spanning `interior_o.dt` years.
2. **Solver clock**: the adaptive-substep controller's own internal
   `dt_yr` steps within one main-loop call (see below), and, within a
   single substep, `solve_ivp`'s own internal integration points.
3. **Storage clock**: how densely those solver-clock samples are written
   to disk. Every solver-clock sample is kept while inside the evection
   band; outside the band, samples are thinned to a target spacing
   (`orbit.solver.fine_csv_target_rel_dt`, a fraction of the current
   main-loop step) so the file does not grow unbounded over a long,
   quiescent run.

## Hansen coefficients

**Why does an eccentric orbit need more harmonics?** Most of the tide acts near closest approach. The shorter that passage, the more frequencies the model needs to describe it.

The models `sp1d`, `ps1d` and `ps1d_evec` split the tide into harmonics. The index $k$ counts cycles per orbit. A Hansen coefficient gives the amplitude of each harmonic. The order $m$ describes the variation with longitude. Order 0 has equal coefficients at $k$ and $-k$. Order 2 needs both signs separately.

- PROTEUS keeps a table of the harmonics with amplitudes of at least 0.001 in either order, plus two extra harmonics at each end. Between grid points the code interpolates linearly and includes both neighbours' ranges.
- Through eccentricity 0.9 the table stores both signs up to $|k|=460$. A higher eccentricity or a wider request extends the table to 0.95 and $|k|=1432$.
- Above 0.9 the Kepler solver bisects the interval that contains the root if a Newton step leaves it. The Fourier transform doubles in length until the outer half of the spectrum contains at most $10^{-13}$ of the spectral energy.
- The solver shortens a step that leaves the grid. An initial orbit outside the table raises `HansenRangeError`.

**Where this is checked.** The [Hansen tests](../Validation/orbit/hansen.md) check coefficients at selected grid points through eccentricity 0.95. They check interpolation at interval midpoints only above 0.9. For a uniform solid sphere at eccentricity 0.8785, a separate check gave 0.1356% more tidal power with interpolated coefficients than with a direct Fourier transform.

## Harmonics in the tidal response

**Which harmonics does Obliqua compute?** Only a limited range of $k$. Each harmonic costs one more solution for the interior.

- **Up to eccentricity 0.9**, Obliqua selects the range. It leaves out the two ends of the spectrum, where the sum of $(1+|k|)\,X_k^2$ over the coefficients $X_k$ is less than a millionth of the total at each end. The orbit step sums only the harmonics that Obliqua returns. For order 0 it also adds their mirror images at negative $k$. `sp0d` always uses the same three.
- **Above eccentricity 0.9**, `sp1d` (for the star orbit), `ps1d` and `ps1d_evec` (for the satellite orbit) also need weaker harmonics, which the table of the [Hansen coefficients](#hansen-coefficients) lists. PROTEUS asks Obliqua for all of them in each tidal call.
- **Near the [evection resonance](#evection-resonance-ps1d_evec)**, `ps1d_evec` forecasts the range that the satellite orbit will need, up to eccentricity 0.95, unless `orbit.obliqua.evection_padding_factor` is 0.
- **An integer** `orbit.obliqua.k_min` or `orbit.obliqua.k_max` replaces the choice of Obliqua. It can only widen a range that PROTEUS requests.
- **If the eccentricity rises** and a step above 0.9 needs harmonics that the response does not hold, PROTEUS runs Obliqua once more with the current interior and the last accepted orbit. This call asks for the range at eccentricity 0.95, from $k=-1062$ to 1432, or more if an integer `k_min` or `k_max` is wider. It changes the Love numbers only: with [planned heat](#heat-of-a-step-of-the-star-orbit), the mantle keeps the heating profile of the last call and takes the energy that orbit and spin lose in the step. Tides usually lower the eccentricity, and then the last response holds all of them.

**What can the range miss?** The range follows from the Hansen coefficients alone, not from the response of the planet. A solid planet has free oscillations with periods near one hour. If the forcing of a harmonic meets one of them, its Love number can rise by several orders of magnitude. A harmonic outside the range can then carry [part of the heat](../Validation/orbit/obliqua.md#harmonics-of-a-star-orbit-above-eccentricity-09). Wider bounds `orbit.obliqua.k_min` and `orbit.obliqua.k_max` can add such a harmonic. For `sp1d`, `ps1d` and `ps1d_evec` they must stay between -1432 and 1432, the ends of the table. The range at eccentricity 0.95 already reaches 1432, so there `k_max` cannot add a harmonic.

**Where this is checked.** The [harmonic range test](../Validation/orbit/obliqua.md#harmonics-of-a-star-orbit-above-eccentricity-09) checks that the requested range holds every harmonic of the `sp1d` step. For a constant time lag, this range leaves out less than a millionth of the tidal power.

## Adaptive substep controller

`sp1d`, `ps0d`, `ps1d`, and `ps1d_evec` all integrate through the same
accept/reject controller,
[`orbit.common.run_adaptive_orbit_substeps`](../../src/proteus/orbit/common.py).
For each attempted internal step it stages the tentative result, checks it 
for unphysical values (negative semi-major axis, eccentricity outside `[0, 1)`, 
non-finite spin) and for excessive relative change in tracked quantities 
(`orbit.solver.max_rel_*`), then either merges it in and grows the step, 
or discards it and shrinks the step (`orbit.solver.growth`/`shrink`).

For each call to the orbit integrator, Radau and LSODA can each evaluate the rates 250,000 times, including evaluations for numerical derivatives and retries at the table edge.
If one solver needs more evaluations, the other repeats the calculation once from the same state with the same tolerances.
If both exhaust their allowance, the adaptive controller rejects the step and reduces its duration.

The same call also keeps the planet's moment of inertia (`C_int`, from
[`interior_energetics.common.get_C_planet`](../../src/proteus/interior_energetics/common.py))
consistent with the live interior structure: rather than jumping to the
freshly computed value once per call (which would put a discontinuity in
any quantity that depends on the planet's spin rate, such as `ps1d_evec`'s
oblateness-driven precession), the controller ramps `C_int` linearly
across the call's accepted substeps, rescaling `axial_period` at each one
to conserve `C_int * Omega_p` (angular momentum).

### How tidal heat limits the interior step

With `ps0d`, the mantle can release enough tidal heat in one interior step to change the orbit appreciably.
PROTEUS estimates the power $P$ (W) from the current heat per unit mass and the mass of each mantle shell.
If a restart lacks shell masses, it uses the tidal power of the last row, `Q_tidal_W`.
Zero power imposes no time limit.

Let $x$ be the fractional change in orbital angular momentum $h$ after the [mass adjustment](#how-a-change-in-planet-mass-affects-the-moon).
At fixed inertia $I$, conservation of angular momentum gives $a'=a(1+x)^2$ and $\Omega'=\Omega-hx/I$.
In the direction of tidal transfer, find the first change that reaches either `orbit.solver.max_rel_da` in distance or `orbit.solver.max_rel_dOmega` in spin.
Use the change to synchronism if it comes first, so that the next step can use an updated power.
The estimated upper limit for the interior step is $0.9(E-E')/P$ seconds, even below `params.dt.minimum`.
Here $E-E'$ is the [mechanical energy loss](#how-heat-changes-a-circular-orbit) in joules at that limit. The factor 0.9 leaves a margin for changes in power and inertia.
The initial loops only set the orbit, so the limit applies from the first solve after them.
Near synchronism, a small energy difference can keep the step below the usual minimum for many successive steps.
If the estimated interval is too short to advance the model clock, the orbit solver checks the requested step for synchronism instead.

### Which interval supplies the heat?

After each accepted substep, `ps0d` checks the cumulative changes in $a$ and $I\Omega$.
The latter measures the fractional spin change due to tides alone.
If either limit is exceeded, the solver completes the interior step and logs the largest value of each change.
The sum of mechanical losses at fixed inertia must match the heat over the full interval to a relative tolerance of $10^{-4}$.
The heat budget excludes the work due to a change in inertia.

A skipped interior solve adds no heat, even if the table still shows the last power.
Aragog starts the next solve at the current model time.
SPIDER starts at the time inside its restart file, which can be earlier. This lag can last for many steps.
The orbit loses the heat produced between the actual start and end of the solve, from the first solve after the initial loops.
The column `ps0d_time_yr` records the interior time in years up to which the orbit has lost this heat.
With [planned heat](#heat-of-a-step-of-the-star-orbit), `sp1d` uses the same column. The column `ps0d_law` says which [rows use this time](../Reference/output.md#orbit-snapshots).
On resume from such a row, PROTEUS restarts SPIDER from the file of exactly that time, to one rounding unit.
It sets aside every later SPIDER file, because SPIDER restarts from the latest one.
If that file is missing or belongs to another step, the resume goes back to an earlier row, or stops if no row has its file.
Before each solve the run stops if the restart file does not match `ps0d_time_yr`, and after a failed solve if that solve changed the file.
The circular model stops if the moon reaches the surface (`R_int`) or if the spin reaches synchronism at positive power.

## Termination criteria

Orbital and rotational state feed three physical stopping conditions
(`params.stop.*`, checked in `utils.terminate`):

- **Disintegration** (`params.stop.disint`/`disint_sat`): the planet or
  satellite orbiting within its partner's Roche limit, or spinning faster
  than its breakup rate.
- **Satellite escape** (`params.stop.satellite`): the satellite's
  semi-major axis exceeding `sma_max`.

## Model selection guide

- Want a cheap, non-physical heat source for testing the interior's
  response to tides? `orbit.module = 'dummy'`, no evolution model.
- Want a self-consistent solid-body tidal response with minimal setup,
  spin-orbit synchronised, low eccentricity? `orbit.module = 'lovepy'`.
- Want the planet's orbit and spin to evolve self-consistently with its
  own interior structure, at arbitrary eccentricity? `orbit.module =
  'obliqua'`, `orbit.perturber = 'star'`, `orbit.star_planet_model =
  'sp1d'`.
- Want a fast, closed-form estimate of star-planet tidal circularisation 
  without resolving spin? `orbit.module.dummy` supplying `Imk2` plus 
  `orbit.star_planet_model = 'sp0d'`.
- Want a satellite's orbit (e.g. a moon) to evolve, including its own
  tidal response? `orbit.module = 'obliqua'`, `orbit.perturber =
  'satellite'`, `orbit.planet_satellite_model = 'ps1d'` (or `'ps0d'` for a
  cheaper, eccentricity-frozen estimate).
- Want to also study capture into, and eccentricity pumping by, the 
  evection resonance? `orbit.module = 'obliqua'`, `orbit.perturber =
  'satellite'`, `orbit.planet_satellite_model = 'ps1d_evec'`.

## Testing

- **Unit tests** (`tests/orbit/*.py`, `@pytest.mark.unit`) mock Julia
  calls for `lovepy`/`obliqua` and pin closed-form results for `sp0d`,
  `sp1d`, `ps0d`, `ps1d` against their source papers, each with a
  discrimination guard against the nearest plausible wrong formula (wrong
  exponent, wrong sign, or the wrong mass in a prefactor). Angular
  momentum conservation for `sp1d`/`ps1d` is checked directly, both as a
  raw total and as a targeted spin-vs-orbital exchange test sized to
  catch a bug the raw total alone would miss.
- **Slow/integration tests** (`tests/integration/test_slow_orbit_evection_ctl.py`,
  `@pytest.mark.slow`) run `ps1d_evec` and
  compare against the published Rufu & Canup (2020) evection trajectory.
- Per-source-file test inventories, references, and re-derivations are
  tracked under
  [`docs/Validation/orbit/`](../Validation/orbit/orbit.md): `orbit.py`,
  `satellite.py`, `wrapper.py`, `obliqua.py`.

---

**See also:** [Model description](model.md) | [Star and orbit configuration](../Reference/config/star_orbit.md) | [Execution and output configuration](../Reference/config/params.md) | [Validation: orbit](../Validation/orbit/orbit.md)

[^cite-vandijk2026]: M. R. van Dijk, H. Nicholls, T. Lichtenberg, *[Onset of Habitable Conditions on the Hadean Earth Set by Feedback between Tides and Greenhouse Forcing](https://doi.org/10.3847/psj/ae5928)*, The Planetary Science Journal, 7, 94, 2026. [SciX](https://scixplorer.org/abs/2026PSJ.....7...94V/abstract).

[^cite-nicholls2025]: H. Nicholls, C. M. Guimond, H. C. F. C. Hay, R. D. Chatterjee, T. Lichtenberg, R. T. Pierrehumbert, *[Self-limited tidal heating and prolonged magma oceans in the L 98-59 system](https://doi.org/10.1093/mnras/staf1167)*, Monthly Notices of the Royal Astronomical Society, 541, 2566-2584, 2025. [SciX](https://scixplorer.org/abs/2025MNRAS.541.2566N/abstract).

[^cite-driscoll2015]: P. E. Driscoll, R. Barnes, *[Tidal Heating of Earth-like Exoplanets around M Stars: Thermal, Magnetic, and Orbital Evolutions](https://doi.org/10.1089/ast.2015.1325)*, Astrobiology, 15, 739-760, 2015. Preprint [arXiv:1509.07452](https://arxiv.org/abs/1509.07452). [SciX](https://scixplorer.org/abs/2015AsBio..15..739D/abstract).

[^cite-correia2022]: A. C. M. Correia, E. F. S. Valente, *[Tidal evolution for any rheological model using a vectorial approach expressed in Hansen coefficients](https://doi.org/10.1007/s10569-022-10079-3)*, Celestial Mechanics and Dynamical Astronomy, 134, 24, 2022. [SciX](https://scixplorer.org/abs/2022CeMDA.134...24C/abstract).

[^cite-zahnle2015]: K. J. Zahnle, R. Lupu, A. Dobrovolskis, N. H. Sleep, *[The tethered Moon](https://doi.org/10.1016/j.epsl.2015.06.058)*, Earth and Planetary Science Letters, 427, 74-82, 2015.

[^cite-korenaga2023]: J. Korenaga, *[Rapid solidification of Earth’s magma ocean limits early lunar recession](https://doi.org/10.1016/j.icarus.2023.115564)*, Icarus, 400, 115564, 2023. [SciX](https://scixplorer.org/abs/2023Icar..40015564K/abstract).

[^cite-rufu2020]: R. Rufu, R. M. Canup, *[Tidal Evolution of the Evection Resonance/Quasi-Resonance and the Angular Momentum of the Earth-Moon System](https://doi.org/10.1029/2019je006312)*, Journal of Geophysical Research: Planets, 125, e2019JE006312, 2020. [SciX](https://scixplorer.org/abs/2020JGRE..12506312R/abstract).

[^cite-postolec2026]: E. Postolec, T. Lichtenberg, J. K. Teske, H. Nicholls, M. Attia, A. Piette, L. Dang, N. L. Wallack, M. Plotnykov, A. McGinty, S. Boucher, B. Peng, D. Valencia, *[Evolutionary pathways toward survival of a thick CO2- or SO2-rich atmosphere on the lava world TOI-561 b](https://doi.org/10.48550/arXiv.2609.03144)*, arXiv:2609.03144, 2026. Submitted to The Astrophysical Journal. [SciX](https://scixplorer.org/abs/2026arXiv260903144P/abstract).

[^cite-veras2011]: D. Veras, M. C. Wyatt, A. J. Mustill, A. Bonsor, J. J. Eldridge, *[The great escape: how exoplanets and smaller bodies desert dying stars](https://doi.org/10.1111/j.1365-2966.2011.19393.x)*, Monthly Notices of the Royal Astronomical Society, 417, 2104-2123, 2011. [SciX](https://scixplorer.org/abs/2011MNRAS.417.2104V/abstract).
