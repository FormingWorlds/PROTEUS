"""Eddy mixing of the buried volatiles in ``proteus.outgas.layer_mixing``.

The mush of the layer scheme mixes the total mass of each species, as a mass fraction of
the node mass, with its mush neighbours and with the liquid nodes next to the layer,
backward Euler over the coupling step (Miyazaki 2026, Eq. 8, mixing term). The record
helpers come from ``test_node_record.py``. See ``docs/How-to/testing.md`` and
``docs/Explanations/test_framework.md`` for the test framework.
"""

from __future__ import annotations

import numpy as np
import pytest

from proteus.outgas.layer_drainage import PHASE_LIQUID, PHASE_MUSH, PHASE_SOLID, node_geometry
from proteus.outgas.layer_mixing import face_conductance, mix_layer_totals, ocean_factor
from proteus.outgas.node_record import advance_record

from .test_node_record import _stiff_kwargs

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

_N = 6
_C = 1.0e-3  # melt concentration of water [kg kg-1]
_D = 0.0017  # crystal/melt partition coefficient of water [1]
# A solid node at the core-mantle boundary, three mush nodes, two liquid nodes.
_X = np.array([0.0, 0.3, 0.3, 0.3, 1.0, 1.0])


def _shell(n: int, r0: float, thickness: float, rho: float = 4000.0):
    """Node boundaries, centres, volumes and masses of ``n`` equal shells."""
    r = np.linspace(r0, r0 + thickness, n + 1)
    volume, _, centre = node_geometry(r)
    return r, centre, volume, rho * volume


def _mix(
    x=_X,
    *,
    x_now=None,
    kappa: float = 1.0,
    years: float = 1.0e3,
    liquid: float = 1.0e21,
    ocean_melt: float | None = None,
):
    """Record after a first-sight step on ``x`` and a step of ``years`` to ``x_now``.

    The mesh cannot drain, so the second step changes the record by crystal growth and
    mixing alone. Returns the record and step with a uniform eddy diffusivity ``kappa``
    [m2 s-1] and an ocean of ``ocean_melt`` [kg] (``None``: held fixed), and those
    without mixing.
    """
    kw = _stiff_kwargs(_N)
    vol = dict(concentration={'H2O': _C}, partition={'H2O': _D}, liquid={'H2O': liquid})
    first, _ = advance_record(None, time_prev=0.0, time_now=0.0, melt_fraction=x, **vol, **kw)
    x_now = x if x_now is None else x_now
    args = dict(time_prev=0.0, time_now=years, melt_fraction=x_now, **vol, **kw)
    mixed, step = advance_record(
        first, eddy_diff=np.full(_N + 1, kappa), ocean_melt=ocean_melt, **args
    )
    plain, plain_step = advance_record(first, **args)
    return mixed, step, plain, plain_step


def _decay(kappa, mode, rate: float, n: int, thickness: float, times: np.ndarray):
    """Mass fraction of a closed mush layer that starts at ``1e-3 (1 + 0.01 mode)``.

    The layer is ``n`` nodes over ``thickness`` [m] on a sphere of 1e9 m, flat to 1e-4.
    ``kappa`` [m2 s-1] holds one value per face and ``rate`` [s-1] is the decay rate of the
    mode. Takes 1000 backward-Euler steps per ``1 / rate`` and returns the departure from
    1e-3 over 1e-5 at each of ``times``, in units of ``1 / rate``, and the relative change
    of the total mass.
    """
    r, centre, volume, mass = _shell(n, 1.0e9, thickness)
    g = face_conductance(r, centre, mass, volume, kappa)
    totals = (mass * 1.0e-3 * (1.0 + 0.01 * mode(((centre - r[0]) / thickness))))[:, None]
    start, phase, out, done = totals.sum(), np.full(n, PHASE_MUSH), [], 0
    for t in times:
        for _ in range(round(1000 * t) - done):
            totals, _, _ = mix_layer_totals(
                totals, phase, mass, g, np.ones((n, 1)), [0.0], np.inf, 1.0e-3 / rate
            )
        done = round(1000 * t)
        out.append((totals[:, 0] / mass - 1.0e-3) / 1.0e-5)
    return np.array(out), totals.sum() / start - 1.0


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_a_cosine_mode_decays_at_the_diffusion_rate(validation_plot):
    """A cosine profile of the mass fraction in a mush layer with closed ends decays as
    ``exp(-kappa pi^2 t / L^2)`` (the Neumann eigenmode of the diffusion equation in a plane
    sheet; Crank 1975, The Mathematics of Diffusion). A shell 100 km thick at 1e9 m radius is
    flat to 1e-4. Up to 2 decay times the amplitude follows the exponential within the
    backward-Euler error ``t / 2000`` of 1000 steps per decay time, and the mass is conserved
    to round-off. Discrimination: a step that dropped the ``r^2`` area or used the node mass
    for the density would change the rate by orders of magnitude."""
    n, thickness, kappa = 100, 1.0e5, 1.0

    def mode(z):
        return np.cos(np.pi * z)

    times = np.linspace(0.25, 2.0, 8)
    rate = np.pi**2 * kappa / thickness**2
    profiles, drift = _decay(np.full(n + 1, kappa), mode, rate, n, thickness, times)
    shape = mode((np.arange(n) + 0.5) / n)
    amplitude = profiles @ shape / np.sum(shape**2)
    np.testing.assert_allclose(amplitude, np.exp(-times), rtol=2e-3)
    assert abs(drift) < 1e-12

    def figure():
        import matplotlib.pyplot as plt

        fine = np.linspace(0.0, 2.0, 100)
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        ax.plot(fine, np.exp(-fine), '-', label='exp(-t / t_d)')
        ax.plot(times, amplitude, 'o', mfc='none', label='layer mixing')
        ax.set_xlabel('t / t_d')
        ax.set_ylabel('amplitude / initial amplitude')
        ax.legend(fontsize=8)
        fig.tight_layout()
        return fig

    validation_plot(figure, 'layer_mixing_cosine_mode')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_a_legendre_mode_decays_under_a_diffusivity_that_falls_with_height(validation_plot):
    """With ``kappa = kappa_0 (1 - z^2)`` over a closed layer, ``z`` the height over its
    thickness, the Legendre polynomial ``P_2(z)`` decays as ``exp(-6 kappa_0 t / L^2)``,
    since ``d/dz[(1 - z^2) dP_2/dz] = -6 P_2`` (Legendre's equation; Abramowitz & Stegun
    1964, Eq. 8.1.1). Every node follows it within 1e-3 of the initial amplitude up to 2
    decay times. Discrimination: the same diffusivity shifted by one face, up or down,
    misses the profile by more than 5 tolerances."""
    n, thickness, kappa_0, tol = 100, 1.0e5, 1.0, 1.0e-3

    def mode(z):
        return 0.5 * (3.0 * z**2 - 1.0)

    z_face, z = np.arange(n + 1) / n, (np.arange(n) + 0.5) / n
    kappa = kappa_0 * (1.0 - z_face**2)
    times = np.array([0.5, 1.0, 2.0])
    rate = 6.0 * kappa_0 / thickness**2
    exact = np.exp(-times)[:, None] * mode(z)
    profiles, drift = _decay(kappa, mode, rate, n, thickness, times)
    assert np.max(np.abs(profiles - exact)) < tol
    assert abs(drift) < 1e-12
    up = np.concatenate(([kappa[0]], kappa[:-1]))
    down = np.concatenate((kappa[1:], [0.0]))
    shifted = {
        name: _decay(k, mode, rate, n, thickness, times)[0]
        for name, k in (('up', up), ('down', down))
    }
    for profile in shifted.values():
        assert np.max(np.abs(profile - exact)) > 5.0 * tol

    def figure():
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4.5))
        for ax in (ax1, ax2):
            ax.set_xticks([0, 0.5, 1], ['0', '0.5', '1'])
        ax1.set_yticks([-0.2, 0, 0.2, 0.4])
        ax2.set_yticks([-0.01, 0], ['−0.01', '0'])
        for k, t in enumerate(times):
            ax1.plot(z[::5], exact[k][::5], '-', color=f'C{k}', label=f't = {t:g} t_d')
            ax1.plot(z[4::15], profiles[k][4::15], 'o', mfc='none', color=f'C{k}')
        ax1.set_xlabel('height / layer thickness')
        ax1.set_ylabel('(c - mean) / initial amplitude')
        ax1.legend(fontsize=8)
        ax2.axhspan(-tol, tol, color='0.5', alpha=0.25, zorder=0, label='tolerance')
        ax2.plot(z[::5], (profiles[1] - exact[1])[::5], '-', color='C1', label='layer mixing')
        for (name, profile), style in zip(shifted.items(), ('--', ':')):
            ax2.plot(
                z[::5],
                (profile[1] - exact[1])[::5],
                style,
                color='0.4',
                label=f'shifted {name}',
            )
        ax2.set_xlabel('height / layer thickness')
        ax2.set_ylabel('difference from exact at t_d')
        ax2.legend(fontsize=8)
        fig.tight_layout()
        return fig

    validation_plot(figure, 'layer_mixing_variable_diffusivity')


@pytest.mark.physics_invariant
def test_one_mush_node_relaxes_to_the_ocean_as_backward_euler():
    """A mush node at the core-mantle boundary under a liquid node takes
    ``c' = (m c + G dt c_L) / (m + G dt)``, the backward-Euler step of
    ``m dc/dt = G (c_L - c)``, and after many relaxation times the ocean value
    ``c_L = C [x + D (1 - x)]``. The liquid node keeps its mass."""
    r, centre, volume, mass = _shell(2, 5.0e6, 2.0e5)
    g = face_conductance(r, centre, mass, volume, np.full(3, 5.0))
    phase = np.array([PHASE_MUSH, PHASE_LIQUID])
    factor = ocean_factor(np.array([0.3, 0.8]), [_D])
    ocean = _C * factor
    assert ocean[1, 0] == pytest.approx(_C * (0.8 + _D * 0.2), rel=1e-14)
    totals = np.array([[2.0e-4 * mass[0]], [7.0e17]])
    dt = mass[0] / g[1]  # one relaxation time
    out, conc, _ = mix_layer_totals(totals, phase, mass, g, factor, [_C], np.inf, dt)
    assert conc[0] == _C
    expected = (mass[0] * 2.0e-4 + g[1] * dt * ocean[1, 0]) / (mass[0] + g[1] * dt)
    assert out[0, 0] / mass[0] == pytest.approx(expected, rel=1e-12)
    assert out[1, 0] == totals[1, 0]
    long, _, _ = mix_layer_totals(totals, phase, mass, g, factor, [_C], np.inf, 1.0e9 * dt)
    assert long[0, 0] / mass[0] == pytest.approx(ocean[1, 0], rel=1e-8)


@pytest.mark.physics_invariant
def test_solid_nodes_and_the_mantle_ends_pass_nothing():
    """A mush layer between the core-mantle boundary and a solid node keeps its mass and
    only evens out; the solid node, and the mush layer above it under the ocean, are
    separate. Nodes outside the mush keep their mass exactly."""
    r, centre, volume, mass = _shell(5, 4.0e6, 5.0e5)
    g = face_conductance(r, centre, mass, volume, np.full(6, 50.0))
    assert g[0] == 0.0
    assert g[-1] == 0.0
    phase = np.array([PHASE_MUSH, PHASE_MUSH, PHASE_SOLID, PHASE_MUSH, PHASE_LIQUID])
    totals = (mass * np.array([1.0, 3.0, 9.0, 2.0, 5.0]) * 1.0e-4)[:, None]
    out, _, _ = mix_layer_totals(
        totals, phase, mass, g, np.ones((5, 1)), [5.0e-4], np.inf, 1.0e15
    )
    # A step of 1e7 relaxation times conserves the layer's mass to the solve's round-off.
    assert out[0, 0] + out[1, 0] == pytest.approx(totals[0, 0] + totals[1, 0], rel=1e-9)
    even = (totals[0, 0] + totals[1, 0]) / (mass[0] + mass[1])
    np.testing.assert_allclose(out[:2, 0] / mass[:2], even, rtol=1e-6)
    assert out[2, 0] == totals[2, 0]
    assert out[4, 0] == totals[4, 0]
    assert out[3, 0] / mass[3] == pytest.approx(5.0e-4, rel=1e-6)


@pytest.mark.physics_invariant
def test_mixing_keeps_every_mass_fraction_within_its_neighbours_range():
    """Backward Euler on a diffusion matrix is monotone: from any non-negative profile no
    mush node leaves the range of the layer and its liquid neighbour, at any step length,
    and no mass turns negative."""
    rng = np.random.default_rng(1199)
    r, centre, volume, mass = _shell(12, 3.5e6, 2.8e6)
    g = face_conductance(r, centre, mass, volume, rng.uniform(0.0, 20.0, 13))
    phase = np.array([PHASE_MUSH] * 9 + [PHASE_LIQUID] * 3)
    c = rng.uniform(0.0, 2.0e-3, (12, 2))
    factor = np.ones((12, 2))
    for dt in (1.0e6, 1.0e12, 1.0e18):
        out, _, _ = mix_layer_totals(
            mass[:, None] * c, phase, mass, g, factor, [1e-3, 1e-3], np.inf, dt
        )
        out = out / mass[:, None]
        low = np.minimum(c[:9].min(axis=0), 1.0e-3)
        high = np.maximum(c[:9].max(axis=0), 1.0e-3)
        assert np.all(out[:9] >= low * (1.0 - 1e-12))
        assert np.all(out[:9] <= high * (1.0 + 1e-12))


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_ocean_gives_what_the_mush_takes_within_the_step(validation_plot):
    """One mush node at the core-mantle boundary under a liquid node of melt fraction 0.8,
    with an ocean of melt mass ``M`` at concentration ``C``. Backward Euler of
    ``m dc/dt = G (C a - c)`` and ``M dC/dt = -G (C a - c)``, with ``a = 0.8 + 0.2 D``, is
    the 2x2 system solved here by Cramer's rule, for steps of 0.01 to 1e4 relaxation times
    ``m / G``. ``G = 4 pi r^2 rho kappa / dr`` is written out here, with a diffusivity that
    differs at every face. The mass ``m c + M C`` is conserved to round-off, and after 1e9
    relaxation times the node and the ocean share it at ``c = C a``. Discrimination: an
    ocean held fixed keeps ``C`` and takes in mass."""
    r, centre, volume, mass = _shell(2, 5.0e6, 2.0e5)
    g = face_conductance(r, centre, mass, volume, np.array([7.0, 5.0, 3.0]))
    big_g = 4.0 * np.pi * 5.1e6**2 * 4000.0 * 5.0 / (centre[1] - centre[0])
    phase = np.array([PHASE_MUSH, PHASE_LIQUID])
    factor = ocean_factor(np.array([0.3, 0.8]), [_D])
    a, m, big_m = 0.8 + 0.2 * _D, mass[0], 0.5 * mass[0]
    c0 = 2.0e-4
    totals = np.array([[c0 * m], [7.0e17]])

    def cramer(steps, ocean):
        k = m * np.asarray(steps, dtype=float)
        det = (m + k) * (ocean + k * a) - k * k * a
        return (
            (m * c0 * (ocean + k * a) + k * a * ocean * _C) / det,
            (ocean * _C * (m + k) + k * m * c0) / det,
        )

    steps = np.logspace(-2.0, 4.0, 13)
    node, melt = [], []
    for step in steps:
        out, conc, exchange = mix_layer_totals(
            totals, phase, mass, g, factor, [_C], big_m, step * m / big_g
        )
        node.append(out[0, 0] / m)
        melt.append(conc[0])
        assert out[0, 0] + big_m * conc[0] == pytest.approx(m * c0 + big_m * _C, rel=1e-12)
        assert out[1, 0] == totals[1, 0]
        assert exchange[0].uptake[0] == pytest.approx(big_m * (_C - conc[0]), rel=1e-8)
    c_new, conc_new = cramer(steps, big_m)
    np.testing.assert_allclose(node, c_new, rtol=1e-10)
    np.testing.assert_allclose(melt, conc_new, rtol=1e-10)
    long, conc_long, _ = mix_layer_totals(
        totals, phase, mass, g, factor, [_C], big_m, 1.0e9 * m / big_g
    )
    conc_eq = (m * c0 + big_m * _C) / (m * a + big_m)
    assert conc_long[0] == pytest.approx(conc_eq, rel=1e-8)
    assert long[0, 0] / m == pytest.approx(conc_eq * a, rel=1e-8)
    fixed = (c0 + steps * a * _C) / (1.0 + steps)
    assert fixed[-1] > 1.3 * node[-1]

    def figure():
        import matplotlib.pyplot as plt

        fine = np.logspace(-2.0, 4.0, 200)
        c_line, conc_line = cramer(fine, big_m)
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        ax.plot(fine, a * conc_line / _C, '-', color='C0', label='ocean, exact step')
        ax.plot(steps, a * np.array(melt) / _C, 'o', mfc='none', color='C0', label='ocean')
        ax.plot(fine, c_line / _C, '-', color='C1', label='mush, exact step')
        ax.plot(steps, np.array(node) / _C, 's', mfc='none', color='C1', label='mush')
        ax.plot(steps, fixed / _C, ':', color='0.5', label='mush, ocean held fixed')
        ax.set_xscale('log')
        ax.set_xlabel('step length / (m / G)')
        ax.set_ylabel('mass fraction / C at the start')
        ax.set_ylim(0.1, 1.25)
        ax.legend(fontsize=8, loc='upper right', ncol=2)
        fig.tight_layout()
        return fig

    validation_plot(figure, 'layer_mixing_shared_ocean')


@pytest.mark.physics_invariant
def test_a_mush_larger_than_the_ocean_settles_without_swinging_back():
    """A mush layer of 30 times the ocean's melt mass, with a step far longer than its
    mixing time, the ocean's new concentration fed back as the next step's start. The
    first step takes up less than the ocean holds and leaves both at one mass fraction;
    the second moves nothing. With the ocean held fixed at the same start and the uptake
    capped at what it holds, the first step empties the ocean and the second, from an
    empty ocean, gives it all back: the swing of a coupled run before the ocean was
    solved with the mush."""
    r, centre, volume, mass = _shell(4, 4.0e6, 4.0e5)
    g = face_conductance(r, centre, mass, volume, np.full(5, 10.0))
    phase = np.array([PHASE_MUSH, PHASE_MUSH, PHASE_MUSH, PHASE_LIQUID])
    factor = np.ones((4, 1))
    big_m = mass[:3].sum() / 30.0
    totals = np.zeros((4, 1))
    held = big_m * _C
    first, conc, _ = mix_layer_totals(totals, phase, mass, g, factor, [_C], big_m, 1.0e20)
    uptake = first[:3, 0].sum()
    assert 0.0 < uptake < held
    np.testing.assert_allclose(first[:3, 0] / mass[:3], conc[0], rtol=1e-9)
    second, _, _ = mix_layer_totals(first, phase, mass, g, factor, conc, big_m, 1.0e20)
    assert abs(second[:3, 0].sum() - uptake) < 1.0e-9 * uptake

    fixed, _, _ = mix_layer_totals(totals, phase, mass, g, factor, [_C], np.inf, 1.0e20)
    taken = min(fixed[:3, 0].sum(), held)
    assert taken == held
    back, _, _ = mix_layer_totals(
        totals + fixed * taken / fixed[:3, 0].sum(),
        phase,
        mass,
        g,
        factor,
        [0.0],
        np.inf,
        1.0e20,
    )
    assert back[:3, 0].sum() < 1.0e-6 * held


@pytest.mark.parametrize(
    'kappa', [np.ones(4), np.array([1.0, -1.0, 1.0, 1.0, 1.0, 1.0]), np.full(6, np.nan)]
)
def test_an_eddy_diffusivity_off_the_node_boundaries_is_refused(kappa):
    """The diffusivity needs one non-negative, finite value per node boundary."""
    r, centre, volume, mass = _shell(5, 4.0e6, 5.0e5)
    with pytest.raises(ValueError, match='eddy diffusivity'):
        face_conductance(r, centre, mass, volume, kappa)
    assert face_conductance(r, centre, mass, volume, np.zeros(6)).sum() == 0.0


@pytest.mark.physics_invariant
def test_the_record_takes_up_from_the_ocean_what_the_step_reports():
    """Three mush nodes at a melt fraction of 0.3 hold about 0.3 C of water and mix with
    the liquid node above, at C. They take up water, the step reports it as mixed in and
    buried, and the record grows by exactly that. The solid and liquid nodes keep what
    they hold. Without a diffusivity the step is the drainage step bit for bit."""
    mixed, step, plain, plain_step = _mix()
    gain = mixed.trapped('H2O') - plain.trapped('H2O')
    assert step.mixed_kg['H2O'] > 0.0
    assert gain == pytest.approx(step.mixed_kg['H2O'], rel=1e-10)
    assert step.moved_kg['H2O'] == pytest.approx(
        plain_step.moved_kg['H2O'] + step.mixed_kg['H2O'], rel=1e-12
    )
    assert step.buried_kg['H2O'] == pytest.approx(
        plain_step.buried_kg['H2O'] + step.mixed_kg['H2O'], rel=1e-12
    )
    profile, base = mixed.species_profile('H2O'), plain.species_profile('H2O')
    np.testing.assert_array_equal(profile[[0, 4, 5]], base[[0, 4, 5]])
    # The node under the ocean gains most.
    assert np.all(np.diff(profile[1:4] - base[1:4]) > 0.0)

    still, still_step, _, _ = _mix(kappa=0.0)
    np.testing.assert_array_equal(still.species_profile('H2O'), base)
    assert still_step.moved_kg['H2O'] == plain_step.moved_kg['H2O']


@pytest.mark.physics_invariant
def test_a_long_step_brings_the_mush_to_the_ocean_and_keeps_its_split():
    """Over a step far longer than the mixing time, every mush node reaches the ocean
    mass fraction ``C``. Each node shares its gain between its pore melt and crystals
    as they held its mass, so the share in the pore melt is unchanged. The nodes
    cool from 0.3 to 0.25 in the step, so their crystals hold some water."""
    x_now = _X.copy()
    x_now[1:4] = 0.25
    mixed, _, plain, _ = _mix(x_now=x_now, kappa=1.0e3, years=1.0e9)
    mass = _stiff_kwargs(_N)['mass']
    assert np.all(plain.crystal['H2O'][1:4] > 0.0)
    np.testing.assert_allclose(mixed.species_profile('H2O')[1:4] / mass[1:4], _C, rtol=1e-6)
    before = plain.pore['H2O'][1:4] / plain.species_profile('H2O')[1:4]
    after = mixed.pore['H2O'][1:4] / mixed.species_profile('H2O')[1:4]
    np.testing.assert_allclose(after, before, rtol=1e-12)
    assert np.all(mixed.crystal['H2O'] >= 0.0)


@pytest.mark.physics_invariant
def test_the_uptake_is_capped_at_what_the_ocean_still_holds():
    """With 1e18 kg of water left in the melt, which this step's burials already drew
    on, the mush takes up only what remains and the species is reported as capped."""
    mixed, step, plain, plain_step = _mix(kappa=1.0e3, years=1.0e9, liquid=1.0e18)
    left = 1.0e18 - plain_step.moved_kg['H2O']
    assert step.mixed_kg['H2O'] == pytest.approx(left, rel=1e-10)
    assert 'H2O' in step.capped
    assert mixed.trapped('H2O') - plain.trapped('H2O') == pytest.approx(left, rel=1e-10)


@pytest.mark.physics_invariant
def test_the_record_and_the_ocean_end_at_one_mass_fraction():
    """With an ocean of 1e24 kg of melt, which holds the 1e21 kg of water at ``C``, and a step far longer than the mixing time, the
    three mush nodes and the ocean end at one mass fraction ``C'``, from what the mush held
    after the drainage and what the melt still held after this step's burials:
    ``C' = (mush + M C_0) / (m_mush + M)``. The step reports exactly the mush's gain, below
    what the ocean held, and caps nothing."""
    ocean = 1.0e24
    mixed, step, plain, plain_step = _mix(kappa=1.0e3, years=1.0e9, ocean_melt=ocean)
    mass = _stiff_kwargs(_N)['mass']
    mush = plain.species_profile('H2O')[1:4].sum()
    start = _C * (1.0e21 - plain_step.moved_kg['H2O']) / 1.0e21
    conc = (mush + ocean * start) / (mass[1:4].sum() + ocean)
    # G dt / m is about 1e8 to 1e9, so the solve's round-off reaches a few 1e-8.
    np.testing.assert_allclose(mixed.species_profile('H2O')[1:4] / mass[1:4], conc, rtol=1e-7)
    assert step.mixed_kg['H2O'] == pytest.approx(ocean * (start - conc), rel=1e-7)
    assert 0.0 < step.mixed_kg['H2O'] < ocean * start
    assert step.capped == plain_step.capped


def test_a_first_sight_step_does_not_mix():
    """A record seen for the first time has no step length to mix over."""
    kw = _stiff_kwargs(_N)
    vol = dict(concentration={'H2O': _C}, partition={'H2O': _D}, liquid={'H2O': 1.0e21})
    args = dict(time_prev=0.0, time_now=1.0e3, melt_fraction=_X, **vol, **kw)
    mixed, step = advance_record(None, eddy_diff=np.full(_N + 1, 1.0e3), **args)
    plain, plain_step = advance_record(None, **args)
    np.testing.assert_array_equal(mixed.species_profile('H2O'), plain.species_profile('H2O'))
    assert step.mixed_kg == {}
    assert step.moved_kg['H2O'] == plain_step.moved_kg['H2O']


@pytest.mark.physics_invariant
def test_a_closed_layer_mixes_without_exchange():
    """A mush layer between the core-mantle boundary and a solid node, and one whose face to
    the liquid conducts nothing, are closed: over 1e9 relaxation times they even out, keep
    their mass to 1e-14, and are not listed as exchanging. The open layer is listed alone,
    and the ocean loses what it takes up."""
    r, centre, volume, mass = _shell(6, 4.0e6, 6.0e5)
    kappa = np.array([50.0, 50.0, 50.0, 50.0, 50.0, 0.0, 50.0])
    g = face_conductance(r, centre, mass, volume, kappa)
    totals = (mass * np.array([1.0, 3.0, 9.0, 2.0, 7.0, 5.0]) * 1.0e-4)[:, None]
    ones, big_m, dt = np.ones((6, 1)), mass[5], 1.0e9 * mass[0] / g[1]
    phase = np.array(
        [PHASE_MUSH, PHASE_MUSH, PHASE_SOLID, PHASE_MUSH, PHASE_MUSH, PHASE_LIQUID]
    )
    out, conc, exchange = mix_layer_totals(totals, phase, mass, g, ones, [5e-4], big_m, dt)
    assert exchange == []
    assert conc[0] == pytest.approx(5e-4, rel=1e-15)
    for a, b in ((0, 2), (3, 5)):
        assert out[a:b].sum() == pytest.approx(totals[a:b].sum(), rel=1e-14)
        np.testing.assert_allclose(
            out[a:b, 0] / mass[a:b], totals[a:b].sum() / mass[a:b].sum(), rtol=1e-6
        )

    g = face_conductance(r, centre, mass, volume, np.full(7, 50.0))
    _, conc, exchange = mix_layer_totals(totals, phase, mass, g, ones, [9e-4], big_m, dt)
    assert [(layer.start, layer.stop) for layer in exchange] == [(3, 5)]
    assert exchange[0].uptake[0] == pytest.approx(big_m * (9e-4 - conc[0]), rel=1e-6)


def _step_from_pore(x, pore, *, liquid: float, ocean_melt: float, x_before=None):
    """A long mixing step from a record whose nodes hold ``pore`` [kg] of water.

    The mesh cannot drain, so nothing but remelting and mixing moves water.
    """
    kw = _stiff_kwargs(_N)
    x = np.asarray(x, dtype=float)
    before = x if x_before is None else np.asarray(x_before, dtype=float)
    first, _ = advance_record(None, time_prev=0.0, time_now=0.0, melt_fraction=before, **kw)
    first.pore['H2O'] = np.asarray(pore, dtype=float)
    conc = {'H2O': liquid / ocean_melt} if liquid > 0.0 else {}
    return first, *advance_record(
        first,
        time_prev=0.0,
        time_now=1.0e9,
        melt_fraction=x,
        concentration=conc,
        partition={'H2O': 0.0},
        liquid={'H2O': liquid},
        eddy_diff=np.full(_N + 1, 1.0e3),
        ocean_melt=ocean_melt,
        **kw,
    )


@pytest.mark.physics_invariant
def test_a_closed_layer_under_an_empty_ocean_still_mixes_and_returns_nothing():
    """Two closed mush nodes under a solid node, below an ocean that holds no water. They
    even out over the step and nothing counts as buried or returned, so the escape floor
    stays on. A round-off uptake against the empty ocean would cancel the mixing instead."""
    x = [0.3, 0.3, 0.0, 1.0, 1.0, 1.0]
    pore = [3.0e19, 1.0e19, 0.0, 0.0, 0.0, 0.0]
    _, mixed, step = _step_from_pore(x, pore, liquid=0.0, ocean_melt=3.0e23)
    np.testing.assert_allclose(mixed.species_profile('H2O')[:2], 2.0e19, rtol=1e-6)
    assert step.released_kg['H2O'] == 0.0
    assert step.buried_kg['H2O'] == 0.0
    assert step.moved_kg['H2O'] == 0.0


@pytest.mark.physics_invariant
def test_each_mush_layer_counts_its_own_uptake_or_return():
    """A mush node rich in water below the ocean and a poor one above it: the first returns
    water while the second takes up more. Both show, and their difference is the net move.
    With the three reservoirs at one mass fraction at the end, the poor node has gained and
    the rich node has lost what the step reports."""
    x = [0.3, 1.0, 1.0, 1.0, 1.0, 0.3]
    pore = np.array([2.0e20, 0.0, 0.0, 0.0, 0.0, 0.0])
    _, mixed, step = _step_from_pore(x, pore, liquid=6.0e20, ocean_melt=4.0e23)
    mass = _stiff_kwargs(_N)['mass'][0]
    even = 8.0e20 / (4.0e23 + 2.0 * mass)
    held = mixed.species_profile('H2O')
    np.testing.assert_allclose(held[[0, 5]] / mass, even, rtol=1e-6)
    assert step.released_kg['H2O'] == pytest.approx(2.0e20 - even * mass, rel=1e-5)
    assert step.buried_kg['H2O'] == pytest.approx(even * mass, rel=1e-5)
    assert step.buried_kg['H2O'] > step.released_kg['H2O'] > 0.0
    assert step.moved_kg['H2O'] == pytest.approx(held.sum() - pore.sum(), rel=1e-9)


@pytest.mark.physics_invariant
def test_the_water_of_a_remelted_node_mixes_into_the_mush_in_the_same_step():
    """The ocean holds no water when a mush node with 5e20 kg turns liquid. What it returns
    is in the ocean when the mixing starts, so the mush node left ends at the ocean's mass
    fraction, not at zero."""
    before = [0.3, 0.3, 1.0, 1.0, 1.0, 1.0]
    after = [0.3, 1.0, 1.0, 1.0, 1.0, 1.0]
    pore = [0.0, 5.0e20, 0.0, 0.0, 0.0, 0.0]
    _, mixed, step = _step_from_pore(
        after, pore, liquid=0.0, ocean_melt=5.0e23, x_before=before
    )
    mass = _stiff_kwargs(_N)['mass'][0]
    held = mixed.species_profile('H2O')[0]
    assert held / mass == pytest.approx(5.0e20 / (5.0e23 + mass), rel=1e-6)
    assert step.remelt_kg['H2O'] == pytest.approx(5.0e20, rel=1e-12)
    assert step.moved_kg['H2O'] == pytest.approx(held - 5.0e20, rel=1e-9)
