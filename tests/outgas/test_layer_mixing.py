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
    melt_mass: float | None = None,
):
    """Record after a first-sight step on ``x`` and a step of ``years`` to ``x_now``.

    The mesh cannot drain, so the second step changes the record by crystal growth and
    mixing alone. Returns the record and step with a uniform eddy diffusivity ``kappa``
    [m2 s-1] and an ocean of ``melt_mass`` [kg] (``None``: held fixed), and those
    without mixing.
    """
    kw = _stiff_kwargs(_N)
    vol = dict(concentration={'H2O': _C}, partition={'H2O': _D}, liquid={'H2O': liquid})
    first, _ = advance_record(None, time_prev=0.0, time_now=0.0, melt_fraction=x, **vol, **kw)
    x_now = x if x_now is None else x_now
    args = dict(time_prev=0.0, time_now=years, melt_fraction=x_now, **vol, **kw)
    mixed, step = advance_record(
        first, eddy_diff=np.full(_N + 1, kappa), melt_mass=melt_mass, **args
    )
    plain, plain_step = advance_record(first, **args)
    return mixed, step, plain, plain_step


@pytest.mark.reference_pinned
def test_a_cosine_mode_decays_at_the_diffusion_rate():
    """A cosine profile of the mass fraction in a mush layer with closed ends decays as
    ``exp(-kappa pi^2 t / L^2)`` (the Neumann eigenmode of the diffusion equation in a plane
    sheet; Crank 1975, The Mathematics of Diffusion). A shell 100 km thick at 1e9 m radius is
    flat to 1e-4. After ``t = L^2 / (pi^2 kappa)`` the amplitude is ``exp(-1)`` within the
    backward-Euler error ``lambda dt / 2`` of 1000 steps, and the mass is conserved to
    round-off. Discrimination: a step that dropped the ``r^2`` area or used the node mass
    for the density would change the rate by orders of magnitude."""
    n, thickness, kappa = 100, 1.0e5, 1.0
    r, centre, volume, mass = _shell(n, 1.0e9, thickness)
    g = face_conductance(r, centre, mass, volume, np.full(n + 1, kappa))
    mode = np.cos(np.pi * (centre - r[0]) / thickness)
    c = 1.0e-3 * (1.0 + 0.01 * mode)
    totals = (mass * c)[:, None]
    phase = np.full(n, PHASE_MUSH)
    t_end, steps = thickness**2 / (np.pi**2 * kappa), 1000
    for _ in range(steps):
        totals, _ = mix_layer_totals(
            totals, phase, mass, g, np.ones((n, 1)), [0.0], np.inf, t_end / steps
        )
    c_end = totals[:, 0] / mass
    amplitude = np.sum((c_end - c_end.mean()) * mode) / np.sum(mode**2) / 1.0e-5
    assert amplitude == pytest.approx(np.exp(-1.0), rel=2e-3)
    assert np.sum(totals) == pytest.approx(np.sum(mass * c), rel=1e-12)


@pytest.mark.reference_pinned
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
    out, conc = mix_layer_totals(totals, phase, mass, g, factor, [_C], np.inf, dt)
    assert conc[0] == _C
    expected = (mass[0] * 2.0e-4 + g[1] * dt * ocean[1, 0]) / (mass[0] + g[1] * dt)
    assert out[0, 0] / mass[0] == pytest.approx(expected, rel=1e-12)
    assert out[1, 0] == totals[1, 0]
    long, _ = mix_layer_totals(totals, phase, mass, g, factor, [_C], np.inf, 1.0e9 * dt)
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
    out, _ = mix_layer_totals(totals, phase, mass, g, np.ones((5, 1)), [5.0e-4], np.inf, 1.0e15)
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
        out, _ = mix_layer_totals(
            mass[:, None] * c, phase, mass, g, factor, [1e-3, 1e-3], np.inf, dt
        )
        out = out / mass[:, None]
        low = np.minimum(c[:9].min(axis=0), 1.0e-3)
        high = np.maximum(c[:9].max(axis=0), 1.0e-3)
        assert np.all(out[:9] >= low * (1.0 - 1e-12))
        assert np.all(out[:9] <= high * (1.0 + 1e-12))


@pytest.mark.reference_pinned
def test_the_ocean_gives_what_the_mush_takes_within_the_step():
    """One mush node at the core-mantle boundary under a liquid node of melt fraction 0.8,
    with an ocean of melt mass ``M`` at concentration ``C``. Backward Euler of
    ``m dc/dt = G (C a - c)`` and ``M dC/dt = -G (C a - c)``, with ``a = 0.8 + 0.2 D``, is
    the 2x2 system solved here by Cramer's rule. The mass ``m c + M C`` is conserved to
    round-off, and after many relaxation times the node and the ocean share it at
    ``c = C a``. Discrimination: an ocean held fixed keeps ``C`` and takes in mass."""
    r, centre, volume, mass = _shell(2, 5.0e6, 2.0e5)
    g = face_conductance(r, centre, mass, volume, np.full(3, 5.0))
    phase = np.array([PHASE_MUSH, PHASE_LIQUID])
    factor = ocean_factor(np.array([0.3, 0.8]), [_D])
    a, m, big_m = factor[1, 0], mass[0], 0.5 * mass[0]
    c0 = 2.0e-4
    totals = np.array([[c0 * m], [7.0e17]])
    dt = m / g[1]
    out, conc = mix_layer_totals(totals, phase, mass, g, factor, [_C], big_m, dt)
    k = g[1] * dt
    det = (m + k) * (big_m + k * a) - k * k * a
    c_new = (m * c0 * (big_m + k * a) + k * a * big_m * _C) / det
    conc_new = (big_m * _C * (m + k) + k * m * c0) / det
    assert out[0, 0] / m == pytest.approx(c_new, rel=1e-12)
    assert conc[0] == pytest.approx(conc_new, rel=1e-12)
    assert out[0, 0] + big_m * conc[0] == pytest.approx(m * c0 + big_m * _C, rel=1e-13)
    assert out[1, 0] == totals[1, 0]
    long, conc_long = mix_layer_totals(totals, phase, mass, g, factor, [_C], big_m, 1.0e9 * dt)
    conc_eq = (m * c0 + big_m * _C) / (m * a + big_m)
    assert conc_long[0] == pytest.approx(conc_eq, rel=1e-8)
    assert long[0, 0] / m == pytest.approx(conc_eq * a, rel=1e-8)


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
    first, conc = mix_layer_totals(totals, phase, mass, g, factor, [_C], big_m, 1.0e20)
    uptake = first[:3, 0].sum()
    assert 0.0 < uptake < held
    np.testing.assert_allclose(first[:3, 0] / mass[:3], conc[0], rtol=1e-9)
    second, _ = mix_layer_totals(first, phase, mass, g, factor, conc, big_m, 1.0e20)
    assert abs(second[:3, 0].sum() - uptake) < 1.0e-9 * uptake

    fixed, _ = mix_layer_totals(totals, phase, mass, g, factor, [_C], np.inf, 1.0e20)
    taken = min(fixed[:3, 0].sum(), held)
    assert taken == held
    back, _ = mix_layer_totals(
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
    """With an ocean of 1e19 kg of melt and a step far longer than the mixing time, the
    three mush nodes and the ocean end at one mass fraction ``C'``, from what the mush held
    after the drainage and what the melt still held after this step's burials:
    ``C' = (mush + M C_0) / (m_mush + M)``. The step reports exactly the mush's gain, below
    what the ocean held, and caps nothing."""
    ocean = 1.0e19
    mixed, step, plain, plain_step = _mix(kappa=1.0e3, years=1.0e9, melt_mass=ocean)
    mass = _stiff_kwargs(_N)['mass']
    mush = plain.species_profile('H2O')[1:4].sum()
    start = _C * (1.0e21 - plain_step.moved_kg['H2O']) / 1.0e21
    conc = (mush + ocean * start) / (mass[1:4].sum() + ocean)
    np.testing.assert_allclose(mixed.species_profile('H2O')[1:4] / mass[1:4], conc, rtol=1e-8)
    assert step.mixed_kg['H2O'] == pytest.approx(ocean * (start - conc), rel=1e-8)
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
