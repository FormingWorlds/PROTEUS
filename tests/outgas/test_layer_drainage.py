"""Unit tests for ``proteus.outgas.layer_drainage``.

The layer drainage drains the pore melt of every mush node of the
interior mesh into the node above. These tests exercise:

* the melt volume fraction of a node and its inverse, the trapped mass fraction,
* the liquid, mush and solid classification at its two thresholds,
* the node geometry of the spherical mesh,
* the face flux as the lesser of the permeability capacity and the melt that
  compaction supplies from below, against a direct evaluation of the recurrence,
* a single node against the drainage integral of the front scheme, under both
  separation buoyancies, and against the exponential decay of the
  compaction-limited branch,
* a uniform column against the analytic rarefaction of the kinematic wave,
* conservation of the melt of a column plus what leaves it,
* the matrix deformation time against the load above a node,
* the bound on the second Runge-Kutta stage: a nearly empty thin node passes
  on no more melt than it holds, a two-node layer conserves melt and carried
  mass over its parameter range, a repeated sub-step is shortened by the
  fraction over its share and the sub-steps after it at most double, and the
  stops and the guard of a drainage that cannot go on.

See ``docs/How-to/testing.md`` and ``docs/Explanations/test_framework.md``
for the test framework.
"""

from __future__ import annotations

import numpy as np
import pytest

from proteus.outgas import layer_drainage
from proteus.outgas.compaction import darcy_velocity, drainage_integral
from proteus.outgas.layer_drainage import (
    PHASE_LIQUID,
    PHASE_MUSH,
    PHASE_SOLID,
    classify_nodes,
    compaction_times,
    drain_mush_layers,
    mass_fraction_of_volume,
    melt_volume_fraction,
    mush_layer_fluxes,
    node_array,
    node_geometry,
    split_at_dense,
    thickest_mush_layer,
)
from proteus.utils.constants import secs_per_year

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

_R_SURF = 6.371e6
_COARSE_GRAIN = 1.0e-2  # 1 cm grains: fast percolation, so a thin node turns over in years
_BOUND = 0.42  # solver porosity of both nodes, constant over the step
_DRAIN_LOG = 'fwl.proteus.outgas.layer_drainage'

# End-member densities with the ten percent contrast of a silicate mush.
_RHO_S = 4000.0
_RHO_L = 3600.0

# Drainage inputs of the default PROTEUS mush: millimetre grains, a density
# contrast of 400 kg/m3 under 9.8 m/s2, and the solver's default buoyancy.
_GRAIN = 1.0e-3
_DRHO = 400.0
_G = 9.8
_BUOYANCY = 'mixture'


def _uniform(n: int, value: float) -> np.ndarray:
    return np.full(n, float(value))


def _speed(melt_visc: float, buoyancy: str = _BUOYANCY):
    """Percolation speed of a node at uniform contrast and gravity [m s-1]."""

    def speed_of(psi, index):
        k = np.size(index)
        return darcy_velocity(
            psi, _GRAIN, _uniform(k, _DRHO), _uniform(k, _G), melt_visc, buoyancy=buoyancy
        )

    return speed_of


@pytest.mark.physics_invariant
def test_volume_fraction_weights_mass_by_the_density_ratio_and_inverts_exactly():
    """The melt volume fraction weights the mass fraction by the density ratio.

    At half melt by mass and a lighter melt, the melt takes more than half the
    volume: 0.5 * 4000 / (0.5 * 4000 + 0.5 * 3600) = 0.526. Converting back
    recovers the mass fraction, which is what makes a node that entered at the
    transition and never drained trap exactly ``rfront_loc``.
    """
    x = np.array([0.0, 0.3, 0.5, 1.0])
    phi = melt_volume_fraction(x, _RHO_S, _RHO_L)
    assert phi[2] == pytest.approx(2000.0 / 3800.0, rel=1e-12)
    # Densities swapped, the most plausible error, give 0.474 instead.
    assert abs(phi[2] - 1800.0 / 3800.0) > 0.05
    # A lighter melt always takes the larger share of the volume.
    assert np.all(phi[1:3] > x[1:3])
    # The end members are fixed points.
    assert phi[0] == pytest.approx(0.0, abs=1e-15)
    assert phi[3] == pytest.approx(1.0, rel=1e-15)
    np.testing.assert_allclose(mass_fraction_of_volume(phi, _RHO_L, _RHO_S), x, rtol=1e-12)
    # Melt denser than its solid stays well defined and takes the smaller share.
    dense = melt_volume_fraction(np.array([0.5]), _RHO_L, _RHO_S)
    assert dense[0] == pytest.approx(1800.0 / 3800.0, rel=1e-12)


@pytest.mark.physics_invariant
def test_classification_puts_each_threshold_on_the_documented_side():
    """A node at the transition is liquid, and a node at the floor is solid.

    Both thresholds are inclusive on the side the solver's rheology puts them:
    ``x >= rfront_loc`` is still the magma ocean, and ``phi <= phi_min`` has no
    connected melt left to drain.
    """
    x = np.array([0.6, 0.5, 0.4999, 0.3, 0.2, 0.0])
    phi = np.array([0.62, 0.52, 0.52, 0.02, 0.01, 0.0])
    status = classify_nodes(x, phi, rfront_loc=0.5, phi_min=0.01)
    expected = [
        PHASE_LIQUID,
        PHASE_LIQUID,
        PHASE_MUSH,
        PHASE_MUSH,
        PHASE_SOLID,
        PHASE_SOLID,
    ]
    assert status.tolist() == expected
    # Raising the transition moves the boundary node into the mush.
    assert classify_nodes(x, phi, rfront_loc=0.55, phi_min=0.01)[1] == PHASE_MUSH


@pytest.mark.physics_invariant
def test_node_geometry_sums_to_the_spherical_shell():
    """Node volumes add up to the whole mantle, and faces grow as r squared."""
    r = np.array([3.5e6, 4.0e6, 5.5e6, 6.3e6])
    volume, area_top, centre = node_geometry(r)
    whole = 4.0 / 3.0 * np.pi * (6.3e6**3 - 3.5e6**3)
    assert np.sum(volume) == pytest.approx(whole, rel=1e-12)
    assert area_top[-1] == pytest.approx(4.0 * np.pi * 6.3e6**2, rel=1e-12)
    # A plane-parallel estimate (area times thickness at the top face) would
    # overstate the thick middle node by about 20 percent.
    assert abs(volume[1] - area_top[1] * 1.5e6) / volume[1] > 0.1
    assert centre[0] == pytest.approx(3.75e6, rel=1e-12)
    with pytest.raises(ValueError, match='ascending'):
        node_geometry(np.array([4.0e6, 3.5e6]))


@pytest.mark.physics_invariant
def test_face_flux_is_the_lesser_of_capacity_and_supply():
    """The closed form agrees with the recurrence it replaces, node by node.

    Five nodes chosen so the limit switches along the mush layer: the second node's
    capacity is below the supply reaching it, the others pass what they are
    supplied. Without compaction nothing can leave, and instant compaction
    leaves only the permeability as a limit.
    """
    psi = np.array([0.1, 0.02, 0.3, 0.2, 0.4])
    volume = np.array([2.0, 1.0, 1.0, 3.0, 1.0])
    area = np.ones(5)
    speed = np.array([5.0, 0.5, 2.0, 3.0, 4.0])
    tau = np.array([1.0, 2.0, 1.0, 4.0, 1.0])
    # Capacities 0.5, 0.01, 0.6, 0.6, 1.6 and supplies 0.2, 0.01, 0.3, 0.15,
    # 0.4 give fluxes 0.2, 0.01, 0.31, 0.46, 0.86.
    flux, perc = mush_layer_fluxes(psi, volume, area, speed, tau)
    np.testing.assert_allclose(flux, [0.2, 0.01, 0.31, 0.46, 0.86], rtol=1e-12)
    expected, q = [], 0.0
    for k in range(5):
        q = min(area[k] * psi[k] * speed[k], q + psi[k] * volume[k] / tau[k])
        expected.append(q)
    np.testing.assert_allclose(flux, expected, rtol=1e-12)
    assert perc.tolist() == [False, True, False, False, False]
    # Fluxes are never negative, whatever the mix of limits.
    assert np.all(flux >= 0.0)
    # An infinitely stiff matrix releases no melt at all.
    stiff, _ = mush_layer_fluxes(psi, volume, area, speed, np.full(5, np.inf))
    np.testing.assert_allclose(stiff, 0.0, atol=0.0)
    # Instant compaction leaves each face at its own capacity.
    soft, soft_perc = mush_layer_fluxes(psi, volume, area, speed, np.zeros(5))
    np.testing.assert_allclose(soft, area * psi * speed, rtol=1e-12)
    assert np.all(soft_perc)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_single_node_reproduces_the_front_drainage_integral(validation_plot):
    """One node with L = V/A drains exactly as the front scheme's parcel.

    Cross-check against the front scheme's LSODA integral at rtol 1e-8, at ten
    times over five percolation times of a fluid melt so the drainage is far
    from both limits, under either separation buoyancy. The second-order
    sub-stepping at the production ``SUBSTEP_FRACTION = 0.1`` stays within
    3.3e-3 of it; the tolerance is 5e-3. This holds on the percolation branch:
    the node's matrix time is set to zero, so compaction never limits it.
    """
    r = np.array([5.0e6, 5.06e6])
    volume, area, _ = node_geometry(r)
    length = volume[0] / area[0]
    psi0, melt_visc = 0.3, 1.0
    history = {}
    for buoyancy in ('mixture', 'solid'):
        w0 = darcy_velocity(psi0, _GRAIN, _DRHO, _G, melt_visc, buoyancy=buoyancy)
        times = np.linspace(0.5, 5.0, 10) * length / w0
        psi, returned, layer, front = psi0, 0.0, [], []
        for t_prev, t_now in zip(np.concatenate(([0.0], times[:-1])), times):
            out = drain_mush_layers(
                np.array([psi]),
                [np.array([0])],
                volume,
                area,
                _speed(melt_visc, buoyancy),
                np.array([0.0]),
                t_now - t_prev,
            )
            psi, returned = float(out.psi[0]), returned + out.returned
            ref, _, _ = drainage_integral(
                psi0, t_now, length, _GRAIN, _DRHO, _G, melt_visc, 1e-30, buoyancy=buoyancy
            )
            layer.append(psi)
            front.append(ref)
        np.testing.assert_allclose(layer, front, rtol=5e-3)
        # Drainage happened, and it is self-limiting: far from both no drainage
        # and an emptied node.
        assert 0.3 * psi0 < psi < 0.6 * psi0
        # Melt that left the node is what the node lost.
        assert returned == pytest.approx((psi0 - psi) * volume[0], rel=1e-12)
        history[buoyancy] = (times * w0 / length, np.array(layer), np.array(front))

    def figure():
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.6))
        for k, (buoyancy, (t, layer, front)) in enumerate(history.items()):
            ax1.plot(t, front / psi0, '-', color=f'C{k}', label=buoyancy)
            ax1.plot(t, layer / psi0, 'o', mfc='none', color=f'C{k}')
            ax2.plot(t, layer / front - 1.0, 'o-', mfc='none', color=f'C{k}')
        ax1.set_xlabel('t w_D(psi0) / L')
        ax1.set_ylabel('psi / psi0')
        ax1.legend(fontsize=8)
        ax2.axhspan(-5e-3, 5e-3, color='C2', alpha=0.25, zorder=0, label='tolerance')
        ax2.set_xlabel('t w_D(psi0) / L')
        ax2.set_ylabel('layer / front - 1')
        fig.tight_layout()
        return fig

    validation_plot(figure, 'layer_drainage_single_node')


@pytest.mark.physics_invariant
def test_mixture_buoyancy_retains_more_than_the_solid_one():
    """Under ``'mixture'`` the buoyancy carries 1 - phi, so a node drains slower.

    Over the same time a node at psi0 = 0.3 keeps more melt under ``'mixture'``
    than under ``'solid'``. The two differ by about 5 percent, more than ten
    times the 3.3e-3 integration error at the production sub-step, so a scheme
    that ignored the solver's buoyancy setting would show.
    """
    r = np.array([5.0e6, 5.06e6])
    volume, area, _ = node_geometry(r)
    length = volume[0] / area[0]
    psi0 = 0.3
    duration = 3.0 * length / darcy_velocity(psi0, _GRAIN, _DRHO, _G, 1.0, buoyancy='solid')
    kept = {
        b: drain_mush_layers(
            np.array([psi0]),
            [np.array([0])],
            volume,
            area,
            _speed(1.0, b),
            np.array([0.0]),
            duration,
        ).psi[0]
        for b in ('mixture', 'solid')
    }
    assert kept['mixture'] > kept['solid'] * 1.02
    assert 0.0 < kept['solid'] < psi0


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_compaction_limited_node_decays_exponentially(validation_plot):
    """Where the matrix controls, a node loses melt at 1/tau_s: psi0 exp(-t/tau_s).

    Analytic limit. The permeability is made so large that it never binds, and
    up to three e-folds are integrated at the production ``SUBSTEP_FRACTION =
    0.1``. The second-order error, 30 sub-steps of ``h^3 / 6`` at ``h = 0.1``,
    is 5.0e-3 at three e-folds, and the measured 5.4e-3 sits within the
    tolerance of 7e-3.
    """
    volume, area = np.array([1.0e15]), np.array([1.0e10])
    psi0, tau = 0.3, 1.0e10

    def drain(t):
        return drain_mush_layers(
            np.array([psi0]),
            [np.array([0])],
            volume,
            area,
            lambda p, idx: np.ones(np.size(idx)),
            np.array([tau]),
            t * tau,
        )

    times = np.linspace(0.3, 3.0, 10)
    kept = np.array([drain(t).psi[0] for t in times]) / psi0
    np.testing.assert_allclose(kept, np.exp(-times), rtol=7e-3)
    decay = drain(3.0)
    assert decay.n_substeps == 30
    assert decay.psi[0] == pytest.approx(psi0 * kept[-1], rel=1e-15)
    # A forward-Euler scheme at the same sub-step would land 15 percent low.
    euler = 0.9 ** (10.0 * times)
    assert abs(kept[-1] - euler[-1]) / kept[-1] > 0.1
    assert decay.t_matrix[0] == pytest.approx(3.0 * tau, rel=1e-12)
    assert decay.t_darcy[0] == pytest.approx(0.0, abs=0.0)

    def figure():
        import matplotlib.pyplot as plt

        fine = np.linspace(0.0, 3.0, 200)
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        ax.plot(fine, np.exp(-fine), '-', label='exp(-t / tau_s)')
        ax.plot(times, kept, 'o', mfc='none', label='layer drainage')
        ax.plot(times, euler, 'x', color='0.5', label='forward Euler, same sub-steps')
        ax.set_xlabel('t / tau_s')
        ax.set_ylabel('psi / psi0')
        ax.set_yscale('log')
        ax.legend(fontsize=8)
        fig.tight_layout()
        return fig

    validation_plot(figure, 'layer_drainage_compaction_limited_node')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_uniform_column_follows_the_kinematic_wave_rarefaction(validation_plot):
    """A uniform column on an impermeable base drains as the analytic rarefaction.

    For a flux ``q = K psi^3`` the fan from the base reaches the top at
    ``t_a = H / (3 K psi0^2)``. Before that the top still passes
    ``K psi0^3``, so ``M / M0 = 1 - K psi0^2 t / H``; after it the whole column
    is in the fan, ``psi = sqrt(z / (3 K t))`` and ``M / M0 = (2/3) sqrt(t_a / t)``.
    Upwind differencing converges at first order and overstates what is
    retained, so the coarse mesh sits above the finer one and both above the
    exact value.
    """
    height, k, psi0 = 1.0e5, 1.0e-6, 0.3
    t_a = height / (3.0 * k * psi0**2)
    checkpoints = np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0])

    def retained(n: int) -> np.ndarray:
        dz = height / n
        psi, out = _uniform(n, psi0), []
        for t_prev, t_now in zip(np.concatenate(([0.0], checkpoints[:-1])), checkpoints):
            psi = drain_mush_layers(
                psi,
                [np.arange(n)],
                _uniform(n, dz),
                np.ones(n),
                lambda p, idx: k * p**2,
                np.zeros(n),
                (t_now - t_prev) * t_a,
            ).psi
            out.append(float(np.sum(psi) * dz / (psi0 * height)))
        return np.array(out)

    fine, coarse = retained(100), retained(50)
    exact = np.where(
        checkpoints <= 1.0, 1.0 - checkpoints / 3.0, (2.0 / 3.0) * np.sqrt(1.0 / checkpoints)
    )
    # Upwind smearing brings the fan to the top early, 1.3e-5 off at 0.75 t_a.
    early = checkpoints <= 0.5
    np.testing.assert_allclose(fine[early], exact[early], rtol=1e-6)
    assert fine[-1] == pytest.approx(exact[-1], rel=0.03)
    # A regression to draining over the whole column thickness per step, the
    # front picture, would leave exp(-4)-like values, far below 1/3.
    assert fine[-1] > 0.3
    assert exact[-1] < fine[-1] < coarse[-1]

    def figure():
        import matplotlib.pyplot as plt

        grid = np.linspace(0.05, 4.0, 60)
        curve = np.where(grid <= 1.0, 1.0 - grid / 3.0, (2.0 / 3.0) * np.sqrt(1.0 / grid))
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        ax.plot(grid, curve, '-', label='kinematic wave, exact')
        ax.plot(checkpoints, fine, 'o', mfc='none', label='layer drainage, 100 nodes')
        ax.plot(checkpoints, coarse, 's', mfc='none', label='layer drainage, 50 nodes')
        ax.axvline(1.0, color='0.5', lw=0.8, ls=':')
        ax.set_xlabel('t / t_a')
        ax.set_ylabel('M / M0')
        ax.legend(fontsize=8)
        fig.tight_layout()
        return fig

    validation_plot(figure, 'layer_drainage_kinematic_wave')


@pytest.mark.physics_invariant
def test_column_conserves_melt_and_keeps_it_bounded():
    """Melt of a draining column plus what left through its top is conserved.

    A ten-node column with porosity rising upward, partly compaction- and partly
    percolation-limited, over 1e5 years. No node goes negative, none exceeds the
    largest starting porosity, and a longer drainage returns more.
    """
    r = np.linspace(4.0e6, 4.5e6, 11)
    volume, area, centre = node_geometry(r)
    run = np.arange(10)
    psi0 = np.linspace(0.05, 0.45, 10)
    tau = compaction_times([run], r, centre, _uniform(10, _DRHO), _uniform(10, _G), 1.0e19)
    short = drain_mush_layers(
        psi0, [run], volume, area, _speed(10.0), tau, 1.0e4 * secs_per_year
    )
    long = drain_mush_layers(
        psi0, [run], volume, area, _speed(10.0), tau, 1.0e5 * secs_per_year
    )
    before = float(np.sum(psi0 * volume))
    assert float(np.sum(long.psi * volume)) + long.returned == pytest.approx(before, rel=1e-12)
    assert np.all(long.psi >= 0.0)
    assert np.all(long.psi <= psi0.max())
    assert long.returned > short.returned > 0.0
    # Nothing drains over a zero-length step.
    still = drain_mush_layers(psi0, [run], volume, area, _speed(10.0), tau, 0.0)
    np.testing.assert_allclose(still.psi, psi0, rtol=0.0)
    with pytest.raises(ValueError, match='substep_fraction'):
        drain_mush_layers(
            psi0, [run], volume, area, _speed(10.0), tau, 1.0, substep_fraction=0.0
        )


@pytest.mark.physics_invariant
def test_tracer_moves_with_the_melt_and_is_conserved():
    """A carried quantity leaves each node at that node's concentration.

    Two stacked nodes, the lower one tagged and the upper one not. After a
    short drainage the upper node holds tagged melt from below, and the tagged
    mass of the column plus what left through the top equals what it started
    with. The concentration of what left is never above the top node's.
    """
    volume, area = np.array([1.0, 1.0]), np.array([1.0, 1.0])
    psi0 = np.array([0.3, 0.3])
    tracer0 = np.array([[0.3, 0.0]])  # one unit per unit melt volume, lower node only
    out = drain_mush_layers(
        psi0,
        [np.arange(2)],
        volume,
        area,
        lambda p, idx: 0.1 * p**2,
        np.zeros(2),
        5.0,
        tracer=tracer0,
    )
    assert out.tracer[0, 1] > 0.0
    left = float(np.sum(tracer0 * volume) - np.sum(out.tracer * volume))
    melt_left = float(np.sum(psi0 * volume) - np.sum(out.psi * volume))
    assert left >= 0.0
    # The top node started untagged, so the tagged share of what left is below one.
    assert left < melt_left
    assert np.all(out.tracer >= 0.0)
    # The flux out of the top counts what left, to rounding.
    assert out.left[0] == pytest.approx(left, rel=1e-12)
    # Without an open layer nothing leaves, exactly, while the porosity cap
    # crystallises part of the melt in place.
    held = drain_mush_layers(
        psi0,
        [],
        volume,
        area,
        lambda p, idx: 0.1 * p**2,
        np.zeros(2),
        5.0,
        tracer=tracer0,
        porosity=np.array([0.1, 0.1]),
        keep=np.array([0.5]),
    )
    assert held.left[0] == pytest.approx(0.0, abs=0.0)
    assert held.kept[0, 0] > 0.0


@pytest.mark.physics_invariant
def test_compaction_time_grows_with_depth_below_the_top_of_a_mush_layer():
    """The compaction pressure is the matrix load above a node, zero at the top.

    ``tau_s = mu_s / (drho g d)`` with ``d`` the depth below the top face of the
    run, so the base of a run compacts fastest and nodes outside any run never.
    """
    r = np.linspace(0.0, 4.0e5, 5) + 4.0e6
    _, _, centre = node_geometry(r)
    tau = compaction_times(
        [np.array([0, 1, 2])], r, centre, _uniform(4, _DRHO), _uniform(4, _G), 1e20
    )
    depth = r[3] - centre[:3]
    np.testing.assert_allclose(tau[:3], 1e20 / (_DRHO * _G * depth), rtol=1e-12)
    assert tau[0] < tau[1] < tau[2]
    assert np.isinf(tau[3])


@pytest.mark.physics_invariant
def test_each_node_compacts_with_its_own_matrix_viscosity():
    """With one viscosity per node, ``tau_k = mu_k / (drho g d_k)`` at every node of a layer.

    The nodes of one layer at 1e18, 1e20 and 1e22 Pa s compact on their own
    viscosity: the base node, at 1e18 Pa s, is over 1000 times faster than with the
    arithmetic mean of the three. A node outside the layer never compacts, whatever
    its viscosity, and a uniform array gives the times of the single value bit for bit.
    """
    r = np.linspace(0.0, 4.0e5, 5) + 4.0e6
    _, _, centre = node_geometry(r)
    layer = [np.array([0, 1, 2])]
    drho, g = _uniform(4, _DRHO), _uniform(4, _G)
    mu = np.array([1.0e18, 1.0e20, 1.0e22, 1.0e10])
    tau = compaction_times(layer, r, centre, drho, g, mu)
    depth = r[3] - centre[:3]
    np.testing.assert_allclose(tau[:3], mu[:3] / (_DRHO * _G * depth), rtol=1e-12)
    assert np.isinf(tau[3])
    mean = compaction_times(layer, r, centre, drho, g, float(np.mean(mu[:3])))
    assert tau[0] < 1.0e-3 * mean[0]
    uniform = compaction_times(layer, r, centre, drho, g, np.full(4, 1.0e20))
    np.testing.assert_array_equal(uniform, compaction_times(layer, r, centre, drho, g, 1.0e20))


@pytest.mark.physics_invariant
def test_the_thickest_mush_layer_is_found_and_bad_node_arrays_are_refused():
    """The thickest mush run is chosen by radial extent, not by node count.

    Two mush layers: three thin nodes and one thick node; the thick single node wins.
    A scalar broadcasts to every node, and a mis-sized or non-finite profile
    is refused before any drainage uses it.
    """
    r = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 14.0])
    status = np.array([PHASE_MUSH, PHASE_MUSH, PHASE_MUSH, PHASE_SOLID, PHASE_MUSH])
    run, extent = thickest_mush_layer(status, r)
    assert run.tolist() == [4]
    assert extent == pytest.approx(10.0)
    none, nan = thickest_mush_layer(np.full(5, PHASE_SOLID), r)
    assert none is None and np.isnan(nan)
    np.testing.assert_allclose(node_array(9.8, 3, 'gravity'), [9.8, 9.8, 9.8])
    with pytest.raises(ValueError, match='gravity must hold 3'):
        node_array([9.8, 9.8], 3, 'gravity')
    with pytest.raises(ValueError, match='finite'):
        node_array([9.8, np.nan, 9.8], 3, 'gravity')


@pytest.mark.physics_invariant
def test_pore_melt_beyond_the_solver_porosity_does_not_flow():
    """A node whose record holds psi = 0.4 while the solver porosity is 0.2
    passes the flux of psi = 0.2, the melt that is still liquid; the extra pore
    space has crystallised in place and is no longer pore melt. Uncapped, it
    would pass 0.4 at a percolation speed that grows with porosity, at least
    four times more."""
    r = np.array([5.0e6, 5.06e6])
    volume, area, _ = node_geometry(r)
    args = ([np.array([0])], volume, area, _speed(1.0), np.array([0.0]), 1.0)
    capped = drain_mush_layers(np.array([0.4]), *args, porosity=np.array([0.2]))
    at_cap = drain_mush_layers(np.array([0.2]), *args)
    free = drain_mush_layers(np.array([0.4]), *args)
    assert capped.returned == pytest.approx(at_cap.returned, rel=1e-6)
    assert free.returned > 4.0 * capped.returned
    # The pore melt is what the cap left, less what flowed.
    assert capped.psi[0] == pytest.approx(0.2 - capped.returned / volume[0], rel=1e-12)
    # A cap above the pore melt changes nothing.
    loose = drain_mush_layers(np.array([0.4]), *args, porosity=np.array([0.9]))
    assert loose.returned == pytest.approx(free.returned, rel=1e-15)


@pytest.mark.physics_invariant
def test_drained_melt_carries_its_volatiles_at_the_concentration_it_holds():
    """A column of uniform concentration keeps that concentration in every node
    as it drains, and what each species lost is the concentration times the
    melt volume that left. A scheme that dropped part of the carried mass on
    its way up would lower the concentration of the upper nodes."""
    n = 6
    dz = 1.0e3
    psi0 = np.linspace(0.3, 0.2, n)
    conc = np.array([2.0e-2, 5.0e-4])  # kg per m3 of pore melt, two species
    tracer = conc[:, None] * psi0[None, :]
    out = drain_mush_layers(
        psi0,
        [np.arange(n)],
        _uniform(n, dz),
        np.ones(n),
        lambda p, idx: 1.0e-4 * p**2,
        _uniform(n, 1.0e7),
        5.0e8,
        tracer=tracer,
    )
    assert out.returned > 0.05 * float(np.sum(psi0) * dz)
    np.testing.assert_allclose(
        out.tracer / out.psi[None, :], conc[:, None] * np.ones(n), rtol=1e-12
    )
    lost = np.sum(tracer - out.tracer, axis=1) * dz
    np.testing.assert_allclose(lost, conc * out.returned, rtol=1e-10)


def test_a_dense_melt_node_seals_itself_and_the_mush_below_it():
    """The nodes at and below the uppermost dense-melt node of a mush layer are
    sealed and the nodes above it drain; with no dense node, or a dense node
    at the top, one of the two parts is empty."""
    layer = np.arange(3, 9)
    drho = np.full(12, 400.0)
    drho[[4, 6]] = (-50.0, 0.0)
    held, draining = split_at_dense(layer, drho)
    assert held.tolist() == [3, 4, 5, 6]
    assert draining.tolist() == [7, 8]
    held, draining = split_at_dense(layer, np.full(12, 400.0))
    assert held.size == 0 and draining.tolist() == layer.tolist()
    drho[8] = -1.0
    held, draining = split_at_dense(layer, drho)
    assert held.tolist() == layer.tolist() and draining.size == 0


@pytest.mark.physics_invariant
def test_pore_melt_that_crystallises_in_place_passes_its_volatiles_to_the_melt_left():
    """A node holding psi = 0.3 at a solver porosity of 0.1 crystallises 0.2 in
    place. Its crystals keep D = 0.0017 times the concentration of the melt
    they grow from, which rises as the melt shrinks, so the 0.1 of melt left
    keeps (0.1 / 0.3)**D of the volatiles, at almost three times the
    concentration. Drained for a hundred of its drainage times, the node
    keeps the crystals' share alone, since the 0.1 leaves with every volatile
    it holds. Crystals that kept the concentration of their melt would keep two
    thirds of the volatiles."""
    d = 0.0017
    volume, area = np.array([1.0]), np.array([1.0])

    def drain(duration):
        return drain_mush_layers(
            np.array([0.3]),
            [np.array([0])],
            volume,
            area,
            lambda p, idx: np.full(np.size(idx), 1.0e-2),
            np.array([0.0]),
            duration,
            tracer=np.array([[0.3]]),
            porosity=np.array([0.1]),
            keep=np.array([d]),
        )

    now = drain(0.0)
    assert now.psi[0] == pytest.approx(0.1, rel=1e-12)
    left = (0.1 / 0.3) ** d
    assert now.kept[0, 0] == pytest.approx(0.3 * (1.0 - left), rel=1e-12)
    assert now.tracer[0, 0] == pytest.approx(0.3 * left, rel=1e-12)
    # Discrimination: crystals at the starting concentration alone keep 0.2 D,
    # 0.61 of the integrated share.
    assert abs(now.kept[0, 0] - 0.2 * d) > 0.3 * now.kept[0, 0]
    late = drain(1.0e4)
    assert late.returned == pytest.approx(0.1, rel=1e-9)
    assert late.psi[0] == pytest.approx(0.0, abs=1e-9)
    assert late.tracer[0, 0] == pytest.approx(0.0, abs=1e-9)
    assert late.kept[0, 0] == pytest.approx(0.3 * (1.0 - left), rel=1e-12)
    # Discrimination: crystals that kept their melt's concentration hold 0.2.
    assert late.tracer[0, 0] + late.kept[0, 0] < 1e-2 * 0.2


@pytest.mark.physics_invariant
def test_melt_that_crystallised_in_place_does_not_refill_the_pores_drainage_empties():
    """Drained over one step or over two halves, a node holding psi = 0.3 at a
    solver porosity of 0.1 ends with the same pore melt and volatiles: the 0.2
    that crystallised at the first cap stays crystalline. A record that took it
    back as pore melt at the start of the second half would drain more."""
    volume, area = np.array([1.0]), np.array([1.0])

    def drain(psi, tracer, duration):
        return drain_mush_layers(
            np.array([psi]),
            [np.array([0])],
            volume,
            area,
            lambda p, idx: 1.0e-2 * (np.asarray(p) / 0.1) ** 2,
            np.array([0.0]),
            duration,
            tracer=np.array([[tracer]]),
            porosity=np.array([0.1]),
        )

    one = drain(0.3, 0.3, 200.0)
    half = drain(0.3, 0.3, 100.0)
    two = drain(half.psi[0], half.tracer[0, 0], 100.0)
    assert two.psi[0] == pytest.approx(one.psi[0], rel=1e-3)
    assert two.tracer[0, 0] == pytest.approx(one.tracer[0, 0], rel=1e-3)
    assert 0.1 * 0.3 < one.tracer[0, 0] < 0.5 * 0.3
    # Discrimination: the crystallised 0.2 taken back as pore melt drains on.
    refilled = drain(half.psi[0] + 0.2, half.tracer[0, 0], 100.0)
    assert refilled.returned > 1.5 * two.returned


@pytest.mark.physics_invariant
def test_a_nearly_closed_node_does_not_stall_the_drainage_below_it():
    """A column of 10 nodes under a top node of solver porosity 5e-4: melt
    rising from below fills the nodes under the nearly closed top to their
    porosity and stays there. The whole step of 1e11 s is integrated in a few
    hundred sub-steps, with no node above its porosity, and melt and tracer
    are conserved. A sub-step sized by the time the top node takes to fill,
    taken from the inflow before it is capped, stops at the 20000 sub-step
    limit with a fifth of the step done."""
    n = 10
    volume, area = np.ones(n), np.ones(n)
    room = np.full(n, 0.3)
    room[-1] = 5.0e-4
    psi0 = np.full(n, 0.2)
    psi0[-1] = 5.0e-4
    out = drain_mush_layers(
        psi0,
        [np.arange(n)],
        volume,
        area,
        lambda p, idx: 6.0e-9 * np.asarray(p) ** 2,
        np.zeros(n),
        1.0e11,
        tracer=np.array([psi0]),
        porosity=room,
    )
    assert out.elapsed == pytest.approx(1.0e11, rel=1e-12)
    assert out.n_substeps < 1000
    assert np.all(out.psi <= room * (1.0 + 1e-12))
    assert float(np.sum(out.psi)) + out.returned == pytest.approx(np.sum(psi0), rel=1e-12)
    assert float(np.sum(out.tracer)) == pytest.approx(np.sum(psi0), rel=1e-6)
    # The melt stacks under the closed top.
    assert out.psi[-2] == pytest.approx(0.3, rel=1e-3)
    assert out.psi[0] < 0.1


@pytest.mark.physics_invariant
def test_a_node_receives_no_more_than_its_free_pore_space():
    """A fast-draining node below a slow one with little pore space fills the
    upper node up to its solver porosity and no further; the rest stays below.
    Melt and tracer are conserved and the upper node's concentration is the
    mix of what it held and what arrived. Without the limit the upper node
    fills far past its porosity, as it does when its pore space is not given."""
    volume, area = np.array([1.0, 1.0]), np.array([1.0, 1.0])
    psi0 = np.array([0.4, 0.05])
    porosity = np.array([0.4, 0.1])

    def speed_of(p, idx):
        return np.where(np.asarray(idx) == 0, 1.0, 1.0e-6)

    kwargs = dict(tracer=np.array([[0.4, 0.0]]))
    args = (psi0, [np.arange(2)], volume, area, speed_of, np.zeros(2), 50.0)
    out = drain_mush_layers(*args, porosity=porosity, **kwargs)
    assert out.psi[1] <= porosity[1] * (1.0 + 1e-12)
    assert out.psi[1] == pytest.approx(porosity[1], rel=1e-3)
    assert float(np.sum(out.psi * volume)) + out.returned == pytest.approx(0.45, rel=1e-12)
    left = 0.4 - float(np.sum(out.tracer * volume))
    assert left == pytest.approx(0.0, abs=1e-4)  # almost nothing leaves the slow top node
    assert out.tracer[0, 1] / out.psi[1] < 1.0
    # Discrimination: given the whole node as pore space, the upper node fills past 0.3.
    loose = drain_mush_layers(*args, porosity=np.array([0.4, 1.0]), **kwargs)
    assert loose.psi[1] > 0.3


def _fed_column(mobility, tau):
    """Make two nodes of volume 1 and 0.125 m3 with unit areas and compaction times in s."""
    mob = np.asarray(mobility, dtype=float)
    return (
        [np.arange(2)],
        np.array([1.0, 0.125]),
        np.ones(2),
        lambda p, index: mob[index] * p**2,
        np.asarray(tau, dtype=float),
    )


def _fed_node(mobility=(1.0, 1.0e8), psi=(0.5, 0.0), tau=(1.0, 1.0e-12), seconds=0.4, **kw):
    """Drain the pair for the given duration [s] with speed proportional to pore melt squared."""
    return drain_mush_layers(
        np.asarray(psi, dtype=float), *_fed_column(mobility, tau), seconds, **kw
    )


def _attempts(monkeypatch, *, with_bounds=False):
    """Record the length [s] and the second-stage share of every sub-step tried."""
    calls, substep = [], layer_drainage._substep

    def spy(*args):
        out = substep(*args)
        calls.append((args[5], out[-1], args[4]) if with_bounds else (args[5], out[-1]))
        return out

    monkeypatch.setattr(layer_drainage, '_substep', spy)
    return calls


def _two_nodes(top, low, drho_low, psi0, years, rtol):
    """Drain a layer of two nodes, the upper ``top`` m and the lower ``low`` m thick.

    The upper node has a density contrast of 400 kg/m3, the lower ``drho_low``;
    the tracer carries the pore melt at concentrations 1 and 2. Asserts that
    melt and both carried rows held at the end plus what left the layer top
    equal the start within ``rtol``, and the pore melt lies in [0, solver
    porosity]. Returns the drainage and the melt volume at the start [m3].
    """
    r = np.array([_R_SURF - top - low, _R_SURF - top, _R_SURF])
    volume, area, centre = node_geometry(r)
    drho = np.array([drho_low, 400.0])
    gravity = np.full(2, _G)
    layers = [np.array([0, 1])]

    def speed(p, index):
        return darcy_velocity(
            p, _COARSE_GRAIN, drho[index], gravity[index], 100.0, buoyancy='mixture'
        )

    psi0 = np.asarray(psi0, dtype=float)
    tracer = np.vstack([psi0, 2.0 * psi0])
    out = drain_mush_layers(
        psi0,
        layers,
        volume,
        area,
        speed,
        compaction_times(layers, r, centre, drho, gravity, 1.0e12),
        years * secs_per_year,
        tracer=tracer,
        porosity=np.full(2, _BOUND),
    )
    melt0 = float(np.dot(psi0, volume))
    assert float(np.dot(out.psi, volume)) + out.returned == pytest.approx(melt0, rel=rtol)
    np.testing.assert_allclose(
        (out.tracer * volume).sum(axis=1) + out.left, (tracer * volume).sum(axis=1), rtol=rtol
    )
    assert np.all((out.psi >= 0.0) & (out.psi <= _BOUND))
    return out, melt0


@pytest.mark.physics_invariant
def test_a_nearly_empty_thin_node_passes_on_no_more_melt_than_it_holds():
    """Melt and carried mass of a 119 m and a 100 m node equal the start less what left.

    The upper node starts at a pore melt of 0.001 and the lower at 0.37 with a
    contrast of 0.01 kg/m3, so the lower node feeds the upper one slowly and the
    first stage alone sets the sub-step. The upper node fills within the
    sub-step, and its percolation speed, which grows as the square of its pore
    melt, rises many times. Without a bound on the second stage the node
    passes on more than it holds; the clip of the negative stock then adds 8.3 %
    of the melt and of each carried row. The sub-steps that would overdraw are
    repeated shorter. A 2000 m pair of nodes, whose second stage stays within
    its bound, conserves to rounding with no repeat as the control.
    """
    for (top, low), drained, repeats in (
        ((100.0, 119.0), 0.1, True),
        ((2000.0, 2380.0), 0.0, False),
    ):
        out, melt0 = _two_nodes(top, low, 0.01, [0.37, 0.001], 4000.0, rtol=1e-12)
        # Drainage happened (a fifth of the melt of the thin pair, under 1 % of
        # the thick one), and only the thin pair repeated a sub-step.
        assert drained * melt0 < out.returned < 0.9 * melt0
        assert (out.repeated > 0) is repeats


@pytest.mark.physics_invariant
def test_a_two_node_layer_conserves_melt_and_carried_mass():
    """Over pore melt, contrast, node thickness and step, nothing is made or lost.

    The pore melt stays within [0, solver porosity], and the melt and both
    carried rows held at the end plus what left the layer top equal what the
    layer held at the start, within 1e-10 of it. The rows stay 1 and 2 times
    the melt, in the nodes and out of the layer, and the step runs to its end.
    """
    pytest.importorskip('hypothesis')
    from hypothesis import given, settings
    from hypothesis import strategies as st

    @settings(max_examples=60, deadline=None, derandomize=True)
    @given(
        psi_low=st.floats(0.05, _BOUND),
        psi_top=st.floats(1.0e-4, _BOUND),
        drho_low=st.floats(1.0e-3, 400.0),
        top=st.floats(30.0, 3000.0),
        ratio=st.floats(0.5, 3.0),
        years=st.floats(10.0, 1.0e4),
    )
    def conserves(psi_low, psi_top, drho_low, top, ratio, years):
        out, _ = _two_nodes(top, ratio * top, drho_low, [psi_low, psi_top], years, rtol=1e-10)
        # The rows carry the melt at 1 and 2 per volume, in the nodes and out.
        np.testing.assert_allclose(out.tracer, [out.psi, 2.0 * out.psi], rtol=1e-9, atol=1e-15)
        np.testing.assert_allclose(out.left, [out.returned, 2.0 * out.returned], rtol=1e-9)
        assert out.elapsed == pytest.approx(years * secs_per_year, rel=1e-12)

    conserves()


@pytest.mark.physics_invariant
def test_a_sub_step_after_a_repeat_grows_back():
    """A fed node completes 10 ms after retries and agrees with a tenfold finer step."""
    out = _fed_node(seconds=0.01)
    assert out.repeated >= 2
    assert out.elapsed == pytest.approx(0.01, rel=1e-12)
    assert out.n_substeps < 150
    assert out.psi[1] > 1.0e-4
    fine = _fed_node(seconds=0.01, substep_fraction=0.01)
    assert fine.elapsed == out.elapsed
    np.testing.assert_allclose(out.psi, fine.psi, rtol=1e-9)
    empty = _fed_node(seconds=0.01, tracer=np.zeros((0, 2)))
    np.testing.assert_array_equal(empty.psi, out.psi)
    with pytest.raises(RuntimeError, match='left a node at nan'):
        _fed_node(mobility=(np.nan, 1.0), psi=(0.3, 0.01))


@pytest.mark.physics_invariant
def test_a_repeated_sub_step_is_shortened_by_the_fraction_over_the_share(monkeypatch):
    """Check all retries and the growth cap in the first 60 attempts."""
    calls = _attempts(monkeypatch)
    for fraction, repeats in ((layer_drainage.SUBSTEP_FRACTION, 3), (0.01, 2)):
        calls.clear()
        out = _fed_node(substep_fraction=fraction, max_substeps=60)
        rejected = [i for i, (_, share) in enumerate(calls) if share > 2 * fraction]
        assert len(rejected) == out.repeated == repeats
        assert rejected[0] == 0
        for i in rejected:
            dt, share = calls[i]
            retry, taken = calls[i + 1]
            assert retry == pytest.approx(dt * fraction / share, rel=1e-14, abs=0)
            assert taken <= 2 * fraction
        assert calls[2][0] == pytest.approx(2 * calls[1][0], rel=1e-14, abs=0)
        lengths = np.array([d for d, _ in calls[1:]])
        assert np.all(lengths[1:] <= 2.0 * lengths[:-1] * (1.0 + 1e-14))


@pytest.mark.physics_invariant
@pytest.mark.parametrize('fraction', [0.5, 0.75, 1.0])
@pytest.mark.parametrize('mobility', [2.5, 3.7])
def test_second_stage_never_passes_more_than_the_trial_stock(monkeypatch, fraction, mobility):
    """At large fractions, retry a share above unity and conserve the initial 0.5 m3."""
    calls = _attempts(monkeypatch)
    tracer = np.array([[1.0, 0.0]])
    out = _fed_node(mobility=(1, mobility), substep_fraction=fraction, tracer=tracer)
    assert np.all(out.tracer >= 0.0) and out.left[0] > 0.0
    assert out.tracer[0] @ [1, 0.125] + out.left[0] == pytest.approx(1.0, rel=1e-14)
    share = 8 * mobility * 0.4**3
    assert calls[0][1] == pytest.approx(share)
    assert out.repeated == 1
    assert calls[1][0] == pytest.approx(0.4 * 0.5 / share)
    assert out.elapsed == pytest.approx(0.4)
    assert np.dot(out.psi, [1, 0.125]) + out.returned == pytest.approx(0.5, rel=1e-14)


@pytest.mark.physics_invariant
def test_share_equal_to_the_limit_needs_no_repeat(monkeypatch):
    """At 0.125 s the upper node passes mobility / 64 of its stock."""
    calls = _attempts(monkeypatch)
    for fraction, threshold in ((None, 12.8), (0.125, 16.0), (0.75, 64.0), (1.0, 64.0)):
        for mobility in (threshold - 0.01, threshold, threshold + 0.01):
            calls.clear()
            options = {} if fraction is None else {'substep_fraction': fraction}
            out = _fed_node(mobility=(1, mobility), seconds=0.125, **options)
            assert calls[0][1] == pytest.approx(mobility / 64)
            assert out.repeated == int(mobility > threshold)
            assert out.elapsed == pytest.approx(0.125)
            if mobility == threshold:
                # The lower node supplies 1/8 m3/s. The trial pore fraction above is 1/8.
                released = 0.5 * 0.125 * mobility * 0.125**3
                assert out.returned == pytest.approx(released, rel=1e-14, abs=0)
                assert np.dot(out.psi, [1, 0.125]) == pytest.approx(0.5 - released, rel=1e-14)


@pytest.mark.physics_invariant
def test_repeated_step_uses_porosity_at_the_shorter_end_time(monkeypatch):
    """A rejected step consumes no time on the linear porosity ramp."""
    attempts = _attempts(monkeypatch, with_bounds=True)
    start, end = np.ones(2), np.array([0.9, 0.8])
    out = _fed_node(
        mobility=(1, 1000),
        porosity_start=start,
        porosity=end,
        remelt=np.array([0.3, 0.0]),
        tracer=np.array([[0.5, 0.0]]),
        keep=np.ones(1),
    )
    assert out.repeated > 0
    elapsed = 0.0
    for dt, taken, (lo, hi) in attempts:
        np.testing.assert_allclose(lo, start + (end - start) * elapsed / 0.4, rtol=1e-14)
        np.testing.assert_allclose(hi, start + (end - start) * (elapsed + dt) / 0.4, rtol=1e-14)
        if taken <= 0.2:
            elapsed += dt
    assert elapsed == pytest.approx(0.4)
    np.testing.assert_allclose(out.t_darcy + out.t_matrix, elapsed, rtol=1e-14)
    # Cooling freezes 0.1 m3 of remelt. Unit partition keeps the tracer concentration at 1.
    volume = np.array([1.0, 0.125])
    assert out.psi @ volume + out.returned == pytest.approx(0.4)
    np.testing.assert_allclose(out.kept, [[0.1, 0.0]], atol=1e-14)
    np.testing.assert_allclose(out.tracer @ volume + out.left, [0.4], rtol=1e-14)
    # The fraction of remelt in the outflow lies between 0.5 and 0.6.
    drained = 0.4 - out.psi[0]
    assert 0.5 * drained < 0.2 - out.remelt[0] < 0.6 * drained


@pytest.mark.physics_invariant
def test_largest_share_across_open_layers_uses_the_final_pore_space():
    """The first layer fills its upper node as the porosity falls from 0.2 to 0.1."""
    psi = np.array([0.5, 0.05, 0.0, 0.5])
    speed = np.array([0.2, 0.05, 0.0, 0.01])
    layers = [np.arange(2), np.array([3])]
    column = (layers, np.ones(4), np.ones(4), lambda p, i: speed[i], np.zeros(4))
    bounds = (np.array([1.0, 0.2, 0.0, 1.0]), np.array([1.0, 0.1, 0.0, 1.0]))
    fluxes = layer_drainage._layer_fluxes(psi, *column)
    new, tracer, _, _, _, share = layer_drainage._substep(
        psi, np.array([[0.5, 0.0, 0.0, 0.0]]), column, fluxes, bounds, 1.0, 0.2
    )
    # Stage 1 sends 0.1 m3. Stage 2 can replace only the 0.005 m3 that leaves.
    assert new[0] == pytest.approx(0.5 - (0.1 + 0.005) / 2)
    assert new[3] == pytest.approx(0.5 - (0.005 + 0.00495) / 2)
    assert tracer[0, 0] == pytest.approx(new[0])
    assert share == pytest.approx(0.05)


@pytest.mark.physics_invariant
def test_share_uses_the_largest_flux_after_the_inflow_limit():
    """The upper node frees 0.01 m3 and has room for 0.05 m3 more in 1 s."""
    fluxes = [(np.array([0.3, 0.01]), None)]
    rate, _, returned, _, share = layer_drainage._rates(
        np.full(2, 0.5), None, [np.arange(2)], fluxes, np.ones(2), np.full(2, 0.55), 1.0
    )
    np.testing.assert_allclose(rate, [-0.06, 0.05])
    assert returned == pytest.approx(0.01)
    assert share == pytest.approx(0.12)
    for flux, expected in ((0.0, 0.0), (0.01, np.inf)):
        fluxes = [(np.array([flux]), None)]
        *_, share = layer_drainage._rates(
            np.zeros(1), None, [np.arange(1)], fluxes, np.ones(1), np.ones(1), 1.0
        )
        assert share == expected


@pytest.mark.physics_invariant
@pytest.mark.parametrize('carried', [False, True])
def test_stock_floor_excludes_nodes_outside_the_layer(monkeypatch, carried):
    """The third node has 100 times the layer maximum and cannot set its rounding scale."""
    psi = np.array([1.0, 0.5, 100.0])
    column = ([np.arange(2)], np.ones(3), np.ones(3), None, None)
    fluxes = [(np.zeros(2), np.zeros(2, dtype=bool))]
    monkeypatch.setattr(layer_drainage, '_layer_fluxes', lambda *args: fluxes)

    tracer = psi[None, :] * 1.0e-8

    def residual(deficit):
        """Return the normalised stock after clipping, or None for a rejected state."""
        change = np.array([0.0, -0.5 - deficit, 0.0])

        def rates(*args):
            """Return the same rate at both evaluations."""
            return (
                np.zeros(3) if carried else change,
                change[None, :] * 1.0e-8 if carried else np.zeros((1, 3)),
                0.0,
                np.zeros(1),
                0.0,
            )

        monkeypatch.setattr(layer_drainage, '_rates', rates)
        try:
            melt, mass, *_ = layer_drainage._substep(
                psi, tracer, column, fluxes, (psi, psi), 1.0, 0.2
            )
        except RuntimeError as exc:
            assert 'of its stock' in str(exc)
            return None
        assert (melt[1] if carried else mass[0, 1] / 1e-8) == pytest.approx(0.5)
        return mass[0, 1] / 1e-8 if carried else melt[1]

    assert residual(5e-13) == 0.0
    assert residual(2e-12) is None


@pytest.mark.physics_invariant
def test_without_a_repeat_the_sub_step_follows_the_step_limit_alone(monkeypatch):
    """A one-node layer whose speed falls tenfold below a pore melt of 0.48 lengthens its sub-step.

    No sub-step is repeated, so no cap on the growth applies: the second
    sub-step is about 11.2 times the first, set by the slower node alone, and the step
    of 40 s ends in 7 sub-steps.
    """
    calls = _attempts(monkeypatch)
    out = drain_mush_layers(
        np.array([0.5]),
        [np.arange(1)],
        np.ones(1),
        np.ones(1),
        lambda p, index: np.where(p > 0.48, 1.0, 0.1) * p**2,
        np.array([1.0e-12]),
        40.0,
    )
    assert out.repeated == 0
    assert out.elapsed == pytest.approx(40.0, rel=1e-12)
    assert out.n_substeps == len(calls) == 7
    assert 11.0 < calls[1][0] / calls[0][0] < 11.3


@pytest.mark.physics_invariant
@pytest.mark.filterwarnings('ignore:overflow encountered in divide:RuntimeWarning')
def test_a_drainage_out_of_sub_steps_leaves_the_rest_undrained(caplog):
    """A drainage that runs out of sub-steps, or whose repeat cannot shorten, stops and says so.

    With a budget of 1 sub-step the fed empty node repeats its first sub-step
    and stops with nothing drained; with 2 it drains the repeat only. A node
    so permeable that its share overflows to infinity gives a repeat of zero
    length, and the drainage stops at once. Each stop is logged.
    """
    caplog.set_level('WARNING', logger=_DRAIN_LOG)
    one = _fed_node(max_substeps=1)
    assert (one.n_substeps, one.repeated, one.elapsed, one.returned) == (1, 1, 0.0, 0.0)
    np.testing.assert_array_equal(one.psi, [0.5, 0.0])
    two = _fed_node(max_substeps=2)
    assert (two.n_substeps, two.repeated) == (2, 1)
    assert 0.0 < two.elapsed < 1.0e-8
    assert two.psi[1] > 0.0
    huge = _fed_node(mobility=(4.0e-3, 2.0e307), tau=(1.0, 5.0e-308), seconds=100.0)
    assert (huge.elapsed, huge.repeated, huge.returned) == (0.0, 1, 0.0)
    partial = _fed_node(mobility=(1.0, 0.0), seconds=1.0, max_substeps=1)
    assert partial.elapsed == pytest.approx(0.4)
    complete = _fed_node(mobility=(1.0, 0.0), seconds=0.4, max_substeps=1)
    assert complete.elapsed == pytest.approx(0.4)
    stops = [r.getMessage() for r in caplog.records]
    assert len(stops) == 4 and all('s undrained' in m for m in stops)
    assert 'attempts = 1,' in stops[0] and '0 of 0.4 s integrated' in stops[0]
    assert '100 s undrained' in stops[2]
    assert '0.6 s undrained' in stops[3]


@pytest.mark.physics_invariant
def test_stalled_column_reports_undrained_time_and_conserves_both_stocks(caplog):
    """At a mobility ratio of 1e12, all 8 attempts can fail without any transfer."""
    caplog.set_level('WARNING', logger=_DRAIN_LOG)
    column = _fed_column((1.0, 1.0e12), (1.0, 1.0))
    tracer = np.array([[0.7, 0.0], [1e-16, 0.0]])
    out = drain_mush_layers(
        np.array([0.5, 0.0]), *column, 0.4, substep_fraction=1.0, max_substeps=8, tracer=tracer
    )
    assert (out.n_substeps, out.repeated, out.elapsed) == (8, 8, 0.0)
    assert out.psi @ column[1] + out.returned == pytest.approx(0.5, rel=1e-14)
    np.testing.assert_allclose(out.tracer @ column[1] + out.left, tracer[:, 0], rtol=1e-14)
    warnings = [r for r in caplog.records if r.name == _DRAIN_LOG and r.levelname == 'WARNING']
    assert len(warnings) == 1
    assert '0.4 s undrained' in warnings[0].getMessage()


@pytest.mark.physics_invariant
def test_full_turnover_accepts_roundoff_in_the_trial_density():
    """A small upper node receives the lower node's tracer and passes it on in 1 s."""
    volume = np.array([620607.2618005902, 0.9195744618976646])
    out = drain_mush_layers(
        np.array([volume[1] / volume[0], 0.0]),
        [np.arange(2)],
        volume,
        np.ones(2),
        lambda p, index: volume[index],
        np.full(2, 1e-12),
        1.0,
        substep_fraction=1.0,
        tracer=np.array([[1.0, 0.0]]),
    )
    assert (out.n_substeps, out.repeated) == (1, 0)
    assert out.psi @ volume + out.returned == pytest.approx(volume[1], rel=1e-14)
    np.testing.assert_allclose(out.tracer @ volume + out.left, volume[:1], rtol=1e-14)
    np.testing.assert_allclose(out.tracer, [[0.5, 0.0]], rtol=1e-14)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('lower_trial', [1.0, 32.0])
def test_trial_density_sets_the_roundoff_limit_per_species(monkeypatch, lower_trial):
    """A higher trial density in another node or species cannot mask a deficit above 1e-12."""
    column = _fed_column((1.0, 1.0), (1.0, 1.0))
    psi = np.full(2, 0.5)
    tracer = np.array([[1.0, 0.0], [100.0, 100.0]])
    fluxes = layer_drainage._layer_fluxes(psi, *column)

    def advance(deficit):
        """Set the upper trial density to 8 kg/m3 and the final one to -8 times deficit."""
        gain = lower_trial - tracer[0, 0]
        changes = iter(((gain, 8.0), (-gain, -8.0 * (1.0 + 2.0 * deficit))))

        def rates(*args):
            """Prescribe the two tracer rates in kg/m3/s."""
            rate = np.array([next(changes), (0.0, 0.0)])
            return np.zeros(2), rate, 0.0, np.zeros(2), 1.0

        monkeypatch.setattr(layer_drainage, '_rates', rates)
        try:
            _, mass, *_ = layer_drainage._substep(
                psi, tracer, column, fluxes, (psi, psi), 1.0, 1.0
            )
        except RuntimeError as exc:
            assert 'left a node' in str(exc)
            return None
        return mass[0, 1]

    assert advance(0.999e-12) == 0.0
    assert advance(1.001e-12) is None


@pytest.mark.physics_invariant
def test_the_stage_guard_measures_melt_and_carried_mass_against_their_stock():
    """A sub-step with no bound on its second stage stops on a negative node, against its stock.

    One sub-step of 0.4 s drives a carried row of 1e-16 in the fed node to
    -0.00539 of its largest value while the melt stays positive, and one of
    1.3571e9 s drives a fed node of pore melt 5e-7 to -7.28e-7 of its stock,
    3.6e-13 in volume fraction. Both stop with the error. The same melt
    without the carried rows gives a positive state.
    """

    def substep(psi, mobility, dt, tracer=None):
        psi = np.asarray(psi, dtype=float)
        column = _fed_column(mobility, (1.0, 1.0e-12))
        fluxes = layer_drainage._layer_fluxes(psi, *column)
        bounds = (np.ones(2), np.ones(2))
        return layer_drainage._substep(psi, tracer, column, fluxes, bounds, dt, np.inf)

    carried = ([0.5, 0.04], [1.0, 2.82], 0.4)
    with pytest.raises(RuntimeError, match=r'left a node at -0\.00539 of its stock'):
        substep(*carried, tracer=np.array([[0.0, 1.0], [1.0e-16, 0.0]]))
    psi, *_, share = substep(*carried)
    assert np.all(psi > 0.0) and share > 1.0
    with pytest.raises(RuntimeError, match=r'left a node at -7\.28e-07 of its stock'):
        substep([5.0e-7, 0.0], [1.0, 1.0e8], 1.3571e9)
