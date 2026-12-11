"""Slope of the Aragog viscosity blend in melt volume fraction, against Scott & Kohlstedt (2006).

Source under test: the Aragog viscosity blend of the mixed phase
(``aragog.eos.entropy_phase.EntropyPhaseEvaluator`` and ``aragog.jax.phase.evaluate_phase``)
with the PROTEUS settings of ``input/all_options.toml`` (``rfront_loc``, ``rfront_wid``,
``solid_log10visc``, ``melt_log10visc``, ``matprop_smooth_width``), on the P-S tables that the
run generates from PALEOS MgSiO3.

The blend is a function of melt mass fraction; the experiments give the viscosity in melt
volume fraction. The conversion depends on the solid-to-melt density ratio r, so the test
gives the least-squares slope alpha of ln(eta) over volume fraction 0.02 to 0.25 as a function
of r, for the default width and a width of 0.15, next to alpha = 21 +- 1 (diffusion creep) and
32 +- 1 (grain-boundary sliding) of Scott & Kohlstedt (2006).

See ``docs/Validation/interior_energetics/rheological_transition.md``.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

pytest.importorskip('zalmoxis')

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]

_CONFIG = os.path.join(os.path.dirname(__file__), '..', '..', 'input', 'all_options.toml')
PRESSURES_GPA = (25.0, 50.0, 120.0)
WIDTHS = (0.2, 0.15)
R = np.linspace(1.0, 1.3, 31)
PHI_V = np.linspace(0.0, 0.30, 31)
FIT = (PHI_V > 0.015) & (PHI_V < 0.255)

# Least-squares alpha at r = 1.00, 1.05, ..., 1.30 (R[::5]), per width.
ALPHA_PINNED = {
    0.2: (30.88028, 28.39116, 26.21502, 24.30248, 22.61315, 21.11389, 19.77732),
    0.15: (20.61749, 18.45207, 16.61791, 15.05288, 13.70816, 12.54512, 11.53301),
}
# PALEOS r at the phase boundary at PRESSURES_GPA; follows the table build, hence rel 1e-3.
R_PALEOS = (1.2886, 1.2621, 1.2229)
# Drop of log10(eta) from volume fraction 0.25 to 0.30 at the default width, at r = 1.0 and 1.3.
DROP_PINNED = (1.730318, 1.116175)


def _phi_m(r):
    """Melt mass fraction from PHI_V at a solid-to-melt density ratio r."""
    return PHI_V / (PHI_V + r * (1.0 - PHI_V))


@pytest.fixture(scope='module')
def blend(tmp_path_factory):
    """Tables, evaluator factory and viscosity per width and r at 50 GPa."""
    from aragog.eos.entropy import EntropyEOS
    from aragog.eos.entropy_phase import EntropyPhaseEvaluator

    from proteus.config import read_config_object
    from proteus.interior_energetics.aragog_phase import _phase_params_from_config
    from proteus.interior_struct.zalmoxis import generate_spider_tables

    cfg = read_config_object(_CONFIG)
    assert cfg.interior_energetics.rfront_wid == WIDTHS[0]
    inp = _phase_params_from_config(cfg)
    eos_dir = generate_spider_tables(cfg, str(tmp_path_factory.mktemp('eos')))['eos_dir']
    eos = EntropyEOS(eos_dir)

    def eta(width, P_gpa, phi_m, viscosity_liquid=inp.viscosity_liquid, ev_out=None):
        ev = EntropyPhaseEvaluator(
            entropy_eos=eos,
            gravitational_acceleration=10.0,
            rheological_transition_melt_fraction=inp.rheological_transition_melt_fraction,
            rheological_transition_width=width,
            viscosity_solid=inp.viscosity_solid,
            viscosity_liquid=viscosity_liquid,
            matprop_smooth_width=inp.matprop_smooth_width,
        )
        P = P_gpa * 1e9
        S_sol, S_liq = eos.solidus_entropy(P), eos.liquidus_entropy(P)
        ev.set_pressure(np.full(phi_m.size, P))
        ev.set_entropy(S_sol + phi_m * (S_liq - S_sol))
        ev.update()
        if ev_out is not None:
            ev_out.append(ev)
        return np.asarray(ev.viscosity())

    grid = {(w, k): eta(w, 50.0, _phi_m(r)) for w in WIDTHS for k, r in enumerate(R)}
    return dict(cfg=cfg, inp=inp, eos_dir=eos_dir, eta=eta, grid=grid)


def _alpha(eta):
    """Least-squares slope of -ln(eta) over the volume fractions in FIT."""
    return float(-np.polyfit(PHI_V[FIT], np.log(eta[FIT]), 1)[0])


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_blend_slope_in_volume_fraction_against_density_ratio(blend, validation_plot):
    """alpha(r) per width, pinned, falls with r and with a sharper blend; alpha scales with
    the viscosity contrast and does not depend on pressure at a fixed r; the JAX path gives
    the numpy viscosity; PALEOS r and the volume fraction from Aragog's densities are checked."""
    grid, eta = blend['grid'], blend['eta']
    alpha = {w: np.array([_alpha(grid[w, k]) for k in range(R.size)]) for w in WIDTHS}
    for w in WIDTHS:
        assert np.all(
            np.diff(np.log(np.stack([grid[w, k] for k in range(R.size)])), axis=1) < 0
        )
        assert np.all(np.diff(alpha[w]) < 0), f'alpha does not fall with r at width {w}'
        np.testing.assert_allclose(alpha[w][::5], ALPHA_PINNED[w], rtol=1e-6)
    assert np.all(alpha[WIDTHS[1]] < alpha[WIDTHS[0]])
    drop = [np.log10(grid[WIDTHS[0], k][25] / grid[WIDTHS[0], k][30]) for k in (0, R.size - 1)]
    np.testing.assert_allclose(drop, DROP_PINNED, rtol=1e-6)

    inp, r_mid = blend['inp'], R[15]
    half = np.sqrt(inp.viscosity_solid * inp.viscosity_liquid)
    a_half = _alpha(eta(WIDTHS[0], 50.0, _phi_m(r_mid), viscosity_liquid=half))
    assert a_half == pytest.approx(alpha[WIDTHS[0]][15] / 2, rel=1e-9)

    r_paleos = []
    for P_gpa in PRESSURES_GPA:
        a_p = _alpha(eta(WIDTHS[0], P_gpa, _phi_m(r_mid)))
        assert a_p == pytest.approx(alpha[WIDTHS[0]][15], rel=1e-9), f'{P_gpa} GPa'
        evs = []
        eta(WIDTHS[0], P_gpa, PHI_V, ev_out=evs)
        rho_s, rho_l = evs[0].phase_boundary_densities()
        r = float(rho_s[0] / rho_l[0])
        r_paleos.append(r)
        evs = []
        eta(WIDTHS[0], P_gpa, _phi_m(r), ev_out=evs)
        phi_v = _phi_m(r) * np.asarray(evs[0].density()) / np.asarray(rho_l)
        np.testing.assert_allclose(phi_v[PHI_V > 0.015], PHI_V[PHI_V > 0.015], atol=1e-4)
    np.testing.assert_allclose(r_paleos, R_PALEOS, rtol=1e-3)

    import jax

    jax.config.update('jax_enable_x64', True)
    import jax.numpy as jnp
    from aragog.eos.entropy import EntropyEOS
    from aragog.jax.eos import EntropyEOS_JAX
    from aragog.jax.phase import evaluate_phase

    from proteus.interior_energetics.aragog_phase import build_jax_phase_params

    eos = EntropyEOS(blend['eos_dir'])
    P = 50e9
    S = eos.solidus_entropy(P) + _phi_m(r_mid) * (
        eos.liquidus_entropy(P) - eos.solidus_entropy(P)
    )
    props = evaluate_phase(
        EntropyEOS_JAX(blend['eos_dir']),
        build_jax_phase_params(blend['cfg']),
        jnp.full(PHI_V.size, P),
        jnp.asarray(S),
    )
    np.testing.assert_allclose(
        np.log10(np.asarray(props.viscosity)), np.log10(grid[WIDTHS[0], 15]), atol=1e-12
    )

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
        for a, ls in ((21.0, ':'), (32.0, '-.')):
            ax.axhspan(a - 1, a + 1, color=colors[0], alpha=0.15, lw=0)
            ax.axhline(a, ls=ls, color=colors[0], lw=1.0, label=f'SK06 {a:g}')
        for k, r in enumerate(r_paleos):
            ax.axvline(
                r, color=colors[3], lw=0.8, alpha=0.6, label='PALEOS r' if k == 0 else None
            )
        for w, ls, c in zip(WIDTHS, ('-', '--'), colors[1:3]):
            ax.plot(R, alpha[w], ls=ls, color=c, label=f'width {w:g}')
        ax.set_xlabel('Solid-to-melt density ratio r')
        ax.set_ylabel('Slope alpha')
        ax.set_xlim(R[0], R[-1])
        ax.set_ylim(10.0, 35.0)
        ax.minorticks_off()
        ax.locator_params(nbins=4)
        leg = ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), frameon=False)
        fig.tight_layout()
        fig.canvas.draw()
        assert leg.get_window_extent().x0 > ax.get_window_extent().x1, 'legend covers a line'
        return fig

    validation_plot(figure, 'interior_energetics_rheological_transition_sk06')
