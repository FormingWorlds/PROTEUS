"""Slope of the Aragog viscosity blend in melt volume fraction, against Scott & Kohlstedt (2006).

Source under test: the Aragog viscosity blend of the mixed phase
(``aragog.eos.entropy_phase.EntropyPhaseEvaluator`` and ``aragog.jax.phase.evaluate_phase``)
with the PROTEUS settings of ``input/all_options.toml`` (``rfront_loc``, ``rfront_wid``,
``solid_log10visc``, ``melt_log10visc``, ``matprop_smooth_width``, ``rheology.enabled = false``),
on the P-S tables that the run generates from PALEOS MgSiO3.

The blend is a function of melt mass fraction; the experiments give the viscosity in melt
volume fraction. The conversion depends on the solid-to-melt density ratio r, so the tests
give the least-squares slope alpha of ln(eta) over volume fraction 0.02 to 0.25 as a function
of r, for the default width and a width of 0.15. The slopes are pinned and checked against a
closed form of the blend; alpha = 21 +- 1 (diffusion creep) and 32 +- 1 (grain-boundary
sliding) of Scott & Kohlstedt (2006) are the comparison in the plot, not an assertion.

See ``docs/Validation/interior_energetics/aragog_phase.md``.
"""

from __future__ import annotations

import numpy as np
import pytest
from helpers import PROTEUS_ROOT

pytest.importorskip('zalmoxis')

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]

PRESSURES_GPA = (25.0, 50.0, 120.0)
P_REF_GPA = 50.0
WIDTHS = (0.2, 0.15)
R = np.linspace(1.0, 1.3, 31)
R_MID = 15
PHI_V = np.linspace(0.0, 0.30, 31)
FIT = (PHI_V > 0.015) & (PHI_V < 0.255)
I25, I30 = (int(np.flatnonzero(np.isclose(PHI_V, p))[0]) for p in (0.25, 0.30))
SK06_ALPHA = (21.0, 32.0)

# Least-squares alpha at R[::5] = 1.00, 1.05, ..., 1.30, per width.
ALPHA_PINNED = {
    0.2: (30.88028, 28.39116, 26.21502, 24.30248, 22.61315, 21.11389, 19.77732),
    0.15: (20.61749, 18.45207, 16.61791, 15.05288, 13.70816, 12.54512, 11.53301),
}
# PALEOS r at the phase boundary at PRESSURES_GPA, from the PALEOS v2 tables;
# follows the table build, hence rel 1e-3.
R_PALEOS = (1.1928, 1.1275, 1.0672)
# Drop of log10(eta) from volume fraction 0.25 to 0.30 at the default width, at r = 1.0 and 1.3.
DROP_PINNED = (1.730318, 1.116175)


def _phi_m(r):
    """Melt mass fraction from PHI_V at a solid-to-melt density ratio r."""
    return PHI_V / (PHI_V + r * (1.0 - PHI_V))


def _alpha(visc):
    """Least-squares slope of -ln(visc) over the volume fractions in FIT."""
    return float(-np.polyfit(PHI_V[FIT], np.log(visc[FIT]), 1)[0])


@pytest.fixture(scope='module')
def blend(tmp_path_factory):
    """Tables, evaluator factory, viscosity and alpha per width and r at P_REF_GPA, PALEOS r."""
    from aragog.eos.entropy import EntropyEOS
    from aragog.eos.entropy_phase import EntropyPhaseEvaluator

    from proteus.config import read_config_object
    from proteus.interior_energetics.aragog_phase import _phase_params_from_config
    from proteus.interior_struct.table_options import (
        BRG_ENTROPY,
        select_value,
        selected_value,
        table_value,
        zalmoxis_module,
    )
    from proteus.interior_struct.zalmoxis import generate_spider_tables

    cfg = read_config_object(PROTEUS_ROOT / 'input' / 'all_options.toml')
    ie = cfg.interior_energetics
    used = (ie.solid_log10visc, ie.melt_log10visc, ie.rfront_loc, ie.rfront_wid)
    assert used + (ie.spider.matprop_smooth_width,) == pytest.approx(
        (22.0, 2.0, 0.4, WIDTHS[0], 0.01), rel=1e-12
    ), 'the pins assume these values of input/all_options.toml'
    assert not ie.aragog.rheology.enabled, 'the pins assume input/all_options.toml rheology off'
    inp = _phase_params_from_config(cfg)
    assert inp.rheological_transition_melt_fraction == ie.rfront_loc
    assert inp.rheological_transition_width == ie.rfront_wid
    assert inp.matprop_smooth_width == ie.spider.matprop_smooth_width
    assert np.log10([inp.viscosity_solid, inp.viscosity_liquid]) == pytest.approx(
        [ie.solid_log10visc, ie.melt_log10visc], rel=1e-12
    )
    outdir, before = str(tmp_path_factory.mktemp('eos')), selected_value(BRG_ENTROPY)
    select_value(BRG_ENTROPY, cfg, outdir)
    eos_dir = generate_spider_tables(cfg, outdir)['eos_dir']
    zalmoxis_module(BRG_ENTROPY).set_brg_entropy(before)
    assert table_value(BRG_ENTROPY, eos_dir) == cfg.interior_struct.zalmoxis.brg_entropy
    eos = EntropyEOS(eos_dir)

    def make_evaluator(width, P_gpa, phi_m, viscosity_liquid=inp.viscosity_liquid):
        """Updated numpy evaluator at melt mass fractions phi_m and one pressure."""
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
        return ev

    visc = {
        w: np.array([make_evaluator(w, P_REF_GPA, _phi_m(r)).viscosity() for r in R])
        for w in WIDTHS
    }
    alpha = {w: np.array([_alpha(v) for v in visc[w]]) for w in WIDTHS}
    r_paleos = []
    for P_gpa in PRESSURES_GPA:
        rho_s, rho_l = make_evaluator(WIDTHS[0], P_gpa, PHI_V).phase_boundary_densities()
        r_paleos.append(float(rho_s[0] / rho_l[0]))
    return dict(
        cfg=cfg,
        inp=inp,
        eos_dir=eos_dir,
        make_evaluator=make_evaluator,
        visc=visc,
        alpha=alpha,
        r_paleos=r_paleos,
    )


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_blend_slope_against_density_ratio(blend, validation_plot):
    """Scott & Kohlstedt (2006, EPSL 246, 177) fit eta ~ exp(-alpha phi_v): alpha = 21 +- 1
    and 32 +- 1. The blend's alpha(r) is pinned, equals a closed form of the blend, falls
    with r and with a sharper blend; the 0.25 to 0.30 drop is pinned. The closed form holds
    for a melt mass fraction up to 0.5 and with ``rheology.enabled = false``."""
    visc, alpha, inp = blend['visc'], blend['alpha'], blend['inp']
    ls, ll = np.log10(inp.viscosity_solid), np.log10(inp.viscosity_liquid)
    for w in WIDTHS:
        assert np.all(np.diff(np.log(visc[w]), axis=1) < 0)
        assert np.all(np.diff(alpha[w]) < 0), f'alpha does not fall with r at width {w}'
        np.testing.assert_allclose(alpha[w][::5], ALPHA_PINNED[w], rtol=1e-6)
        phi = _phi_m(R[:, None])
        smth = 0.5 * (1.0 + np.tanh(phi / inp.matprop_smooth_width))
        wt = 0.5 * (1.0 + np.tanh((phi - inp.rheological_transition_melt_fraction) / w))
        expected = ls - smth * wt * (ls - ll)
        np.testing.assert_allclose(np.log10(visc[w]), expected, rtol=0, atol=1e-12)
    assert np.all(alpha[WIDTHS[1]] < alpha[WIDTHS[0]])
    drop = np.log10(visc[WIDTHS[0]][[0, -1], I25] / visc[WIDTHS[0]][[0, -1], I30])
    np.testing.assert_allclose(drop, DROP_PINNED, rtol=1e-6)
    assert 10.0 < alpha[WIDTHS[1]].min() and alpha[WIDTHS[0]].max() < 35.0

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
        for a, ls_ in zip(SK06_ALPHA, (':', '-.')):
            ax.axhspan(a - 1, a + 1, color=colors[0], alpha=0.15, lw=0)
            ax.axhline(a, ls=ls_, color=colors[0], lw=1.0, label=f'SK06 {a:g}')
        for k, r in enumerate(blend['r_paleos']):
            ax.axvline(
                r, color=colors[3], lw=0.8, alpha=0.6, label='PALEOS r' if k == 0 else None
            )
        for w, ls_, c in zip(WIDTHS, ('-', '--'), colors[1:3]):
            ax.plot(R, alpha[w], ls=ls_, color=c, label=f'width {w:g}')
        ax.set_xlabel('Solid-to-melt density ratio r')
        ax.set_ylabel('Slope alpha')
        ax.set_xlim(R[0], R[-1])
        ax.set_ylim(10.0, 35.0)
        ax.minorticks_off()
        ax.locator_params(nbins=4)
        leg = ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), frameon=False)
        fig.tight_layout()
        fig.canvas.draw()
        assert leg.get_window_extent().x0 > ax.get_window_extent().x1, 'legend inside the axes'
        return fig

    validation_plot(figure, 'interior_energetics_rheological_transition_sk06')


@pytest.mark.physics_invariant
def test_blend_slope_scales_with_contrast_and_holds_at_every_pressure(blend):
    """At R[R_MID], alpha halves with half the log10 viscosity contrast, is the same at
    25, 50 and 120 GPa, and the JAX evaluator gives the numpy viscosity."""
    import jax.numpy as jnp
    from aragog.jax.eos import EntropyEOS_JAX
    from aragog.jax.phase import evaluate_phase

    from proteus.interior_energetics.aragog_phase import build_jax_phase_params

    make, inp = blend['make_evaluator'], blend['inp']
    phi, ref = _phi_m(R[R_MID]), blend['alpha'][WIDTHS[0]][R_MID]
    half = np.sqrt(inp.viscosity_solid * inp.viscosity_liquid)
    visc_half = make(WIDTHS[0], P_REF_GPA, phi, viscosity_liquid=half).viscosity()
    assert _alpha(visc_half) == pytest.approx(ref / 2, rel=1e-9)
    for P_gpa in PRESSURES_GPA:
        assert _alpha(make(WIDTHS[0], P_gpa, phi).viscosity()) == pytest.approx(ref, rel=1e-9)

    ev = make(WIDTHS[0], P_REF_GPA, phi)
    props = evaluate_phase(
        EntropyEOS_JAX(blend['eos_dir']),
        build_jax_phase_params(blend['cfg']),
        jnp.asarray(ev.pressure),
        jnp.asarray(ev.entropy),
    )
    np.testing.assert_allclose(
        np.log10(np.asarray(props.viscosity)), np.log10(ev.viscosity()), rtol=0, atol=1e-12
    )


@pytest.mark.physics_invariant
def test_paleos_density_ratio_and_volume_fraction_from_aragog_densities(blend):
    """The PALEOS r at 25, 50 and 120 GPa is pinned (it follows the table build), and the
    volume fraction from the Aragog mixed density equals PHI_V within 1e-4 from 0.01 up."""
    np.testing.assert_allclose(blend['r_paleos'], R_PALEOS, rtol=1e-3)
    for P_gpa, r in zip(PRESSURES_GPA, blend['r_paleos']):
        ev = blend['make_evaluator'](WIDTHS[0], P_gpa, _phi_m(r))
        phi_v = _phi_m(r) * ev.density() / ev.phase_boundary_densities()[1]
        np.testing.assert_allclose(phi_v[1:], PHI_V[1:], rtol=0, atol=1e-4)
