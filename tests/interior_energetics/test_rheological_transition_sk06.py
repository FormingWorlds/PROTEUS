"""Validation of the rheological transition against Scott & Kohlstedt (2006).

Source under test: the Aragog viscosity blend of the mixed phase
(``aragog.eos.entropy_phase.EntropyPhaseEvaluator``) with the PROTEUS settings of
``input/all_options.toml`` (``rfront_loc``, ``rfront_wid``, ``solid_log10visc``,
``melt_log10visc``, ``matprop_smooth_width``), on the P-S tables that the run generates
from PALEOS MgSiO3.

Invariant checked: in melt volume fraction, the mean slope of ln(eta) over 0 to 0.25 lies
near the diffusion-creep value of Scott & Kohlstedt (2006), alpha = 21 +- 1, at the
default width and below it at a width of 0.15, at 25, 50 and 120 GPa.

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
PHI_V = np.linspace(0.0, 0.30, 31)
PHI_FIT = 0.25

# Mean slope ln(eta(0) / eta(0.25)) / 0.25 in volume fraction, pinned, per width and pressure.
ALPHA_PINNED = {
    0.2: (21.392215, 22.087141, 23.19821),
    0.15: (12.376133, 12.9279, 13.82546),
}


@pytest.fixture(scope='module')
def blend(tmp_path_factory):
    """Viscosity of the blend against melt volume fraction at each pressure and width."""
    from aragog.eos.entropy import EntropyEOS
    from aragog.eos.entropy_phase import EntropyPhaseEvaluator

    from proteus.config import read_config_object
    from proteus.interior_energetics.aragog_phase import _phase_params_from_config
    from proteus.interior_struct.zalmoxis import generate_spider_tables

    cfg = read_config_object(_CONFIG)
    assert cfg.interior_energetics.rfront_wid == WIDTHS[0]
    inp = _phase_params_from_config(cfg)
    eos = EntropyEOS(
        generate_spider_tables(cfg, str(tmp_path_factory.mktemp('eos')))['eos_dir']
    )

    def evaluator(width, P):
        ev = EntropyPhaseEvaluator(
            entropy_eos=eos,
            gravitational_acceleration=10.0,
            rheological_transition_melt_fraction=inp.rheological_transition_melt_fraction,
            rheological_transition_width=width,
            viscosity_solid=inp.viscosity_solid,
            viscosity_liquid=inp.viscosity_liquid,
            matprop_smooth_width=inp.matprop_smooth_width,
        )
        ev.set_pressure(P)
        return ev

    out = {}
    for P_gpa in PRESSURES_GPA:
        P = P_gpa * 1e9
        rho_s, rho_l = evaluator(WIDTHS[0], np.full(1, P)).phase_boundary_densities()
        r = float(rho_s[0] / rho_l[0])
        phi_m = PHI_V / (PHI_V + r * (1.0 - PHI_V))
        S_sol, S_liq = eos.solidus_entropy(P), eos.liquidus_entropy(P)
        for width in WIDTHS:
            ev = evaluator(width, np.full(PHI_V.size, P))
            ev.set_entropy(S_sol + phi_m * (S_liq - S_sol))
            ev.update()
            out[width, P_gpa] = dict(
                r=r,
                phi_m=phi_m,
                melt_fraction=np.asarray(ev.melt_fraction()),
                eta=np.asarray(ev.viscosity()),
            )
    return out


def _alpha(eta):
    """Mean slope of ln(eta) over melt volume fraction 0 to PHI_FIT."""
    i = int(np.argmin(np.abs(PHI_V - PHI_FIT)))
    assert PHI_V[i] == pytest.approx(PHI_FIT, abs=1e-12)
    return float(np.log(eta[0] / eta[i]) / PHI_FIT)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_blend_slope_in_volume_fraction_matches_diffusion_creep(blend, validation_plot):
    """At the default width the slope lies near alpha = 21 +- 1 (diffusion creep, SK06 p. 182)
    and below the grain-boundary-sliding value 32 +- 1 (p. 183); at a width of 0.15 it lies
    below 18. The pinned slopes hold the code values to 1e-6."""
    for width in WIDTHS:
        for k, P_gpa in enumerate(PRESSURES_GPA):
            d = blend[width, P_gpa]
            assert d['r'] > 1.0, f'melt denser than solid at {P_gpa} GPa'
            np.testing.assert_allclose(d['melt_fraction'], d['phi_m'], rtol=0, atol=1e-12)
            assert np.all(np.diff(np.log(d['eta'])) < 0.0)
            alpha = _alpha(d['eta'])
            assert alpha == pytest.approx(ALPHA_PINNED[width][k], rel=1e-6)
            if width == 0.2:
                assert 18.0 <= alpha <= 27.0 and alpha < 31.0
            else:
                assert alpha < 18.0

    eta0 = blend[WIDTHS[0], PRESSURES_GPA[0]]['eta'][0]

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
        ax.axvline(PHI_FIT, color=colors[0], lw=0.8, alpha=0.4)
        for k, P_gpa in enumerate(PRESSURES_GPA):
            for width, ls in zip(WIDTHS, ('-', '--')):
                label = f'{P_gpa:g} GPa' if width == WIDTHS[0] else None
                ax.plot(
                    PHI_V,
                    np.log10(blend[width, P_gpa]['eta']),
                    ls=ls,
                    color=colors[k + 1],
                    label=label,
                )
        for width, ls in zip(WIDTHS, ('-', '--')):
            ax.plot([], [], ls=ls, color='0.5', label=f'width {width:g}')
        for a, ls in ((21.0, ':'), (32.0, '-.')):
            ax.plot(
                PHI_V,
                np.log10(eta0 * np.exp(-a * PHI_V)),
                ls=ls,
                color=colors[0],
                label=f'SK06 {a:g}',
            )
        ax.set_xlabel('Melt volume fraction')
        ax.set_ylabel('log10 viscosity [Pa s]')
        ax.set_xlim(0.0, PHI_V[-1])
        ax.minorticks_off()
        ax.set_xticks([0.0, 0.1, 0.2, 0.3])
        ax.locator_params(axis='y', nbins=4)
        ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), frameon=False)
        fig.tight_layout()
        fig.canvas.draw()
        legend_box = ax.get_legend().get_window_extent()
        for line in ax.get_lines():
            xy = ax.transData.transform(line.get_xydata())
            assert legend_box.count_contains(xy) == 0, 'legend covers a line'
        return fig

    validation_plot(figure, 'interior_energetics_rheological_transition_sk06')
