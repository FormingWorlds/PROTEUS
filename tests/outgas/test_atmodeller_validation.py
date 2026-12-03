"""Validation of the atmodeller wrapper on real solves.

Module under test: ``proteus.outgas.atmodeller`` with atmodeller 2.1.1, the default
``outgas.atmodeller`` settings (default solubility laws, condensates on).

See ``docs/Validation/outgas/atmodeller.md``.
"""

from __future__ import annotations

from unittest.mock import patch

import attrs
import numpy as np
import pytest

pytest.importorskip('atmodeller')

from proteus.config._outgas import Atmodeller  # noqa: E402
from tests.outgas._atmodeller_fake import make_config, make_row  # noqa: E402

pytestmark = [pytest.mark.reference_pinned, pytest.mark.timeout(900)]

_T = (1500.0, 2000.0, 2500.0, 3000.0, 3500.0)
_SHIFT = (-2.0, 0.0, 2.0)
# Element budgets [kg]: H of about one Earth ocean; C, N and S of the order of the bulk silicate Earth.
_BUDGET = {'H': 1.6e20, 'C': 1.0e20, 'N': 4.0e18, 'S': 3.0e20}
_CLOSURE_RTOL = 1e-6  # the closure the wrapper requires on every solve of a run


def _default_config(shift):
    config = make_config(shift=shift)
    defaults = Atmodeller()
    for f in attrs.fields(Atmodeller):
        setattr(config.outgas.atmodeller, f.name, getattr(defaults, f.name))
    return config


@pytest.mark.physics_invariant
def test_element_budgets_close_across_temperature_and_redox(validation_plot):
    """Over 1500-3500 K and IW-2 to IW+2 every solve converges, and for H, C, N and S
    the gas, melt and condensed masses sum to the budget within relative 1e-6.

    The sums use the helpfile columns the wrapper writes and the budgets of the input row,
    so a budget lost between the row and the solver constraints also fails.
    """
    from proteus.outgas.atmodeller import calc_surface_pressures_atmodeller

    err = {el: np.zeros((len(_SHIFT), len(_T))) for el in _BUDGET}
    for i, shift in enumerate(_SHIFT):
        config = _default_config(shift)
        for j, T in enumerate(_T):
            row = make_row(T, **_BUDGET)
            calc_surface_pressures_atmodeller({'output': '/tmp'}, config, row)
            assert row['P_surf'] > 0.0
            for el, kg in _BUDGET.items():
                held = sum(row[f'{el}_kg_{r}'] for r in ('atm', 'liquid', 'condensed'))
                err[el][i, j] = abs(held - kg) / kg
    worst = {el: float(e.max()) for el, e in err.items()}
    assert all(w < _CLOSURE_RTOL for w in worst.values()), worst

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        for el, e in err.items():
            ax.semilogy(_T, e.max(axis=0), marker='o', ms=4, label=el)
        ax.axhline(_CLOSURE_RTOL, color='0.5', ls='--', lw=1, label='tolerance')
        ax.set_xlabel('Magma temperature [K]')
        ax.set_ylabel('Closure error')
        ax.set_ylim(1e-16, 1e-4)
        ax.minorticks_off()
        legend = ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5))
        fig.tight_layout()
        fig.canvas.draw()
        assert legend.get_window_extent().x0 > ax.get_window_extent().x1  # no text on a line
        return fig

    validation_plot(figure, 'outgas_atmodeller_element_closure')


_T_IW = (500.0, 1000.0, 2000.0, 4000.0, 8000.0, 8148.0, 8149.0, 10000.0, 12000.0)


@pytest.mark.physics_invariant
def test_o2_target_is_calliope_iw_from_500_to_12000_k(validation_plot):
    """Every solve at 500-12000 K and IW-2 to IW+2 gets CALLIOPE's Hirschmann IW at 1 bar
    plus the offset as its O2 activity, within 1e-12 dex, and converges; the wrapper then
    holds the solved O2 activity to the target within 1e-6 dex.

    atmodeller's own Hirschmann buffer equals CALLIOPE's at 1000-8148 K, so the targets
    agree with it there; the plot shows where the two buffers part.
    """
    import atmodeller.parameters as ap
    from atmodeller.thermodata._redox_buffers import IronWustiteBufferHirschmann
    from calliope.oxygen_fugacity import OxygenFugacity

    from proteus.outgas.atmodeller import calc_surface_pressures_atmodeller

    iw = OxygenFugacity('hirschmann')
    target = np.zeros((len(_SHIFT), len(_T_IW)))
    for i, shift in enumerate(_SHIFT):
        config = _default_config(shift)
        config.outgas.T_floor = _T_IW[0]
        for j, T in enumerate(_T_IW):
            row = make_row(T, H=_BUDGET['H'])
            spy = patch.object(ap, 'FixedActivityConstraint', wraps=ap.FixedActivityConstraint)
            with spy as k:
                calc_surface_pressures_atmodeller({'output': '/tmp'}, config, row)
            target[i, j] = np.log10(k.call_args_list[0].args[0])  # the wrapper's call
            assert target[i, j] == pytest.approx(iw(T, shift), abs=1e-12)
            assert row['P_surf'] > 0.0
    own = IronWustiteBufferHirschmann()
    T_fine = np.linspace(500.0, 12000.0, 231)
    own_iw = np.array([float(own.log10_fugacity(T, 1.0)) for T in T_fine])
    calliope_iw = np.array([iw(T, 0.0) for T in T_fine])
    both = (T_fine >= 1000.0) & (T_fine <= 8148.0)
    np.testing.assert_allclose(own_iw[both], calliope_iw[both], rtol=0, atol=1e-12)

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        ax.plot(T_fine, calliope_iw, label='CALLIOPE IW')
        ax.plot(T_fine, own_iw, '--', label='atmodeller IW')
        ax.plot(_T_IW, target[1], 'o', mfc='none', ms=6, label='passed target')
        ax.set_xlabel('Magma temperature [K]')
        ax.set_ylabel('log$_{10}$ fO$_2$ at IW [bar]')
        legend = ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5))
        fig.tight_layout()
        fig.canvas.draw()
        assert legend.get_window_extent().x0 > ax.get_window_extent().x1  # no text on a line
        return fig

    validation_plot(figure, 'outgas_atmodeller_iw_target')
