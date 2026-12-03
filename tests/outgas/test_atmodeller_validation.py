"""Validation of the atmodeller wrapper on real solves.

Module under test: ``proteus.outgas.atmodeller`` with atmodeller 2.1.1, the default
``outgas.atmodeller`` settings (default solubility laws, condensates on).

See ``docs/Validation/outgas/atmodeller.md``.
"""

from __future__ import annotations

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
