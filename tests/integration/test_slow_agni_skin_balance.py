"""Slow test: a hot, thick AGNI column at the default solver tolerance carries the skin flux.

In radiative-convective equilibrium every level of the column carries the same net flux,
which with a conductive skin is F_t = k (T_magma - T_surf) / d (Nicholls et al. 2025,
MNRAS, https://doi.org/10.1093/mnras/stae2772, Eq. 11 and 18). AGNI accepts a solve when
the 4-norm of its n = num_levels + 1 flux residuals is below atol + rtol c_max, with c_max
the largest |net flux| of the 4 deepest levels. Every level flux differs from F_t by a
partial sum of those residuals, so by Hoelder's inequality
|F_i - F_t| < n^(3/4) (atol + rtol c_max) at every level. The test asserts that bound with
rtol fixed at 3e-2 on a cold start at 4168 K and 154 bar, where a solve at the earlier
default 0.15 is accepted at F_atm = 3.0 F_t, outside the bound.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
from helpers import PROTEUS_ROOT

from proteus import Proteus
from proteus.atmos_clim.agni import (
    activate_julia,
    init_agni_atmos,
    run_agni,
    update_agni_atmos,
)
from proteus.atmos_clim.common import get_spfile_path
from proteus.atmos_clim.surface_skin import update_surface_skin
from proteus.star.wrapper import write_spectrum
from proteus.utils.coupler import ZeroHelpfileRow
from proteus.utils.data import download_spectral_file
from tests.integration.test_integration_agni_transparent_limit import _stellar_spectrum

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]

RUN_NIGHTLY = os.environ.get('PROTEUS_CI_NIGHTLY', '0') == '1'

# Relative tolerance the bound is built from: the PROTEUS default, fixed here so that a
# looser default fails the test instead of widening its bound.
RTOL_BOUND = 3e-2

# Row at t = 462 yr of a minimal.toml run with Honeyside 48 (magma ocean, 154 bar).
STATE = {
    'T_magma': 4168.3229,  # [K]
    'T_surf': 3211.9295,  # [K], initial guess
    'P_surf': 154.00202,  # [bar]
    'gravity': 7.7566170,  # [m s-2]
    'R_int': 7.1671060e6,  # [m]
    'R_xuv': 7.9599448e6,  # [m]
    'p_xuv': 5.0e-5,  # [bar]
    'M_planet': 5.9716770e24,  # [kg]
    'R_obs': 7.7274538e6,  # [m]
}
VMR = {
    'H2O': 6.977804e-04,
    'CO2': 2.860070e-01,
    'O2': 4.559018e-01,
    'H2': 6.364523e-05,
    'CH4': 1.637101e-16,
    'CO': 2.573298e-01,
}
PROFILE = PROTEUS_ROOT / 'tests' / 'data' / 'agni_skin_balance' / 'profile_honeyside48.json'


def _solve(tmpdir):
    """Solve the column from the default isothermal guess; return the output and arrays.

    Returns
    ----------
        output : dict
            Output of `run_agni`.
        state : dict
            Level pressures `p` [Pa], net fluxes `flux` [W m-2], skin flux `F_t` [W m-2],
            residual count `n`, atol and the transparent flag.
    """
    runner = Proteus(config_path=PROTEUS_ROOT / 'input' / 'dummy.toml')
    cfg = runner.config
    cfg.atmos_clim.module = 'agni'
    cfg.atmos_clim.surf_state = 'skin'
    cfg.atmos_clim.rayleigh = True
    cfg.atmos_clim.spectral_group = 'Honeyside'
    cfg.atmos_clim.spectral_bands = '48'
    cfg.interior_energetics.module = 'dummy'
    cfg.interior_struct.module = 'dummy'
    cfg.params.out.path = str(Path(tmpdir) / 'output')
    cfg.params.out.plot_mod = 0
    cfg.params.out.write_mod = 0
    runner.init_directories()
    dirs = runner.directories
    if not os.path.isfile(get_spfile_path(dirs['fwl'], cfg)):
        download_spectral_file('Honeyside', '48')

    # AGNI inserts a stellar spectrum into its copy of the spectral file; F_ins is 0.
    os.makedirs(dirs['output/data'], exist_ok=True)
    write_spectrum(*_stellar_spectrum(), {'Time': 0.0, 'age_star': 4.6e9}, dirs['output'])

    hf_row = ZeroHelpfileRow()
    hf_row.update(STATE)
    total = STATE['P_surf']
    for gas, vmr in VMR.items():
        hf_row[f'{gas}_vmr'] = vmr
        hf_row[f'{gas}_bar'] = vmr * total
    update_surface_skin(cfg, hf_row)

    activate_julia(dirs, 0)
    atmos = init_agni_atmos(dirs, cfg, hf_row)
    atmos = update_agni_atmos(atmos, hf_row, dirs, cfg)
    atmos, output = run_agni(atmos, 10, dirs, cfg, hf_row, write_data=False)
    state = {
        'p': np.array(atmos.pl, copy=True),
        'flux': np.array(atmos.flux_tot, copy=True),
        'F_t': float((atmos.tmp_magma - atmos.tmp_surf) * atmos.skin_k / atmos.skin_d),
        'n': int(atmos.nlev_c) + 1,
        'atol': float(cfg.atmos_clim.agni.solution_atol),
        'transparent': bool(atmos.transparent),
        'bound': np.array(atmos.layer_isbound, copy=True),
        'gl': np.array(atmos.gl, copy=True),
    }
    return output, state


def _bound(state):
    """Hoelder bound on |F_i - F_t| [W m-2] for a solve accepted at RTOL_BOUND."""
    c_max = np.max(np.abs(state['flux'][-4:]))
    return state['n'] ** 0.75 * (state['atol'] + RTOL_BOUND * c_max)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.skipif(
    not RUN_NIGHTLY, reason='AGNI test requires Julia/AGNI binaries (nightly only)'
)
def test_hot_thick_column_carries_the_skin_flux_within_the_acceptance_bound(validation_plot):
    """Nicholls et al. 2025 Eq. 11 and 18: every level of an accepted column carries F_t to
    within n^(3/4) (atol + 3e-2 c_max); at 4168 K and 154 bar this bound is about 0.57 F_t,
    and a solve accepted at rtol 0.15 (F_atm = 3.0 F_t) lies outside it."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output, state = _solve(tmpdir)

    assert output['agni_converged'] is True
    assert not state['transparent']
    assert state['n'] == 51
    # A column the planet holds: every layer bound, gravity near its surface value.
    assert np.all(state['bound'])
    assert np.allclose(state['gl'], STATE['gravity'], rtol=0.1)
    assert output['F_atm'] == pytest.approx(state['flux'][0], rel=1e-12)
    # Skin flux of a 2 W m-1 K-1, 1 cm skin over a 4168 K magma: positive, order 1e5 W m-2.
    assert 1e4 < state['F_t'] < 1e6
    bound = _bound(state)
    assert bound < 0.6 * state['F_t']
    excess = np.abs(state['flux'] - state['F_t'])
    assert np.all(excess < bound), (np.max(excess) / state['F_t'], bound / state['F_t'])

    factory = _figure()
    _assert_legend_clear(factory())
    validation_plot(factory, 'atmos_clim_agni_skin_balance')


def _figure():
    """Return a factory for the stored F_i / F_t profiles at rtol 3e-2 and 0.15 against pressure."""

    def figure():
        import matplotlib.pyplot as plt

        data = json.loads(PROFILE.read_text())
        p_bar = np.asarray(data['p_Pa']) / 1e5
        bound = data['bound_over_F_t']
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.axvspan(1 - bound, 1 + bound, alpha=0.15, label='Bound at rtol 3e-2')
        ax.axvline(1.0, ls=':', lw=1, color='0.5', label='$F_i = F_t$')
        ax.plot(data['flux_over_F_t'], p_bar, label='rtol 3e-2 (default)')
        ax.plot(data['flux_over_F_t_rtol015'], p_bar, '--', label='rtol 0.15')
        ax.set_xlim(0.0, 3.2)
        ax.set_yscale('log')
        ax.invert_yaxis()
        ax.set_xlabel('Flux ratio $F_i / F_t$')
        ax.set_ylabel('Pressure [bar]')
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2)
        fig.tight_layout()
        return fig

    return figure


def _assert_legend_clear(fig):
    """Assert that no line vertex lies inside the legend box, in display coordinates."""
    fig.canvas.draw()
    ax = fig.axes[0]
    box = ax.get_legend().get_window_extent()
    for line in ax.get_lines():
        xy = ax.transData.transform(line.get_xydata())
        assert not box.count_contains(xy), line.get_label()
