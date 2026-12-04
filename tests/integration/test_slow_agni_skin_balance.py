"""Slow test: a hot, thick AGNI column at the default solver tolerance keeps the skin flux.

In radiative-convective equilibrium every level carries the conductive skin flux
F_t = k (T_magma - T_surf) / d (Nicholls et al. 2025, MNRAS,
https://doi.org/10.1093/mnras/stae2772, Eq. 11 and 18). AGNI accepts a solve when the
4-norm of its n = num_levels + 1 flux residuals is below atol + rtol c_max. F_i - F_t is a sum
of at most n residuals (the flux differences below level i and F_bottom - F_t), so by Hoelder's
inequality |F_i - F_t| < n^(3/4) (atol + rtol c_max) at every level. The test asserts this
bound and AGNI's acceptance value itself, with rtol fixed at 3e-3, on the first-row solve of
a state at 4168 K and 154 bar, and that PROTEUS hands AGNI the skin, the boundary condition
and the planet of the helpfile row. It also asserts that every level is within 1e-2 F_t of
F_t and of the stored profile; this limit comes from measured solves, not from the bound.
`_write_profile()` writes the stored profile that the plot draws; call it with the repository
root and tests/helpers on sys.path.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from helpers import PROTEUS_ROOT

import proteus.atmos_clim.agni as agni_mod
from proteus import Proteus
from proteus.atmos_clim.common import get_spfile_path
from proteus.atmos_clim.surface_skin import agni_sol_type, update_surface_skin
from proteus.star.wrapper import write_spectrum
from proteus.utils.constants import const_G
from proteus.utils.coupler import ZeroHelpfileRow
from proteus.utils.data import download_spectral_file
from tests.integration.test_integration_agni_transparent_limit import _stellar_spectrum

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]

log = logging.getLogger(__name__)

RUN_NIGHTLY = os.environ.get('PROTEUS_CI_NIGHTLY', '0') == '1'

# Relative tolerance the bound is built from: the PROTEUS default, fixed here so that a
# looser default fails the test instead of widening its bound.
RTOL_BOUND = 3e-3
# p of the p-norm AGNI accepts on (cost_exponent, 4 at the AGNI pin; PROTEUS passes none).
COST_EXPONENT = 4.0
# Largest |F_i / F_t - 1| at any level: measured 2.8e-3 on Linux and 4.5e-4 on macOS at 3e-3;
# the stored solve at 3e-2 has 0.31.
FLUX_BALANCE_LIMIT = 1e-2
# Largest difference of the live F_i / F_t from the stored profile the plot draws: measured
# 2.3e-3 on Linux and 4.8e-7 on macOS, where the stored profile was made.
STORED_PROFILE_LIMIT = 1e-2

# Row at t = 462 yr of a minimal.toml run with Honeyside 48 (magma ocean, 154 bar).
STATE = {
    'T_magma': 4168.3229,  # [K]
    'P_surf': 154.00202,  # [bar]
    'gravity': 7.7566170,  # [m s-2]
    'R_int': 7.1671060e6,  # [m]
    'M_int': 5.9696044e24,  # [kg]
    'M_planet': 5.9716770e24,  # [kg]
    'R_xuv': 7.9599448e6,  # [m]
    'p_xuv': 5.0e-5,  # [bar]
    'R_obs': 7.7274538e6,  # [m]
    'axial_period': 3.1558147e7,  # [s]
    'hill_radius': 1.4963428e9,  # [m]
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


def _solve(rtol=None):
    """Solve the column as PROTEUS solves the first row of a run, check it, return its arrays.

    Parameters
    ----------
        rtol : float or None
            solution_rtol for the solve; None keeps the default.

    Returns
    ----------
        state : dict
            Level pressures `p` [Pa], net fluxes `flux` [W m-2], cell-edge gravity `gl`
            [m s-2] and radius `rl` [m], bound flags `bound`, the AGNI skin flux `F_t` and the
            one from the helpfile row `F_t_row` [W m-2], the AGNI skin `k` [W m-1 K-1] and `d`
            [m], the `sol_type` run_agni passes, the planet values AGNI holds, residual count
            `n`, `atol` [W m-2] and the transparent flag.
    """
    # A short temporary folder: the SOCRATES tools read file names of at most 132 bytes.
    with tempfile.TemporaryDirectory() as tmp:
        runner = Proteus(config_path=PROTEUS_ROOT / 'input' / 'dummy.toml')
        cfg = runner.config
        cfg.atmos_clim.module = 'agni'
        cfg.atmos_clim.surf_state = 'skin'
        cfg.atmos_clim.rayleigh = True
        cfg.atmos_clim.spectral_group = 'Honeyside'
        cfg.atmos_clim.spectral_bands = '48'
        if rtol is not None:
            cfg.atmos_clim.agni.solution_rtol = rtol
        cfg.interior_energetics.module = 'dummy'
        cfg.interior_struct.module = 'dummy'
        cfg.params.out.path = str(Path(tmp) / 'output')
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
        hf_row['T_surf'] = STATE['T_magma']  # as the first row of a new run sets it
        for gas, vmr in VMR.items():
            hf_row[f'{gas}_vmr'] = vmr
            hf_row[f'{gas}_bar'] = vmr * STATE['P_surf']
        update_surface_skin(cfg, hf_row)

        agni_mod.activate_julia(dirs, 0)
        star = os.path.join(dirs['output/data'], '0.sflux')  # the file write_spectrum wrote
        atmos = agni_mod.init_agni_atmos(dirs, cfg, hf_row, star)
        atmos = agni_mod.update_agni_atmos(atmos, hf_row, dirs, cfg)
        # loops_total 0 is the first row of a run: easy start, dx_max_ini, 200 Newton steps.
        atmos, output = agni_mod.run_agni(atmos, 0, dirs, cfg, hf_row, write_data=False)
        k, d = hf_row['boundary_layer_conductivity'], hf_row['boundary_layer_thickness']
        state = {
            'p': np.array(atmos.pl, copy=True),
            'flux': np.array(atmos.flux_tot, copy=True),
            'gl': np.array(atmos.gl, copy=True),
            'rl': np.array(atmos.rl, copy=True),
            'bound': np.array(atmos.layer_isbound, copy=True),
            'F_t': float(agni_mod.jl.AGNI.energy.skin_flux(atmos)),
            'F_t_row': k / d * (hf_row['T_magma'] - float(atmos.tmp_surf)),
            'k': float(atmos.skin_k),
            'd': float(atmos.skin_d),
            'sol_type': int(agni_sol_type(cfg, hf_row)),
            'planet': (
                float(atmos.interior_mass),
                float(atmos.axial_period),
                float(atmos.hill_radius),
            ),
            'n': int(atmos.nlev_c) + 1,
            'atol': float(cfg.atmos_clim.agni.solution_atol),
            'transparent': bool(atmos.transparent),
        }
    _check_state(output, state)
    return state


def _check_state(output, state):
    """Assert that a solve is a converged skin solve of a bound column of the row's planet."""
    assert output['agni_converged'] is True
    assert not state['transparent']
    assert state['sol_type'] == 2  # skin boundary
    assert state['n'] == 51
    assert (state['k'], state['d']) == pytest.approx((2.0, 0.01), rel=1e-12)
    planet = (STATE['M_int'], STATE['axial_period'], STATE['hill_radius'])
    assert state['planet'] == pytest.approx(planet, rel=1e-12)
    # A column the planet holds: every layer bound, gravity G M_int / r^2 at every level.
    assert np.all(state['bound'])
    assert np.allclose(state['gl'], const_G * STATE['M_int'] / state['rl'] ** 2, rtol=1e-2)
    assert output['F_atm'] == pytest.approx(state['flux'][0], rel=1e-12)
    assert state['F_t'] == pytest.approx(state['F_t_row'], rel=1e-9)
    assert 1e4 < state['F_t'] < 1e6


def _bound(flux, n, atol):
    """Hoelder bound on |F_i - F_t| [W m-2] for a solve accepted at RTOL_BOUND."""
    c_max = np.max(np.abs(flux[-4:]))
    return n ** (1 - 1 / COST_EXPONENT) * (atol + RTOL_BOUND * c_max)


def _acceptance(flux, F_t, atol, rtol=RTOL_BOUND):
    """AGNI's cost of a profile, the 4-norm of [flux differences, F_bottom - F_t], and its
    threshold atol + rtol c_max [W m-2]."""
    resid = np.append(np.diff(flux), flux[-1] - F_t)
    return np.linalg.norm(resid, COST_EXPONENT), atol + rtol * np.max(np.abs(flux[-4:]))


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.skipif(
    not RUN_NIGHTLY, reason='AGNI test requires Julia/AGNI binaries (nightly only)'
)
def test_hot_thick_column_carries_the_skin_flux_within_the_acceptance_bound(validation_plot):
    """Nicholls et al. 2025 Eq. 11 and 18: every level of a column accepted at the default
    tolerance carries F_t to within n^(3/4) (atol + 3e-3 c_max) and to within 1e-2 F_t, and
    lies within 1e-2 of the stored profile, on a bound column whose skin, boundary condition and
    planet come from the helpfile row."""
    state = _solve()
    cost, threshold = _acceptance(state['flux'], state['F_t'], state['atol'])
    print(f'AGNI acceptance: cost {cost:.6g} W m-2, threshold {threshold:.6g} W m-2')
    assert cost < threshold
    bound = _bound(state['flux'], state['n'], state['atol'])
    excess = np.abs(state['flux'] - state['F_t'])
    assert np.all(excess < bound), (np.max(excess) / state['F_t'], bound / state['F_t'])
    # The deepest 4 levels are at most 4 residuals from F_t, so acceptance holds c_max below
    # (F_t + k atol) / (1 - k rtol), k = 4^(3/4): 1.0086 F_t + 1.43 W m-2 at 3e-3.
    k = 4 ** (1 - 1 / COST_EXPONENT)
    c_cap = (state['F_t'] + k * state['atol']) / (1 - k * RTOL_BOUND)
    assert np.max(np.abs(state['flux'][-4:])) < c_cap
    # The bound above allows 0.057 F_t; this checks the balance of the accepted profile itself.
    ratio = state['flux'] / state['F_t']
    imbalance = np.max(np.abs(ratio - 1))
    off_stored = np.max(np.abs(ratio - json.loads(PROFILE.read_text())['flux_over_F_t']))
    log.info(
        'skin balance: max |F_i/F_t - 1| %.6e, max |F_i/F_t - stored| %.6e',
        imbalance,
        off_stored,
    )
    assert imbalance < FLUX_BALANCE_LIMIT
    assert off_stored < STORED_PROFILE_LIMIT

    _assert_legend_clear(_figure())
    validation_plot(_figure, 'atmos_clim_agni_skin_balance')


def _figure():
    """Stored F_i / F_t profiles at rtol 3e-3, 3e-2 and 0.15 against pressure, with the bound
    (left), and F_i / F_t - 1 of the 3e-3 profile with the bound and the test limit (right)."""
    data = json.loads(PROFILE.read_text())
    p_bar = np.asarray(data['p_Pa']) / 1e5
    bound = data['bound_over_F_t']
    fig, (ax, ax_dev) = plt.subplots(1, 2, figsize=(9, 4.8), sharey=True)
    ax.axvspan(1 - bound, 1 + bound, alpha=0.15)
    ax.axvline(1.0, ls=':', lw=1, color='0.5', label='$F_i = F_t$')
    ax.plot(data['flux_over_F_t'], p_bar, label='rtol 3e-3 (default)')
    ax.plot(data['flux_over_F_t_rtol3e2'], p_bar, '-.', label='rtol 3e-2')
    ax.plot(data['flux_over_F_t_rtol015'], p_bar, '--', label='rtol 0.15')
    ax.set_xlim(0.0, 3.5)
    ax.set_yscale('log')
    ax.invert_yaxis()
    ax.set_xlabel('Flux ratio $F_i / F_t$')
    ax.set_ylabel('Pressure [bar]')
    ax_dev.axvspan(-bound, bound, alpha=0.15, label='Bound at rtol 3e-3')
    for sign in (-1, 1):
        ax_dev.axvline(
            sign * FLUX_BALANCE_LIMIT,
            ls='--',
            lw=1,
            color='C3',
            label='Test limit' if sign > 0 else None,
        )
    ax_dev.axvline(0.0, ls=':', lw=1, color='0.5')
    ax_dev.plot(np.asarray(data['flux_over_F_t']) - 1, p_bar, color='C0')
    ax_dev.set_xscale('symlog', linthresh=1e-5)
    ax_dev.set_xlim(-0.1, 0.1)
    ax_dev.set_xticks([-1e-2, -1e-4, 0, 1e-4, 1e-2])
    ax_dev.minorticks_off()
    ax_dev.set_xlabel('$F_i / F_t - 1$ at rtol 3e-3 (linear within $\\pm$1e-5)')
    handles = [h for axis in (ax, ax_dev) for h in axis.get_legend_handles_labels()[0]]
    labels = [lab for axis in (ax, ax_dev) for lab in axis.get_legend_handles_labels()[1]]
    fig.legend(handles, labels, loc='lower center', ncol=3)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    return fig


def _assert_legend_clear(fig):
    """Assert that the legend overlaps neither axes nor their x labels and tick labels;
    close the figure."""
    fig.canvas.draw()
    box = fig.legends[0].get_window_extent()
    for ax in fig.axes:
        for artist in (ax, ax.xaxis.label, *ax.get_xticklabels()):
            assert not box.overlaps(artist.get_window_extent()), artist
    plt.close(fig)


def _write_profile(path=PROFILE):
    """Solve at rtol 3e-3, 3e-2 and 0.15 and write the stored profile; the 3e-2 and 0.15
    ones must lie outside the bound."""
    ref, mid, lax = (_solve(rtol) for rtol in (RTOL_BOUND, 3e-2, 0.15))
    for other in (mid, lax):
        np.testing.assert_allclose(other['p'], ref['p'], rtol=1e-9)
        excess = np.max(np.abs(other['flux'] - other['F_t']))
        assert excess > _bound(ref['flux'], ref['n'], ref['atol'])
    rec = {
        'provenance': f'_write_profile of this test on {os.uname().sysname} '
        f'{os.uname().machine}, Honeyside 48, first-row solve at solution_rtol 3e-3, 3e-2 '
        'and 0.15',
        'F_t_W_m2': round(ref['F_t'], 3),
        'bound_over_F_t': round(_bound(ref['flux'], ref['n'], ref['atol']) / ref['F_t'], 6),
        'p_Pa': [float(f'{x:.6g}') for x in ref['p']],
        'flux_over_F_t': [round(x, 6) for x in (ref['flux'] / ref['F_t']).tolist()],
        'flux_over_F_t_rtol3e2': [round(x, 6) for x in (mid['flux'] / mid['F_t']).tolist()],
        'flux_over_F_t_rtol015': [round(x, 6) for x in (lax['flux'] / lax['F_t']).tolist()],
    }
    body = ',\n'.join(f'{json.dumps(k)}: {json.dumps(v)}' for k, v in rec.items())
    Path(path).write_text('{\n' + body + '\n}\n')
