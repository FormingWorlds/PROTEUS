"""Checks of solved sulfur columns and of the fade series, without AGNI.

A solve is a dict of `_solve` in `tests/atmos_clim/test_slow_s2_saturation.py`: whether it
converged (`ok`), the end of each of its `attempts`, the net flux at the top `flux` [W m-2], and
per layer the pressure `p` [Pa], the radius `r` [m], the temperature `tmp` [K], the heat that it
takes up or gives off `flux_dif` [W m-2], the mixing ratio of each gas `vmr` and that of S2
`x_S2`. A series is a list of solves, each of which starts from the solution before it.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from proteus.atmos_clim.escape_profile import column_from_arrays
from proteus.config._escape import Escape
from proteus.escape.dispatcher import REGIME_LABELS, run_dispatcher
from proteus.utils.constants import AU
from proteus.utils.coupler import ZeroHelpfileRow

T_FADE = 1263.0  # [K] the fade begins; S2 rain evaporates only in colder layers
T_CRIT = 1313.0  # [K] critical temperature of sulfur, Rau et al. (1973)
T_STALL = 1418.0  # [K] surface at which the fade series can end without a solution
P_LAYER = 661e5  # [Pa] the layer of the planet of 'end_row' that passes 1313 K and the fade
FLUX_TOL = 1.0  # [W m-2] 2 solves accepted at solution_atol = 0.5 W m-2
TMP_TOL = 0.5  # [K] the same for the temperature of a layer
P_THIN = 10.0  # [Pa] 5 K in 1 layer at a lower pressure change the heat loss by < 0.02 %
THIN_HEAT = 1e-3  # largest share of the net flux that these layers exchange together
XUV = 100.0  # [W m-2] far above the 2 W m-2 from which the planet of 'end_row' has a wind
RATE_TOL = 0.01  # relative difference of the escape rate
ROUND_OFF = 1e-12  # largest relative change of a start temperature
LIMIT = 'max_iterations'


def shake(tmp, seed):
    """Change each temperature in place by a random share of at most ROUND_OFF; None: no change."""
    if seed is not None:
        change = np.random.default_rng(seed).uniform(-ROUND_OFF, ROUND_OFF, len(tmp))
        for i, share in enumerate(change):
            tmp[i] *= 1 + share


def converged(solve):
    """Check a solve. Return False only if all 3 attempts reach the iteration limit."""
    assert np.isfinite(solve['flux'])
    assert np.all(np.isfinite(solve['tmp'])) and np.all(solve['tmp'] > 0)
    attempts = solve['attempts']
    if not solve['ok']:
        assert attempts == [LIMIT] * 3, f'attempts {attempts}'
        return False
    assert len(attempts) <= 3
    assert attempts == [LIMIT] * (len(attempts) - 1) + ['succeeded']
    return True


def escape_rate(solve):
    """Escape rate [kg s-1] that the escape step finds for a solve of 'end_row' at a strong XUV
    flux. It reads the radius, temperature and gases where the wind starts, below 0.01 Pa."""
    row = ZeroHelpfileRow() | {
        'M_planet': 1.05e25,  # [kg]
        'R_int': solve['r'][-1],
        'semimajorax': 0.1 * AU,
        'T_eqm': 214.0,  # [K] (0.9 F_ins / 4 sigma)^0.25, for the albedo of 0.1
        'F_ins': 525.0,  # [W m-2]
        'F_int': solve['flux'],
        'F_xuv': XUV,
        'age_star': 1e8,  # [yr]
    }
    star = SimpleNamespace(mass=0.3)  # [M_sun]
    config = SimpleNamespace(escape=Escape(module='zephyrus'), star=star)
    column = column_from_arrays(solve['p'], solve['r'], solve['tmp'], solve['vmr'])
    assert len(column['p']) == len(solve['p']), 'a layer that escape cannot read'
    atmos = SimpleNamespace(escape_profile=column, escape_profile_current=True)
    rate = run_dispatcher(config, row, atmos)
    assert REGIME_LABELS[int(row['esc_regime'])].startswith('hydrodynamic'), 'no wind'
    return rate


def check_same_column(solve, other):
    """Compare 2 solves of 'end_row' from different starts, each layer by what it does.

    The layers at P_THIN or more carry the heat, so each must have the same temperature. The
    solver does not fix the temperature of 1 thinner layer: the heat of 5 K is far below its
    tolerance. These layers act through the heat they exchange and the gas that escapes.
    """
    assert abs(other['flux'] - solve['flux']) < FLUX_TOL, 'heat loss'
    np.testing.assert_allclose(other['p'], solve['p'], rtol=1e-6, err_msg='pressure')
    thin = solve['p'] < P_THIN
    change = np.abs(other['tmp'] - solve['tmp'])
    assert np.max(change[~thin]) < TMP_TOL, 'temperature of a layer that carries heat'
    for column in (solve, other):
        heat = np.sum(np.abs(column['flux_dif'][thin]))
        assert heat < THIN_HEAT * abs(column['flux']), 'heat of the thin layers'
    assert abs(escape_rate(other) / escape_rate(solve) - 1) < RATE_TOL, 'escape rate'


def passed_layer(solves, T):
    """Index of the 1 layer that passes the temperature T [K] between the first and last solve."""
    side = [solve['tmp'] > T for solve in (solves[0], solves[-1])]
    passed = np.flatnonzero(side[0] != side[1])
    assert len(passed) == 1, passed
    return passed[0]


def stalled_starts(series, surfaces):
    """Indices of the fade series that end without a solution at a surface of T_STALL [K].

    `surfaces` are the surface temperatures [K] of a complete series. Any other early end, and a
    stall of every series, is an error.
    """
    stalled = []
    for start, solves in enumerate(series):
        assert all(converged(solve) for solve in solves[:-1]), 'solve after a stall'
        if converged(solves[-1]):
            assert len(solves) == len(surfaces), f'start {start} ends early'
        else:
            T = surfaces[len(solves) - 1]
            assert T == T_STALL, f'start {start} stalls at {T} K'
            stalled.append(start)
    assert len(stalled) < len(series), f'all starts stall at {T_STALL} K'
    return stalled


def check_fade(solves, store):
    """Compare a fade series with the stored one: complete, or the solves before its stall.

    Return the index of the layer that condenses in the fade.
    """
    n, surfaces, stored = len(solves), store['fade_T_surf'], store['fade_result']
    i = np.argmin(np.abs(solves[0]['p'] - P_LAYER))
    tmp = np.array([solve['tmp'][i] for solve in solves])
    share = np.array([solve['x_S2'][i] for solve in solves])
    below = np.array([solve['x_S2'][i + 1] for solve in solves])
    flux = np.array([solve['flux'] for solve in solves])
    deep = store['end_row']['S2_vmr']
    for values, wanted, atol, name in (
        (flux, stored['flux'][:n], FLUX_TOL, 'flux'),
        (tmp, stored['layer_tmp'][:n], TMP_TOL, 'temperature'),
        (share, stored['layer_S2'][:n], 0.01, 'S2 share'),
        (below, deep, 1e-6 * deep, 'gas below'),
        (share[0], below[0], 1e-6 * deep, 'first S2 share'),
    ):
        np.testing.assert_allclose(values, wanted, rtol=0, atol=atol, err_msg=name)

    cloud = (tmp > T_FADE) & (tmp < T_CRIT) & (share < 0.99 * below)
    assert cloud.sum() >= 5, 'cloud in the fade'
    assert np.all(np.diff(share[cloud]) < 0), 'falling S2 share'
    slope = np.diff(flux) / np.diff(surfaces[:n])  # [W m-2 K-1], per K of the surface
    assert np.all((slope > 0) & (slope < 0.25)), 'slope of the heat loss'
    if n == len(surfaces):
        assert i == passed_layer(solves, T_FADE), 'layer that passes the fade'
        assert share[cloud][-1] < 0.5 * below[0], 'last S2 share in the fade'
    return i


def check_fade_series(series, store):
    """Check the fade series of all starts and return the indices of those that stall."""
    stalled = stalled_starts(series, store['fade_T_surf'])
    solved = [[solve for solve in solves if solve['ok']] for solves in series]
    for solves in solved:
        check_fade(solves, store)
    for step in range(len(store['fade_T_surf'])):
        flux = [solves[step]['flux'] for solves in solved if step < len(solves)]
        assert np.ptp(flux) < FLUX_TOL, f'heat loss of the starts at solve {step + 1}'
    return stalled
