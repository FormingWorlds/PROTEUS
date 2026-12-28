"""Slow tests: AGNI condenses S2 up to the critical point of sulfur, and hot columns converge there.

AGNI lets a gas condense only below its critical temperature. At that temperature the S2 content
of a layer changes from its saturation value to the value of the gas below. When this is a jump,
a layer can have no steady state while it passes the temperature, and the solver finds no
solution. The curve from the gas data ends at 717.15 K, where S2 has a pressure of only
0.033 bar. AGNI continues it to 1313 K, the critical temperature of sulfur, and fades the
condensation out from 1263 K on.

The tests compare the curve with published S2 pressures, and solve stored columns whose layers
pass 717 K, 1313 K and the fade. A series starts each solve from the solution before it, as a run
does.

Data: tests/data/atmos_clim/s2_columns.json holds the helpfile rows, the start profiles and the
stored results that the plots draw. `tools/generate_s2_starts.py` solves the start profiles
'end_column' and 'passage_column' for the pinned AGNI. `_write_results()` makes the results again;
call it with the repository root and tests/helpers on sys.path.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from helpers import PROTEUS_ROOT

import proteus.atmos_clim.agni as agni_mod
from proteus.atmos_clim.common import get_spfile_path
from proteus.atmos_clim.surface_skin import agni_sol_type
from proteus.config import read_config_object
from proteus.star.wrapper import write_spectrum
from proteus.utils.coupler import ZeroHelpfileRow, set_directories
from proteus.utils.data import download_spectral_file

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]

RUN_NIGHTLY = os.environ.get('PROTEUS_CI_NIGHTLY', '0') == '1'
nightly = pytest.mark.skipif(
    not RUN_NIGHTLY, reason='needs the Julia AGNI install (PROTEUS_CI_NIGHTLY=1)'
)

TESTS = PROTEUS_ROOT / 'tests'
STORE = TESTS / 'data' / 'atmos_clim' / 's2_columns.json'
MEASURED = TESTS / 'validation' / 'data' / 's2_saturation' / 's2_over_liquid_sulfur.csv'

LOOP = 5  # a later row of a run: the solver settings of the config from attempt 1 on
T_DATA = 717.15  # [K] end of the S2 curve in the gas data
T_FADE = 1263.0  # [K] the fade begins; S2 rain evaporates only in colder layers
T_CRIT = 1313.0  # [K] critical temperature of sulfur, Rau et al. (1973)
FLUX_TOL = 1.0  # [W m-2] 2 solves accepted at solution_atol = 0.5 W m-2
TMP_TOL = 0.5  # [K] the same for the temperature of a layer
ROUND_OFF = 1e-12  # largest relative change of a start temperature
T_STALL = 1418.0  # [K] surface at which the fade series can end without a solution
FADE_SEEDS = (None, 1, 2)  # the stored start of the fade series, and 2 that differ by round-off


class _Attempts(logging.Handler):
    """Keep the end of each solver attempt that `_solve_energy` logs: 'succeeded', or the reason
    why it failed. An exception of AGNI adds 'exception' before the reason."""

    def __init__(self):
        super().__init__(logging.INFO)
        self.ends = []

    def emit(self, record):
        message = record.getMessage()
        end = re.match(r'Attempt \d+ (?:failed \(reason: )?([^)]+)\)?', message)
        if end:
            self.ends.append(end[1])
        elif 'raised a Julia-side exception' in message:
            self.ends.append('exception')


@contextmanager
def _agni_setup():
    """Yield the config and the folders for the stored columns, with AGNI active."""
    cfg = read_config_object(PROTEUS_ROOT / 'input' / 'minimal.toml')
    cfg.atmos_clim.rayleigh = False
    cfg.atmos_clim.spectral_cache = 'none'
    agni = cfg.atmos_clim.agni
    agni.real_gas, agni.perturb_all, agni.dx_max, agni.max_steps = True, True, 15.0, 70
    # A short temporary folder: the SOCRATES tools read file names of at most 132 bytes.
    with tempfile.TemporaryDirectory() as tmp:
        cfg.params.out.path = str(Path(tmp) / 'out')
        dirs = set_directories(cfg)
        os.makedirs(dirs['output/data'])
        if not os.path.isfile(get_spfile_path(dirs['fwl'], cfg)):
            download_spectral_file(cfg.atmos_clim.spectral_group, cfg.atmos_clim.spectral_bands)
        agni_mod.activate_julia(dirs, 1)  # level 1 logs why an attempt failed
        yield cfg, dirs


@pytest.fixture(scope='module')
def setup():
    """Config and folders, shared by the tests of this file."""
    with _agni_setup() as out:
        yield out


def _row(name, **values):
    """Helpfile row `name` of the store with `values` on top."""
    row = ZeroHelpfileRow()
    row.update(json.loads(STORE.read_text())[name], **values)
    return row


def _column(setup, row, case):
    """AGNI struct for a row, with the start profile of a stored `case` ('passage', 'end',
    'far' or 'fade') and the star of its planet. The profile goes on the struct as a resume puts
    it there."""
    cfg, dirs = setup
    store = json.loads(STORE.read_text())
    star = store['passage_star' if case == 'passage' else 'end_star']
    profile = store[f'{case}_column']
    wavelength = np.geomspace(star['first_nm'], star['last_nm'], len(star['flux']))
    spectrum_row = {'star_spec_time': 0.0, 'star_spec_age': 2e7}
    write_spectrum(wavelength, np.array(star['flux']), spectrum_row, dirs['output'])
    star_file = os.path.join(dirs['output/data'], '0p000.sflux')
    atmos = agni_mod.init_agni_atmos(dirs, cfg, row, star_file, use_cache=False)
    assert len(atmos.p) == len(profile['p_Pa'])
    for i, (p, t) in enumerate(zip(profile['p_Pa'], profile['tmp_K'])):
        atmos.p[i], atmos.tmp[i] = p, t
    return atmos


def _solve(setup, atmos, row):
    """Solve a column for a row from the profile on the struct.

    Return whether it converged (`ok`), the end of each of its `attempts`, the net flux at the
    top `flux` [W m-2], and per layer the pressure `p` [Pa], the temperature `tmp` [K] and the S2
    mixing ratio `x_S2`.
    """
    cfg, dirs = setup
    agni_mod.update_agni_atmos(atmos, row, dirs, cfg)
    attempts = _Attempts()
    level = agni_mod.log.level
    agni_mod.log.addHandler(attempts)
    agni_mod.log.setLevel(logging.INFO)
    try:
        _, ok = agni_mod._solve_energy(atmos, LOOP, dirs, cfg, agni_sol_type(cfg, row))
    finally:
        agni_mod.log.removeHandler(attempts)
        agni_mod.log.setLevel(level)
    return {
        'ok': ok,
        'attempts': attempts.ends,
        'flux': float(atmos.flux_tot[0]),
        'p': np.array(atmos.p, copy=True),
        'tmp': np.array(atmos.tmp, copy=True),
        'x_S2': np.array(atmos.gas_vmr['S2'], copy=True),
    }


def _psat(gas, tmp):
    """Highest pressure of S2 gas [bar] that AGNI allows at the temperatures `tmp` [K]."""
    return np.array(
        [float(agni_mod.jl.AGNI.species.get_Psat(gas, float(t))) / 1e5 for t in tmp]
    )


def _load_s2(setup):
    """S2 as AGNI loads it from the gas data."""
    folder = agni_mod.jl.AGNI.paths.get_dir('thermodynamics')
    return agni_mod.jl.AGNI.species.load_gas(folder, 'S2', True, True)


def _passage(setup):
    """Solve the passage of 717 K there and back; return the 2 lists of solves in the same order."""
    store = json.loads(STORE.read_text())
    base, change, steps = (store[f'passage_{k}'] for k in ('row', 'change', 'steps'))
    rows = [
        _row('passage_row', **{k: base[k] + n * dk for k, dk in change.items()}) for n in steps
    ]
    atmos = _column(setup, rows[0], 'passage')
    there = [_solve(setup, atmos, row) for row in rows]
    back = [_solve(setup, atmos, row) for row in reversed(rows[:-1])]
    agni_mod.deallocate_atmos(atmos)
    return there, back[::-1] + there[-1:]


def _shake(atmos, seed):
    """Change each start temperature by a random share of at most ROUND_OFF; None changes nothing."""
    if seed is not None:
        change = np.random.default_rng(seed).uniform(-ROUND_OFF, ROUND_OFF, len(atmos.tmp))
        for i, share in enumerate(change):
            atmos.tmp[i] *= 1 + share


def _cooling(setup, case, seed=None):
    """Solve the planet of 'end_row' from the hottest surface of a stored `case` to the coldest:
    a layer passes 1313 K ('end'), or condenses in the fade and passes 1263 K ('fade'). The
    series ends at a surface without a solution. A `seed` changes the start by round-off."""
    surfaces = json.loads(STORE.read_text())[f'{case}_T_surf']
    rows = [_row('end_row', T_surf=T, T_magma=T) for T in surfaces]
    atmos = _column(setup, rows[0], case)
    _shake(atmos, seed)
    solves = []
    for row in rows:
        solves.append(_solve(setup, atmos, row))
        if not solves[-1]['ok']:
            break
    agni_mod.deallocate_atmos(atmos)
    return solves


def _first_solve(setup, case, seed=None):
    """Solve the planet of 'end_row', at its surface of 1498 K, from the start of a stored `case`.
    A `seed` changes each start temperature by a random share of at most ROUND_OFF."""
    row = _row('end_row')
    atmos = _column(setup, row, case)
    _shake(atmos, seed)
    solve = _solve(setup, atmos, row)
    agni_mod.deallocate_atmos(atmos)
    return solve


def _layer(solves, T):
    """Index of the 1 layer that passes the temperature T [K] between the first and last solve."""
    side = [solve['tmp'] > T for solve in (solves[0], solves[-1])]
    passed = np.flatnonzero(side[0] != side[1])
    assert len(passed) == 1, passed
    return passed[0]


@nightly
@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_s2_curve_agrees_with_published_pressures(setup, validation_plot):
    """S2 over liquid sulfur: AGNI against the JANAF tables (3 % at 700 K, where the older fit of
    Zahnle et al. 2016 holds, 0.5 % from 800 K on) and against the S2 pressures of Rau et al.
    (1973), Braune et al. (1951) and Poulis et al. (1962), which scatter by up to 30 %."""
    gas = _load_s2(setup)
    data = pd.read_csv(MEASURED, comment='#')
    ratio = _psat(gas, data['T_K']) / data['p_S2_bar']
    janaf = data['source'] == 'janaf'
    hot = janaf & (data['T_K'] >= 800)
    assert list(data['T_K'][janaf]) == [700, 800, 900, 1000, 1100, 1200]
    assert (~janaf).sum() == 16
    np.testing.assert_allclose(ratio[janaf & ~hot], 1, rtol=0.03)
    np.testing.assert_allclose(ratio[hot], 1, rtol=0.005)
    np.testing.assert_allclose(ratio[~janaf], 1, rtol=0.30)
    # The fit for the cooler data, 16.1 - 14000 / T, does not hold at high temperature.
    wrong = np.exp(16.1 - 14000 / data['T_K']) / data['p_S2_bar']
    assert np.all(np.abs(wrong[hot & (data['T_K'] >= 900)] - 1) > 0.2)
    assert np.all(wrong[(data['source'] == 'rau1973') & (data['T_K'] >= 1100)] > 1.5)

    tmp = np.append(np.arange(643.0, 1313.0, 20.0), 1313.0)
    curve = _psat(gas, tmp)
    validation_plot(lambda: _curve_figure(tmp, curve, data, ratio), 'atmos_clim_agni_s2_curve')


@nightly
@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_layer_passes_the_end_of_the_s2_data_there_and_back(setup, validation_plot):
    """A layer at 0.09 bar warms from 717.0 to about 721 K in 25 steps and cools again. Each of
    the 49 solves converges at the first attempt, S2 is nowhere above its saturation pressure,
    and both ways give the same column: 1 W m-2 in the net flux, 0.5 K in every layer."""
    there, back = _passage(setup)
    assert len(there) == 25
    for solve in there + back:
        assert solve['ok']
        assert solve['attempts'] == ['succeeded']

    i = _layer(there, T_DATA)
    assert there[0]['tmp'][i] < T_DATA < there[-1]['tmp'][i]
    gas = _load_s2(setup)
    deep = (
        there[-1]['x_S2'][-1] * there[-1]['p'][i] / 1e5
    )  # [bar] S2 there without condensation
    assert deep > 1.5 * _psat(gas, [T_DATA])[0]
    for solve in there + back:
        cold = solve['tmp'] < T_CRIT
        pressure = solve['p'][cold] * solve['x_S2'][cold] / 1e5
        assert np.all(pressure <= _psat(gas, solve['tmp'][cold]) * (1 + 1e-6))

    for a, b in zip(there, back):
        assert abs(a['flux'] - b['flux']) < FLUX_TOL
        assert np.max(np.abs(a['tmp'] - b['tmp'])) < TMP_TOL
    stored = json.loads(STORE.read_text())['passage_result']
    for solves, way in ((there, 'there'), (back, 'back')):
        flux, tmp = [s['flux'] for s in solves], [s['tmp'][i] for s in solves]
        np.testing.assert_allclose(flux, stored[f'flux_{way}'], rtol=0, atol=FLUX_TOL)
        np.testing.assert_allclose(tmp, stored[f'layer_tmp_{way}'], rtol=0, atol=TMP_TOL)
    validation_plot(_passage_figure, 'atmos_clim_agni_s2_passage')


@nightly
@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_column_has_no_solution_when_s2_stops_to_condense_at_717_K(setup, validation_plot):
    """The same column and row: with condensation of S2 only up to 717.15 K each of 3 attempts
    uses all its steps, with the critical temperature that AGNI sets the first one converges."""
    row = _row('stalled_row')
    atmos = _column(setup, row, 'passage')
    atmos.gas_dat['S2'].T_crit = T_DATA
    old = _solve(setup, atmos, row)
    agni_mod.deallocate_atmos(atmos)
    assert not old['ok']
    assert old['attempts'] == ['max_iterations'] * 3
    assert np.isfinite(old['flux']) and np.all(np.isfinite(old['tmp']))

    atmos = _column(setup, row, 'passage')
    assert float(atmos.gas_dat['S2'].T_crit) == pytest.approx(T_CRIT, abs=1e-9)
    new = _solve(setup, atmos, row)
    agni_mod.deallocate_atmos(atmos)
    assert new['ok']
    assert new['attempts'] == ['succeeded']

    # S2 that a layer holds at its own pressure: the saturation value or the value of the gas below
    i = np.argmin(np.abs(new['tmp'] - T_DATA))
    deep = row['S2_vmr'] * new['p'][i] / 1e5
    tmp = np.linspace(705.0, 755.0, 501)
    limit = np.minimum(_psat(_load_s2(setup), tmp), deep)
    jump = deep / limit[tmp <= T_DATA][-1]
    assert jump > 1.5
    assert np.max(limit[1:] / limit[:-1]) < 1.01
    validation_plot(lambda: _stall_figure(tmp, limit, deep), 'atmos_clim_agni_s2_stall')


@nightly
@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_layer_passes_the_critical_temperature_of_sulfur(setup, validation_plot):
    """A layer with more S2 than the 95 bar over liquid sulfur at 1313 K cools through 1313 K,
    while the surface goes from 1498 to 1486 K in steps of 2 K. Each step has a solution, and the
    net flux changes by less than 1 W m-2 per step. The layer temperature depends on the
    condensation of S2 above it: without the longer curve it is up to 3.8 K higher.

    The first step gives the same column from 5 starts that differ by round-off. A solve can use
    all its steps and try again, but no attempt ends for another reason."""
    solves = _cooling(setup, 'end')
    assert all(_converged(solve) for solve in solves)
    assert len(solves) == 7
    starts = solves[:1]
    for seed in range(1, 5):
        start = _first_solve(setup, 'end', seed)
        assert _converged(start)
        starts.append(start)
    i = _layer(solves, T_CRIT)
    assert solves[0]['p'][i] * solves[0]['x_S2'][i] / 1e5 > 95
    flux = np.array([solve['flux'] for solve in solves])
    assert np.all(np.abs(np.diff(flux)) < 1)
    first_flux, first_tmp = (np.array([solve[k] for solve in starts]) for k in ('flux', 'tmp'))
    assert np.ptp(first_flux) < FLUX_TOL
    assert np.max(np.ptp(first_tmp, axis=0)) < TMP_TOL

    stored = json.loads(STORE.read_text())['end_result']
    np.testing.assert_allclose(first_flux, stored['flux'][0], rtol=0, atol=FLUX_TOL)
    np.testing.assert_allclose(first_tmp[:, i], stored['layer_tmp'][0], rtol=0, atol=TMP_TOL)
    np.testing.assert_allclose(flux, stored['flux'], rtol=0, atol=FLUX_TOL)
    tmp = [solve['tmp'][i] for solve in solves]
    np.testing.assert_allclose(tmp, stored['layer_tmp'], rtol=0, atol=TMP_TOL)
    validation_plot(_end_figure, 'atmos_clim_agni_s2_end')


def _converged(solve):
    """Check a solve. Return False only if all 3 attempts reach the iteration limit."""
    assert np.isfinite(solve['flux'])
    assert np.all(np.isfinite(solve['tmp'])) and np.all(solve['tmp'] > 0)
    attempts = solve['attempts']
    if not solve['ok']:
        assert attempts == ['max_iterations'] * 3
        return False
    assert len(attempts) <= 3
    assert attempts == ['max_iterations'] * (len(attempts) - 1) + ['succeeded']
    return True


LIMIT = 'max_iterations'
INVALID = {
    'error before success': {'ok': True, 'attempts': ['unparsed', 'succeeded']},
    'success without an attempt': {'ok': True, 'attempts': []},
    'success after 3 limits only': {'ok': True},
    'success on attempt 4': {'ok': True, 'attempts': [LIMIT] * 3 + ['succeeded']},
    'error between 2 limits': {'attempts': [LIMIT, 'nan_flux', LIMIT]},
    'only 2 limits': {'attempts': [LIMIT] * 2},
    'infinite temperature': {'tmp': np.array([np.inf])},
    'zero temperature': {'tmp': np.array([0.0])},
    'undefined flux': {'flux': np.nan},
}


@pytest.mark.parametrize('invalid', INVALID.values(), ids=INVALID)
def test_the_column_check_separates_a_stall_from_an_error(invalid):
    """Only 3 attempts at the iteration limit, with a finite state, count as a stall."""
    stall = {'ok': False, 'attempts': [LIMIT] * 3, 'tmp': np.array([T_CRIT]), 'flux': 22.6}
    assert not _converged(stall)
    for limits in range(3):
        assert _converged(stall | {'ok': True, 'attempts': [LIMIT] * limits + ['succeeded']})
    with pytest.raises(AssertionError):
        _converged(stall | invalid)


def test_an_exception_after_the_iteration_limit_is_an_error(monkeypatch):
    """AGNI logs the iteration limit before it computes the last fluxes. An exception in that
    part must not pass as a stall, although PROTEUS gives the logged limit as the reason."""
    solver = Mock(solve_energy_b=Mock(side_effect=RuntimeError('last fluxes')))
    log_lines = ['[ WARN  ]     failure (maximum iterations) ']
    monkeypatch.setattr(agni_mod, 'jl', Mock(AGNI=Mock(solver=solver)))
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda folder: log_lines)
    monkeypatch.setattr(agni_mod, 'update_agni_atmos', Mock())
    cfg = read_config_object(PROTEUS_ROOT / 'input' / 'minimal.toml')
    atmos = Mock(flux_tot=[22.6], p=[1e5], tmp=[T_CRIT], gas_vmr={'S2': [0.3]})

    solve = _solve((cfg, {'output': ''}), atmos, ZeroHelpfileRow())
    assert solver.solve_energy_b.call_count == 3
    assert solve['attempts'].count(LIMIT) == 3
    with pytest.raises(AssertionError):
        _converged(solve)


@nightly
@pytest.mark.physics_invariant
def test_far_start_converges_to_the_same_column_or_reports_that_it_does_not(setup, monkeypatch):
    """At a surface of 1498 K, compare the first solution with a solve from other upper layers.

    The far start differs from that of the series by up to 44 K in the layers at less than 5 Pa,
    and by less than 4 K in the others. Its solve has the default 200 steps per attempt. It is an
    expected failure only if all 3 attempts reach that limit with a finite state. If it
    converges, compare the net flux and every layer.
    """
    right = _first_solve(setup, 'end')
    assert _converged(right)
    stored = json.loads(STORE.read_text())['end_result']
    assert abs(right['flux'] - stored['flux'][0]) <= FLUX_TOL
    i = np.argmin(np.abs(right['p'] - 661e5))  # the layer that passes 1313 K
    assert abs(right['tmp'][i] - stored['layer_tmp'][0]) <= TMP_TOL

    monkeypatch.setattr(setup[0].atmos_clim.agni, 'max_steps', 200)
    far = _first_solve(setup, 'far')
    if not _converged(far):
        pytest.xfail('all 3 attempts of 200 steps ended without convergence')
    assert abs(far['flux'] - right['flux']) < FLUX_TOL
    assert np.max(np.abs(far['tmp'] - right['tmp'])) < TMP_TOL


def _check_fade(series, store):
    """Check the fade series of all starts and return the indices of those that stall.

    A series can stall only at a surface of T_STALL, after 3 attempts at the iteration limit. The
    solves before the stall must pass the same checks as a complete series.
    """
    surfaces, stored = np.array(store['fade_T_surf']), store['fade_result']
    stalled = []
    for start, solves in enumerate(series):
        done = [_converged(solve) for solve in solves]
        if not done[-1]:
            assert surfaces[len(solves) - 1] == T_STALL
            stalled.append(start)
            solves, done = solves[:-1], done[:-1]
        assert all(done)
        n = len(solves)
        i = np.argmin(np.abs(solves[0]['p'] - 661e5))
        if start not in stalled:
            assert n == len(surfaces)
            assert i == _layer(solves, T_FADE)
        tmp, share = (np.array([solve[k][i] for solve in solves]) for k in ('tmp', 'x_S2'))
        below = np.array([solve['x_S2'][i + 1] for solve in solves])
        np.testing.assert_allclose(below, store['end_row']['S2_vmr'], rtol=1e-6)
        np.testing.assert_allclose(share[0], below[0], rtol=1e-6)

        cloud = (tmp > T_FADE) & (tmp < T_CRIT) & (share < 0.99 * below)
        assert cloud.sum() >= 5
        assert np.all(np.diff(share[cloud]) < 0)
        assert share[cloud][-1] < 0.5 * below[0]

        flux = np.array([solve['flux'] for solve in solves])
        slope = np.diff(flux) / np.diff(surfaces[:n])
        assert np.all((slope > 0) & (slope < 0.25))
        np.testing.assert_allclose(flux, stored['flux'][:n], rtol=0, atol=FLUX_TOL)
        np.testing.assert_allclose(tmp, stored['layer_tmp'][:n], rtol=0, atol=TMP_TOL)
        np.testing.assert_allclose(share, stored['layer_S2'][:n], rtol=0, atol=0.01)
    return stalled


@nightly
@pytest.mark.timeout(7200)
@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_layer_loses_its_sulfur_gradually_in_the_fade(setup, validation_plot, capsys):
    """The layer at 661 bar cools from 1277 K to below 1263 K, while the surface goes from 1446 to
    1406 K in steps of 4 K. It begins to condense S2 near 1274 K, inside the fade, and holds
    about a third of the S2 of the gas below at 1263 K. The heat loss changes by less than
    0.25 W m-2 per K of the surface. Without the fade the layer keeps all its S2 down to 1263 K.

    The solver can stall at a surface of 1418 K, and round-off of the start decides if it does.
    The test solves the series from 3 starts, prints which ones stall, and needs 1 without."""
    series = [_cooling(setup, 'fade', seed) for seed in FADE_SEEDS]
    stalled = _check_fade(series, json.loads(STORE.read_text()))
    names = [f'seed {FADE_SEEDS[start]}' for start in stalled]
    with capsys.disabled():
        print(
            f'\nFade: {len(stalled)} of {len(series)} starts stall at {T_STALL:.0f} K: {names}'
        )
    assert len(stalled) < len(series), 'every start stalls'
    validation_plot(_fade_figure, 'atmos_clim_agni_s2_fade')


def _stored_fade(store, solves=11):
    """Fade series with the stored results, cut after a number of `solves`, on 3 layers."""
    rec, deep = store['fade_result'], store['end_row']['S2_vmr']
    return [
        {
            'ok': True,
            'attempts': ['succeeded'],
            'flux': rec['flux'][n],
            'p': np.array([300e5, 661e5, 1265e5]),
            'tmp': np.array([1000.0, rec['layer_tmp'][n], 1400.0]),
            'x_S2': np.array([0.01, deep if n == 0 else rec['layer_S2'][n], deep]),
        }
        for n in range(solves)
    ]


def _stall(solves):
    """The series with its last solve at the iteration limit in all 3 attempts."""
    return solves[:-1] + [solves[-1] | {'ok': False, 'attempts': [LIMIT] * 3}]


def test_the_fade_check_names_each_start_that_stalls():
    """A stall at 1418 K, the 8th surface, is counted for its start; the other starts pass."""
    store = json.loads(STORE.read_text())
    whole, stall = _stored_fade(store), _stall(_stored_fade(store, 8))
    assert _check_fade([whole] * 3, store) == []
    assert _check_fade([whole, stall, whole], store) == [1]
    assert _check_fade([stall] * 3, store) == [0, 1, 2]


FADE_FAULTS = {
    'stall at another surface': lambda solves: _stall(solves[:7]),
    'exception at 1418 K': lambda solves: (
        solves[:7] + [solves[7] | {'ok': False, 'attempts': ['exception'] * 3}]
    ),
    'end before the last surface': lambda solves: solves[:8],
    'wrong heat loss before a stall': lambda solves: _stall(
        [solve | {'flux': solve['flux'] + 1.1} for solve in solves[:8]]
    ),
    'wrong temperature before a stall': lambda solves: _stall(
        [solve | {'tmp': solve['tmp'] + 0.6} for solve in solves[:8]]
    ),
    'no condensation before a stall': lambda solves: _stall(
        [solve | {'x_S2': np.full(3, solves[0]['x_S2'][2])} for solve in solves[:8]]
    ),
}


@pytest.mark.parametrize('fault', FADE_FAULTS.values(), ids=FADE_FAULTS)
def test_the_fade_check_refuses_a_fault_in_1_start(fault):
    """2 complete starts do not hide a wrong number or another error in the third."""
    store = json.loads(STORE.read_text())
    whole = _stored_fade(store)
    assert _check_fade([whole] * 3, store) == []
    with pytest.raises(AssertionError):
        _check_fade([whole, fault(whole), whole], store)


def _legend_below(fig, ncol):
    """Put 1 legend for all axes below them and assert that it covers no axis text."""
    entries = {}
    for ax in fig.axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            entries.setdefault(label, handle)
    rows = -(-len(entries) // ncol)
    fig.tight_layout(rect=(0, 0.02 + 0.065 * rows, 1, 1))
    fig.legend(entries.values(), entries.keys(), loc='lower center', ncol=ncol)
    fig.canvas.draw()
    box = fig.legends[0].get_window_extent()
    for ax in fig.axes:
        for artist in (ax, ax.xaxis.label, *ax.get_xticklabels()):
            assert not box.overlaps(artist.get_window_extent()), artist
    return fig


def _curve_figure(tmp, curve, data, ratio):
    """S2 pressure limit of AGNI with the published pressures (left) and the ratio (right)."""
    names = {
        'janaf': ('JANAF', 'o'),
        'rau1973': ('Rau 1973', 's'),
        'braune1951': ('Braune 1951', '^'),
        'poulis1962': ('Poulis 1962', 'D'),
    }
    fig, (ax, ax_r) = plt.subplots(1, 2, figsize=(9, 4.8))
    fade = tmp >= 1263
    ax.semilogy(tmp[tmp <= 1263], curve[tmp <= 1263], color='C0', label='AGNI')
    ax.semilogy(tmp[fade], curve[fade], '--', color='C0', label='AGNI, fade')
    ax.semilogy(tmp, np.exp(16.1 - 14000 / tmp), ':', color='C1', label='Cooler fit')
    ax_r.axhspan(0.7, 1.3, alpha=0.12, color='C0', lw=0)
    ax_r.axhline(1, color='C0')
    for k, (source, (label, marker)) in enumerate(names.items()):
        pick = data['source'] == source
        style = dict(marker=marker, ls='', mfc='none', color=f'C{k + 2}', label=label)
        ax.plot(data['T_K'][pick], data['p_S2_bar'][pick], **style)
        ax_r.plot(data['T_K'][pick], ratio[pick], **style)
    ax.set(xlabel='Temperature [K]', ylabel='S$_2$ limit [bar]', ylim=(1e-3, 2e4))
    plt.setp((ax, ax_r), xticks=[700, 1000, 1300])
    ax_r.set(xlabel='Temperature [K]', ylabel='AGNI / published', ylim=(0.5, 1.5))
    ax.set_yticks([1e-2, 1e1, 1e4])
    ax.minorticks_off()
    ax_r.set_yticks([0.6, 1.0, 1.4])
    return _legend_below(fig, 4)


def _passage_figure():
    """Stored net flux (left) and temperature of the layer at 0.09 bar (right) of both ways."""
    rec = json.loads(STORE.read_text())['passage_result']
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4))
    axes[1].axhline(T_DATA, ls=':', color='C3', label='717.15 K')
    for ax, key in zip(axes, ('flux', 'layer_tmp')):
        ax.plot(rec['T_surf'], rec[f'{key}_there'], 'o', mfc='none', color='C0', label='There')
        ax.plot(rec['T_surf'], rec[f'{key}_back'], 'x', color='C1', label='Back')
        ax.set_xlabel('Surface temperature [K]')
        ax.invert_xaxis()
    axes[0].set_ylabel('Net flux [W m$^{-2}$]')
    axes[1].set_ylabel('Layer temperature [K]')
    return _legend_below(fig, 3)


def _stall_figure(tmp, limit, deep):
    """S2 pressure in the layer at 0.09 bar against its temperature, for both values of T_crit."""
    fig, ax = plt.subplots(figsize=(6, 4.4))
    cold = tmp <= T_DATA
    ax.plot(tmp, limit, color='C0', label='Condensation up to 1313 K')
    ax.plot(tmp[cold], limit[cold], '--', color='C1', label='Condensation up to 717.15 K')
    ax.plot(
        [T_DATA, T_DATA],
        [limit[cold][-1], deep],
        ':',
        color='C1',
        label='Jump: no steady state',
    )
    ax.plot(tmp[~cold], np.full((~cold).sum(), deep), '--', color='C1')
    ax.set(xlabel='Temperature of the layer [K]', ylabel='S$_2$ pressure [bar]')
    return _legend_below(fig, 2)


def _end_figure():
    """Stored net flux (left) and temperature of the layer (right) with and without the fade."""
    store = json.loads(STORE.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4))
    axes[1].axhline(T_CRIT, ls=':', color='C3', label='1313 K')
    for ax, key in zip(axes, ('flux', 'layer_tmp')):
        rec = store['end_result']
        ax.plot(
            store['end_T_surf'], rec[key], 'o-', mfc='none', color='C0', label='With the fade'
        )
        rec = store['end_result_without_fade']
        ax.plot(rec['T_surf'], rec[key], 'x', color='C1', label='Without the fade')
        ax.set_xlabel('Surface temperature [K]')
        ax.invert_xaxis()
    axes[0].set_ylabel('Net flux [W m$^{-2}$]')
    axes[1].set_ylabel('Layer temperature [K]')
    return _legend_below(fig, 3)


def _fade_figure():
    """Stored net flux against the surface temperature (left) and S2 share of the layer at 661 bar
    against its temperature (right), with the fade and with condensation up to 1263 K only."""
    store = json.loads(STORE.read_text())
    fig, (ax, ax_x) = plt.subplots(1, 2, figsize=(9, 4.4))
    fade, sharp = store['fade_result'], store['fade_result_sharp']
    style = dict(color='C0', marker='o', mfc='none', label='With the fade')
    ax.plot(store['fade_T_surf'], fade['flux'], **style)
    ax_x.plot(fade['layer_tmp'], fade['layer_S2'], **style)
    style = dict(color='C1', marker='x', ls='', label='No condensation above 1263 K')
    ax.plot(sharp['T_surf'], sharp['flux'], **style)
    ax_x.plot(sharp['layer_tmp'], sharp['layer_S2'], **style)
    ax_x.axvline(T_FADE, ls=':', color='C3', label='1263 K')
    ax.set(xlabel='Surface temperature [K]', ylabel='Net flux [W m$^{-2}$]')
    ax_x.set(xlabel='Layer temperature [K]', ylabel='S$_2$ share of the layer', ylim=(0, 0.36))
    ax.invert_xaxis()
    ax_x.invert_xaxis()
    return _legend_below(fig, 3)


def _write_results():
    """Solve the 3 series and write their results into the store. The controls without the fade keep
    their stored values: they need AGNI with a lower critical temperature of S2."""
    store = json.loads(STORE.read_text())
    with _agni_setup() as setup:
        there, back = _passage(setup)
        end, fade = _cooling(setup, 'end'), _cooling(setup, 'fade')
    assert all(solve['ok'] for solve in there + back + end + fade)
    surface = store['passage_row']['T_surf']
    dT = store['passage_change']['T_surf']
    i, j, m = _layer(there, T_DATA), _layer(end, T_CRIT), _layer(fade, T_FADE)
    fluxes = lambda solves: [round(s['flux'], 3) for s in solves]  # noqa: E731
    layer = lambda solves, k: [round(float(s['tmp'][k]), 3) for s in solves]  # noqa: E731
    store['passage_result'] = {
        'T_surf': [round(surface + n * dT, 4) for n in store['passage_steps']],
        'flux_there': fluxes(there),
        'flux_back': fluxes(back),
        'layer_tmp_there': layer(there, i),
        'layer_tmp_back': layer(back, i),
    }
    store['end_result'] = {'flux': fluxes(end), 'layer_tmp': layer(end, j)}
    store['fade_result'] = {
        'flux': fluxes(fade),
        'layer_tmp': layer(fade, m),
        'layer_S2': [round(float(s['x_S2'][m]), 5) for s in fade],
    }
    body = ',\n'.join(f'{json.dumps(k)}: {json.dumps(v)}' for k, v in store.items())
    STORE.write_text('{\n' + body + '\n}\n')
