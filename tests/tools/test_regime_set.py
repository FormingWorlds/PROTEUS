"""Check the weekly inputs against the coupled model."""

from __future__ import annotations

import importlib.util
import json
import re
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from proteus.config import read_config_object
from proteus.data import (
    STELLAR_SPECTRA_MUSCLES,
    STELLAR_SPECTRA_PHOENIX,
    STELLAR_SPECTRA_SOLAR,
    dataset_dir,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]
_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location('regime_set', _ROOT / 'tools' / 'regime_set.py')
suite = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(suite)

CASES = sorted(suite.INPUT.glob('*.toml'))
IRON = 'paleos_iron_eos_table_pt.dat'
PAIR = (
    'paleos_mgsio3_tables_pt_proteus_solid.dat',
    'paleos_mgsio3_tables_pt_proteus_liquid.dat',
)
WATER = 'paleos_water_eos_table_pt.dat'
HYDROGEN = 'chabrier2021_H.dat'


@pytest.fixture(autouse=True)
def complete_data(monkeypatch):
    """Submit without the data check at the site and return the actual check."""
    check = suite.lacking_data
    monkeypatch.setattr(suite, 'lacking_data', lambda *_: {})
    return check


def test_case_numbers():
    """Keep 26 numbered cases and one control with distinct output paths."""
    assert [int(p.name[:2]) for p in CASES] == list(range(27))
    assert len({tomllib.loads(p.read_text())['params']['out']['path'] for p in CASES}) == 27


@pytest.mark.parametrize('path', CASES, ids=lambda p: p.stem)
def test_regime_input(path):
    """Exercise the config reader and check exceptions to the common settings."""
    case = int(path.name[:2])
    cfg = read_config_object(path)
    chili = case in (1, 2, 7)
    assert cfg.interior_struct.module == 'zalmoxis'
    assert cfg.interior_energetics.module == 'aragog'
    assert cfg.outgas.module == ('atmodeller' if case in (5, 22) else 'calliope')
    assert cfg.planet.fO2_source == ('user_constant' if chili else 'from_O_budget')
    assert cfg.planet.elements.O_mode == 'ic_chemistry'
    atm = cfg.atmos_clim
    assert atm.module == 'agni'
    assert (atm.spectral_group, atm.spectral_bands) == (
        ('Dayspring', '48') if chili else ('Proudspire', '64')
    )
    assert atm.agni.psurf_thresh == pytest.approx(0.1 if chili else 1e-4)
    assert atm.p_top == pytest.approx(1e-4 if chili else 1e-10)
    stated = 'psurf_thresh' in tomllib.loads(path.read_text())['atmos_clim']['agni']
    assert stated == chili
    assert cfg.orbit.module == ('obliqua' if case in (19, 20) else None)
    if case == 19:
        tides = cfg.orbit.obliqua
        assert (tides.module_solid, tides.module_fluid) == ('solid1d-relax', 'none')
        assert cfg.orbit.perturber == 'star' and cfg.interior_energetics.heat_tidal
        assert cfg.orbit.eccentricity == pytest.approx(0.098)
    stop = cfg.params.stop
    assert stop.radeqm.enabled == (case in (1, 7, 8, 13, 14))
    if case == 1:
        assert not stop.solid.enabled
    if stop.radeqm.enabled:
        assert stop.strict
        assert (stop.radeqm.atol, stop.radeqm.rtol) == pytest.approx((1, 0.001))
    if case in (3, 4, 12, 17, 19):
        assert stop.solid.enabled and stop.solid.phi_crit == pytest.approx(0.01)
    if case in (3, 4, 12, 17):
        assert not stop.time.enabled and not stop.escape.enabled and not stop.strict
    if case and not chili:
        assert cfg.star.age_ini == pytest.approx({10: 9.998, 11: 0.998}.get(case, 0.01))
        assert cfg.params.dt.starspec == pytest.approx(5e5 if case == 11 else 1e9)
        assert not cfg.interior_struct.zalmoxis.dry_mantle
        assert stop.escape.p_stop == pytest.approx(1e-3)
        assert cfg.planet.elements.Xe_mode == 'solar'
    if case in (9, 10, 18):
        assert cfg.escape.zephyrus.scheme == 'el'
        assert cfg.escape.zephyrus.efficiency == pytest.approx({9: 1, 10: 1e-3, 18: 1e-4}[case])
    if case == 26:
        assert cfg.escape.zephyrus.scheme == 'dispatcher'
        assert stop.escape.enabled


def track():
    """Return a cooling trajectory with irregular steps and a nonzero mass."""
    return pd.DataFrame(
        dict(
            Time=[0.0, 1.0, 3.0, 5.0, 8.0],
            Phi_global=[1.0, 0.8, 0.2, 0.1, 0.0],
            T_magma=[3500.0, 3100.0, 2600.0, 2200.0, 1800.0],
            R_int=6.4e6,
            P_surf=[3.0, 5.0, 2.0, 0.1, 0.0005],
            F_atm=[400.0, 150.0, 50.0, 20.0, 0.0],
            M_planet=6.0e24,
            atm_converged=1,
            **{e + '_kg_total': 10.0 for e in 'HCNSO'},
            n_impacts_applied=0,
        )
    )


def test_crossings_and_impact():
    """Interpolate on model time but never across an impact."""
    rows = track()
    result = suite.landmarks(rows, [2.0])
    assert result['T_magma@2.0'] == pytest.approx(2850)
    assert result['first_0.4_yr'] == pytest.approx(7 / 3)
    assert result['last_0.01_yr'] == pytest.approx(7.7)
    rows.loc[2:, 'n_impacts_applied'] = 1
    assert suite.landmarks(rows, [3.0])['count_0.4'] == 0
    with pytest.raises(ValueError, match='bracket'):
        suite.landmarks(rows, [2.0])
    with pytest.raises(ValueError, match='bracket'):
        suite.landmarks(rows, [9.0])


def test_resume_count_and_bad_clock():
    """Count the first resumed step once and reject stalled clocks."""
    frame = suite.advances(pd.DataFrame({'Time': [0, 0, 0, *range(1, 21)]}))
    suffix = frame.iloc[8:]
    stop = read_config_object(CASES[6]).params.stop
    suite.check_end(suffix, 6, 12, stop)
    assert suffix.Time.iloc[0] == 8
    assert len(suffix) == 13
    with pytest.raises(ValueError, match='predicate'):
        suite.check_end(suffix.iloc[1:], 6, 12, stop)
    for t in ([], [0, 0], [0, 1, 1], [0, 1, 0], [0, np.nan], [0, np.inf], [2, 3]):
        with pytest.raises(ValueError, match='clock'):
            suite.advances(pd.DataFrame({'Time': t}))


def test_pressure_and_radiative_stops():
    """An empty start and carried fluxes cannot establish the expected endpoints."""
    stop = read_config_object(CASES[26]).params.stop
    rows = track().assign(
        esc_kg_cumulative=1.0, atm_fluxes_carried=0, atm_converged=1, F_tidal=0.0, F_radio=0.0
    )
    suite.check_end(rows, 26, 15, stop)
    with pytest.raises(ValueError, match='predicate'):
        suite.check_end(rows, 13, 14, stop)
    rows.loc[3, ['F_tidal', 'F_radio']] = [10.0, 9.0]
    suite.check_end(rows, 13, 14, stop)
    suite.check_end(rows, 1, 14, stop)
    for field in ('atm_fluxes_carried', 'atm_converged'):
        bad = rows.copy()
        bad.loc[3, field] = 1 - bad.loc[3, field]
        with pytest.raises(ValueError, match='predicate'):
            suite.check_end(bad, 1, 14, stop)
    with pytest.raises(ValueError, match='predicate'):
        suite.check_end(rows.tail(1), 1, 14, stop)
    with pytest.raises(ValueError, match='predicate'):
        suite.check_end(rows.assign(P_surf=0), 26, 15, stop)
    with pytest.raises(ValueError, match='predicate'):
        suite.check_end(rows.assign(atm_fluxes_carried=1), 13, 14, stop)
    with pytest.raises(TimeoutError):
        suite.check_end(rows, 13, 11, stop)
    with pytest.raises(ValueError, match='unexpected'):
        suite.check_end(rows, 3, 12, stop)
    with pytest.raises(ValueError, match='unexpected'):
        suite.check_end(rows, 3, 13, stop)
    suite.check_end(rows, 2, 10, stop)
    assert rows.Phi_global.iloc[-1] == 0
    assert stop.escape.p_stop == pytest.approx(0.001)


@pytest.mark.parametrize('case', [3, 4, 12, 17])
def test_cooling_end(case, tmp_path, monkeypatch):
    """Distinguish a normal clock stop from a premature or inconsistent result."""
    from types import SimpleNamespace

    from proteus.utils.terminate import check_termination

    ledger = tmp_path / 'clock'
    monkeypatch.setattr(suite, 'run', lambda *args, **kwargs: '123')
    suite.main(
        [
            'submit',
            '--ledger',
            str(ledger),
            '--case',
            str(case),
            '--ref',
            'HEAD',
            '--host',
            'habrok',
        ]
    )
    path = ledger / f'{case:02}-s0/case.toml'
    model = SimpleNamespace(
        config=read_config_object(path), directories={'output': tmp_path}, lockfile=path
    )
    stop = model.config.params.stop
    warm = track().assign(Phi_global=0.02, runtime=[0, 1, 2, 86399, 86400])
    cold = warm.copy()
    cold.loc[4, 'Phi_global'] = 0.01
    model.hf_row = warm.iloc[-2]
    assert not check_termination(model)
    for rows, code in ((warm, 11), (cold, 10)):
        model.hf_row = rows.iloc[-1]
        assert check_termination(model)
        assert int((tmp_path / 'status').read_text().splitlines()[0]) == code
        suite.check_end(rows, case, code, stop)
    for rows, code in (
        (warm, 10),
        (cold, 11),
        (warm.assign(runtime=86399), 11),
        (warm.assign(runtime=86400), 11),
        (warm.assign(Phi_global=[1, 1, 0, 1, 1]), 11),
    ):
        with pytest.raises(ValueError, match='predicate'):
            suite.check_end(rows, case, code, stop)


def inventory():
    """Break each side of the mass and energy checks independently."""
    frame = track()
    for e in 'HCNSO':
        for name, value in dict(
            total=10, atm=3, liquid=4, solid=1, condensed=1, sealed=1
        ).items():
            frame[f'{e}_kg_{name}'] = value
    for term in suite.STEP:
        frame[f'step_dE_{term}_J'] = 1.0
    frame = frame.assign(
        E_state_cons_J=10.0,
        step_dE_state_heat_J=4.0,
        step_solver_residual_J=0.0,
        E_state_heat_cons_J=np.arange(5) * 5,
        dE_predicted_cons_J=np.arange(5) * 5,
        E_residual_cons_J=0.0,
        solver_residual_J=0.0,
        E_residual_cons_frac=0.0,
        E_core_residual_frac=0.0,
    )
    for e in 'HCNSO':
        frame[f'esc_rate_{e}'] = frame[f'{e}_kg_floor_deleted'] = 0.0
    return frame.assign(esc_step_kg=0.0, esc_kg_cumulative=0.0, esc_rate_total=0.0)


def test_inventory_and_energy():
    """Reject missing phases and inconsistent heat terms."""
    cfg = read_config_object(CASES[3])
    frame = inventory()
    assert suite.closure(frame, cfg)['H_kg_error'] == 0
    assert suite.closure(frame, cfg)['solver_residual_J'] == 0
    with pytest.raises(ValueError, match='reservoir'):
        suite.closure(frame.assign(N_kg_atm=10004.0), cfg)
    with pytest.raises(ValueError, match='dE_predicted'):
        suite.closure(frame.assign(step_dE_F_int_J=-1), cfg)
    with pytest.raises(ValueError, match='heat ledger'):
        suite.closure(frame.assign(E_state_cons_J=0), cfg)
    with pytest.raises(KeyError):
        suite.closure(frame.drop(columns='O_kg_liquid'), cfg)
    with pytest.raises(ValueError, match='non-finite'):
        suite.closure(frame.assign(C_kg_total=np.nan), cfg)


def test_event_windows():
    """Find the first step with the physical trigger of each case."""
    i = np.arange(15)
    frame = pd.DataFrame(
        dict(
            age_star=i * 1e9,
            CO2_bar=i,
            H2_bar=5.0,
            H2O_bar=i + 1.0,
            N2_bar=8.0,
            evection_zone=i > 6,
            evection_dt_cap_yr=np.inf,
            Phi_global=(14 - i) / 14,
            star_spec_time=np.where(i < 8, 0.0, 8e6),
        )
    )
    assert suite.event_index(10, frame) == 10
    # The new spectrum of case 11 counts only while the mantle is partly molten.
    assert suite.event_index(11, frame) == 8
    assert suite.event_index(11, frame.assign(age_star=0.0)) == 8
    for other in (dict(star_spec_time=0.0), dict(Phi_global=0.01), dict(Phi_global=0.99)):
        with pytest.raises(ValueError, match='usable event for case 11'):
            suite.event_index(11, frame.assign(**other))
    assert suite.event_index(15, frame) == 6
    assert suite.event_index(20, frame) == 7
    assert suite.event_index(21, frame) == 9
    with pytest.raises(ValueError, match='usable event'):
        suite.event_index(15, frame.assign(H2_bar=30.0))
    # CO2 must pass H2: a lead from the start does not count, a later return to the lead does.
    with pytest.raises(ValueError, match='usable event'):
        suite.event_index(15, frame.assign(H2_bar=-1.0))
    assert (
        suite.event_index(15, frame.assign(H2_bar=np.where(i < 7, i - 2 + 4 * (i > 2), 5))) == 7
    )


@pytest.mark.parametrize('first', [0, 1, 4, 5, 6])
def test_an_event_leaves_enough_rows_for_the_restart(tmp_path, monkeypatch, first):
    """The restart comes 4 steps before the event and needs 5 rows, 3 of them at age 0."""
    monkeypatch.setenv('PROTEUS_DIR', str(tmp_path))
    frame = pd.DataFrame(dict(evection_zone=np.arange(15) >= first))
    # A replay can reach its event earlier than the control, so the search has no limit.
    assert suite.event_index(20, frame) == first
    monkeypatch.setattr(suite, 'leg', lambda config, name: (frame, 13))
    config = tomllib.loads(CASES[20].read_text())
    if first == 6:
        assert suite.prepare(config, 20) == 2
    else:
        with pytest.raises(ValueError, match=f'case 20 comes at step {first}'):
            suite.prepare(config, 20)


def test_radius_event():
    """Find the first structure update that shrinks the planet of case 18."""
    # Radii (m) of a trial run, after an invented expansion that is not the event.
    radius = np.repeat([7400000.0, 7491705.0, 7461838.0, 7435996.0], [5, 4, 5, 3])
    frame = pd.DataFrame(dict(R_int=radius, Phi_global=1.0))
    assert suite.event_index(18, frame) == 9
    # A fall right after a larger rise counts at its own step.
    rise = np.where(np.arange(17) == 6, 7.45e6, np.where(np.arange(17) > 6, 7.44e6, 7.4e6))
    assert suite.event_index(18, frame.assign(R_int=rise)) == 7
    # Neither a constant radius nor a larger planet is the event.
    for other in (7.4e6, np.sort(radius)):
        with pytest.raises(ValueError, match='usable event for case 18'):
            suite.event_index(18, frame.assign(R_int=other))


@pytest.mark.parametrize(
    ('cases', 'error'),
    [
        (['1', '10'], 'prepare'),
        (['22', '2', '--positive'], 'positive'),
        (['1', '2', '--restart', '8'], 'restart'),
        (['1', '--restart', '1'], 'restart variants'),
        (['1', '1'], 'duplicate'),
    ],
)
def test_invalid_batch(tmp_path, monkeypatch, cases, error):
    """Reject the entire list before the first valid case reaches the scheduler."""
    calls = []

    def record(*cmd, **kwargs):
        """Return a job ID if an invalid batch reaches Slurm."""
        calls.append(cmd[0])
        return '456' if cmd[0] == 'sbatch' else 'b' * 40

    monkeypatch.setattr(suite, 'run', record)
    jobs = tmp_path / 'jobs'
    cmd = ['submit', '--ledger', str(jobs), '--ref', 'HEAD', '--host', 'habrok', '--case']
    with pytest.raises(ValueError, match=error):
        suite.main([*cmd, *cases])
    assert not jobs.exists()
    (jobs / '02-s0').mkdir(parents=True)
    with pytest.raises(FileExistsError):
        suite.main([*cmd, '1', '2'])
    assert 'sbatch' not in calls
    assert not (jobs / '01-s0').exists()


def test_moon_input_in_job_folder(tmp_path, monkeypatch):
    """The control and replay use the same satellite data outside the checkout."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('PROTEUS_DIR', str(_ROOT))
    config = tomllib.loads(CASES[20].read_text())
    source = _ROOT / config['orbit']['satellite']['love_number_sat']
    assert source.is_file()

    def control(options, name):
        """Locate evection in the sixth advance."""
        assert name == 'control'
        assert Path(options['orbit']['satellite']['love_number_sat']) == source
        return pd.DataFrame(dict(evection_zone=[0] * 6 + [1], evection_dt_cap_yr=np.inf)), 13

    monkeypatch.setattr(suite, 'leg', control)
    assert suite.prepare(config, 20) == 2
    assert Path(config['orbit']['satellite']['love_number_sat']) == source


def test_submission_variants(tmp_path, monkeypatch):
    """Select the specified step policy, restart position and redox variant."""
    ledger = tmp_path / 'batch'
    base = ['submit', '--ledger', str(ledger), '--ref', 'HEAD', '--host', 'habrok', '--case']
    calls = []

    def command(*cmd, **kwargs):
        """Record Slurm arguments without a live submission."""
        calls.append(cmd)
        return '456;cluster' if cmd[0] == 'sbatch' else 'b' * 40

    monkeypatch.setattr(suite, 'run', command)
    suite.main([*base, '1', '--method', 'maximum', '--hysteresis', '3', '--restart', '8'])
    job = json.loads((ledger / '01-maximum3-r8-s0/job.json').read_text())
    assert job['restart'] == 8
    assert job['hysteresis'] == 3
    assert '--cpus-per-task=1' in calls[-1]
    suite.main([*base, '1', '--restart', '2'])  # the first step that leaves 5 rows
    assert json.loads((ledger / '01-r2-s0/job.json').read_text())['restart'] == 2
    suite.main([*base, '22', '--positive'])
    assert read_config_object(
        ledger / '22-plus-s0/case.toml'
    ).outgas.fO2_shift_IW == pytest.approx(6)
    for case in ('03', '04', '12', '17'):
        suite.main([*base, case])
        stop = read_config_object(ledger / f'{case}-s0/case.toml').params.stop
        assert stop.clock.enabled and stop.clock.maximum == pytest.approx(86400)
        assert stop.solid.enabled and not stop.time.enabled
        assert (
            '--time=25:05:00' in calls[-1] and 'timeout --kill-after=60 90000 ' in calls[-1][-1]
        )
    for case in ('03', '09', '13'):
        suite.main([*base, case, '--short'])
        folder = ledger / f'{case}-short-s0'
        stop = read_config_object(folder / 'case.toml').params.stop
        assert stop.time.enabled and stop.time.maximum == pytest.approx(1e6)
        assert not stop.solid.enabled
        assert 'timeout --kill-after=60 86400 ' in calls[-1][-1]
        assert not stop.strict and not stop.radeqm.enabled and not stop.escape.enabled
        assert read_config_object(CASES[int(case)]).params.stop.time.maximum > 1e6
        job = json.loads((folder / 'job.json').read_text())
        assert job['key'] == f'{case}-short'
        sample = track().assign(Time=[0, 1, 2, 999999, 1000001])
        suite.check_end(sample, int(case), 13, stop, short=True)
        with pytest.raises(ValueError, match='predicate'):
            suite.check_end(sample.assign(Time=1e6), int(case), 13, stop, short=True)
    suite.main([*base, '21', '--prepare'])
    job = json.loads((ledger / '21-s0/job.json').read_text())
    assert job['impact'] == suite.digest(suite.INPUT / 'impact.csv')
    for flags in (['1'], ['9', '--restart', '8'], ['3', '--method', 'maximum']):
        with pytest.raises(ValueError, match='short'):
            suite.main([*base, *flags, '--short'])
    with pytest.raises(ValueError, match='prepare'):
        suite.main([*base, '10'])
    with pytest.raises(ValueError, match='positive'):
        suite.main([*base, '2', '--positive'])
    with pytest.raises(SystemExit):
        suite.main(['collect', '--sha', 'a' * 40, '--ledger', str(ledger), '--case', '3'])


def test_shifts_and_cost():
    """A two percent change exceeds scatter, half the scatter does not."""
    base = {'T_magma': 3000.0, 'steps': 10, 'wall_s': 100.0, 'F_atm': 0.0}
    spread = dict.fromkeys(base, 0.0) | {'T_magma': 4.0}
    assert not suite.compare(base, base, spread)
    assert not suite.compare(base | dict(T_magma=3002.0, steps=15), base, spread)
    report = suite.compare(
        base | dict(T_magma=3060.0, steps=16, wall_s=151.0, F_atm=-1.0), base, spread
    )
    assert report['T_magma']['percent'] == pytest.approx(2)
    assert report['T_magma']['review'] == 'owner'
    assert report.keys() == base.keys()
    assert report['F_atm']['percent'] is None
    with pytest.raises(ValueError, match='invalid'):
        suite.compare(base | dict(steps=np.nan), base, spread)
    with pytest.raises(ValueError, match='missing'):
        suite.compare({}, base, spread)


def test_earth_mass_canary(monkeypatch):
    """Trace a change in the Earth mass through the CHILI structure target."""
    from proteus.interior_struct import zalmoxis
    from proteus.utils.constants import M_earth

    cfg = read_config_object(CASES[1])
    start = track()
    target = zalmoxis._structure_target_masses
    start['M_planet'] = target(cfg, {})[0]
    reference = suite.landmarks(start, [1.0])
    assert reference['M_planet'] == pytest.approx(M_earth)
    monkeypatch.setattr(zalmoxis, 'M_earth', 1.02 * M_earth)
    start['M_planet'] = target(cfg, {})[0]
    changed = suite.landmarks(start, [1.0])
    delta = suite.compare(changed, reference, dict.fromkeys(reference, 0.0))
    assert set(delta) == {'M_planet', 'M_planet_initial'}
    assert delta['M_planet']['percent'] == pytest.approx(2)


INSTALLATION = dict(
    modules={'aragog': 'abc'}, tables={'eos': '123'}, packages={'fwl-mors': '1'}, python='3.12'
)


def test_two_comparators_and_scatter(tmp_path):
    """Retain the worst seed, both comparisons and the reference across reads."""
    records = {}
    for seed, delta in enumerate([0, 2, -7, 4]):
        job = dict(key='03', seed=seed, sha='abc', config='c', tool='t', install='i', data='d')
        result = dict(
            code=13,
            **INSTALLATION,
            spectrum='abc',
            machine=['norma', 'cpu', 1],
            wall_s=10.0,
            diagnostics={},
            flags=dict(aragog_version='26.12.20'),
        )
        rows = track()
        rows.T_magma += delta
        records[seed] = (job, result, rows)
    pair = suite.snapshot({0: records[0], 1: records[1]}, [1.0, 2.0], True)
    assert pair['spread']['T_magma'] == pytest.approx(2)
    assert not suite.above_half_percent(pair)
    with pytest.raises(ValueError, match='two or four'):
        suite.snapshot({0: records[0]}, [], True)
    snap = suite.snapshot(records, [1.0, 2.0], True)
    path = tmp_path / '03.csv'
    suite.save_csv(path, snap)
    assert suite.load_csv(path) == snap
    assert snap['spread']['T_magma'] == pytest.approx(7.0)
    with pytest.raises(FileExistsError):
        suite.save_csv(path, snap)
    old = snap | {'values': snap['values'] | {'T_magma': 1700.0}}
    _, changes = suite.evaluate(records, snap, old)
    assert not changes['reference']
    assert set(changes['previous']) == {'T_magma'}
    with pytest.raises(ValueError, match='incompatible'):
        suite.evaluate(records, snap, old | dict(machine=['habrok', 'cpu', 1]))
    records[2][1]['flags']['aragog_version'] = '26.12.14'
    with pytest.raises(ValueError, match='mixed Aragog versions'):
        suite.snapshot(records, [1.0, 2.0], True)
    records[2][1]['flags']['aragog_version'] = '26.12.20'
    records[2][1]['machine'] = ['norma', 'other', 1]
    with pytest.raises(ValueError, match='mixed'):
        suite.snapshot(records, [1.0, 2.0], True)


def test_submit_collect(tmp_path, monkeypatch):
    """Simulate only the scheduler and verify failures before and after a complete fetch."""
    ledger = tmp_path / 'trial'
    args = ['--case', '3', '--ledger', str(ledger)]
    send = ['submit', *args, '--ref', 'main', '--host', 'norma2', '--install', 'test']
    get = ['collect', '--sha', 'a' * 40, *args, '--measure', '--local']

    def command(*cmd, **kwargs):
        """Stand in for git and the external Norma client."""
        if cmd[0] == 'git':
            return 'a' * 40
        assert cmd[:2] == ('norma', 'submit')
        assert cmd[cmd.index('timeout') + 2] == '90000'
        assert cmd[cmd.index('--mem') + 1] == '12'
        inputs = {cmd[i + 1] for i, word in enumerate(cmd) if word == '--input'}
        assert inputs == {f.name for f in kwargs['cwd'].iterdir()}
        assert inputs == {'case.toml', 'impact.csv', 'job.json', 'regime_set.py'}
        return 'run trial: cluster 123, folder remote'

    monkeypatch.setattr(suite, 'run', command)
    suite.main(send)
    folder = ledger / '03-s0'
    assert json.loads((folder / 'scheduler.json').read_text())['id'] == '123'
    record = json.loads((folder / 'job.json').read_text())
    assert record['tool_commit'] == 'a' * 40 and record['impact'] is None
    with monkeypatch.context() as patch:
        patch.setattr(suite, 'run', lambda *cmd, **_: 'b' * 40)
        with pytest.raises(FileExistsError):
            suite.main(send)
    assert suite.main(get)
    (folder / 'exit_code').write_text('124')
    assert suite.main(get)
    timeout = json.loads((ledger / 'report.json').read_text())['03']
    assert timeout['state'] == 'TIMEOUT' and timeout['end_states'] == ['failure']
    (folder / 'exit_code').write_text('0')
    job = json.loads((folder / 'job.json').read_text())
    job.pop('short', None)
    suite.write(folder / 'job.json', job)
    suite.write(
        folder / 'manifest.json', dict(job=job, machine=['norma', 'cpu', 1], **INSTALLATION)
    )
    track().assign(runtime=[0.0, 1.0, 3.0, 5.0, 8.0]).to_csv(
        folder / 'rows.csv.gz', index=False
    )
    suite.write(
        folder / 'result.json',
        dict(
            machine=['norma', 'cpu', 1],
            scheduler_id='123',
            code=10,
            phi_crit=0.01,
            wall_s=12.0,
            prepare_s=0.0,
            flags=dict(
                max_abs_residual=0.01,
                unconverged_rows=1,
                marks=['atm_unconverged'],
                aragog_version='26.12.20',
            ),
            diagnostics={},
            rows=suite.digest(folder / 'rows.csv.gz'),
            manifest=suite.digest(folder / 'manifest.json'),
        ),
    )
    original = json.loads((folder / 'result.json').read_text())
    path = folder / 'case.toml'
    source = path.read_text()
    assert source.count('maximum = 86400') == 1
    path.write_text(source.replace('maximum = 86400', 'maximum = 42'))
    wrong = job | dict(config=suite.digest(path))
    suite.write(folder / 'job.json', wrong)
    manifest_path = folder / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    suite.write(manifest_path, manifest | dict(job=wrong))
    suite.write(folder / 'result.json', original | dict(manifest=suite.digest(manifest_path)))
    with pytest.raises(ValueError, match='clock limit'):
        suite.collect_run(folder, False)
    suite.write(folder / 'job.json', job)
    suite.write(manifest_path, manifest)
    path.write_text(source)
    suite.write(folder / 'result.json', original | {'phi_crit': 0.4})
    with pytest.raises(ValueError, match='threshold'):
        suite.collect_run(folder, False)
    bad = dict(max_abs_residual=0.011, first_excess_yr=2.0, ledger_misses=3)
    suite.write(folder / 'result.json', original | {'flags': bad})
    assert suite.main(get)
    report = json.loads((ledger / 'report.json').read_text())['03']
    assert report['state'] == 'FAIL' and report['flags'] == bad
    assert not (ledger / '03-plain.csv').exists()
    suite.write(folder / 'result.json', original | {'failure': 'reservoir imbalance'})
    assert suite.main(get)
    assert json.loads((ledger / 'report.json').read_text())['03']['flags'] == original['flags']
    suite.write(folder / 'result.json', original)
    assert not suite.main(get)
    assert json.loads((ledger / 'report.json').read_text())['03']['flags'] == original['flags']
    assert not suite.main(get)
    assert json.loads((ledger / 'report.json').read_text())['03']['state'] == 'MEASURED'
    base = suite.load_csv(ledger / '03-plain.csv')
    refs = tmp_path / 'reference'
    refs.mkdir()
    with pytest.raises(ValueError, match='three perturbed'):
        suite.evaluate({0: suite.collect_run(folder, False)}, base, base)
    suite.save_csv(
        refs / '03.csv',
        base | {'starts': 4, 'tracks': base['tracks'] * 4, 'states': base['states'] * 4},
    )

    def fetch(*cmd):
        """Check the fetch request against files already on disk."""
        assert cmd[:3] == ('norma', 'fetch', job['name'])
        assert '/exit_code' in cmd

    monkeypatch.setattr(suite, 'run', fetch)
    compare = [
        'collect',
        '--sha',
        'a' * 40,
        *args,
        '--reference',
        str(refs),
        '--previous',
        str(refs),
    ]
    assert suite.main([*compare[:-1], str(tmp_path / 'absent')])
    failed = json.loads((ledger / 'report.json').read_text())['03']
    assert failed['state'] == 'REVIEW'
    assert failed['changes'] == {'reference': {}}
    assert '03.csv' in failed['reason']
    assert failed['end_states'] == ['solid'] and failed['code'] == 10
    assert failed['sha'] == job['sha'] and failed['starts'] == 1
    sample = suite.collect_run(folder, False)[1]
    assert {k: sample[k] for k in INSTALLATION} == INSTALLATION
    broken = tmp_path / 'broken'
    broken.mkdir()
    for content in ((refs / '03.csv').read_bytes(), b''):
        (broken / '03.csv').write_bytes(content)
        assert suite.main([*compare[:-1], str(broken)])
        failed = json.loads((ledger / 'report.json').read_text())['03']
        assert failed['state'] == 'REVIEW' and '03.csv' in failed['reason']
        assert failed['end_states'] == ['solid'] and failed['changes']['reference'] == {}
    assert (ledger / '03.csv').is_file()
    assert not suite.main(compare)
    row = json.loads((ledger / 'report.json').read_text())['03']
    assert row['state'] == 'PASS' and row['flags']['unconverged_rows'] == 1
    assert 'atm_unconverged' in row['flags']['marks']
    assert row['end_states'] == ['solid']
    assert row['comparison_end_yr'] == pytest.approx(8.0)
    assert row['flags']['aragog_version'] == base['aragog_version'] == '26.12.20'
    suite.write(folder / 'result.json', original | dict(scheduler_id='777'))
    assert suite.main(get)
    assert 'scheduler' in json.loads((ledger / 'report.json').read_text())['03']['reason']
    suite.write(folder / 'result.json', original)
    (folder / 'exit_code').write_text('2')
    assert suite.main(get)
    (folder / 'exit_code').write_text('0')
    result = json.loads((folder / 'result.json').read_text())
    suite.write(folder / 'result.json', result | {'code': 11})
    assert suite.main(get)
    assert json.loads((ledger / 'report.json').read_text())['03']['end_states'] == ['failure']
    (ledger / '03.csv').rename(ledger / 'solid.csv')
    (ledger / '03.npz').rename(ledger / 'solid.npz')
    warm = track().assign(Phi_global=0.2, runtime=[0, 1, 2, 5, 86400])
    warm.to_csv(folder / 'rows.csv.gz', index=False)
    clock = result | dict(code=11, rows=suite.digest(folder / 'rows.csv.gz'), wall_s=86401.0)
    suite.write(folder / 'result.json', clock)
    assert suite.main(compare)
    row = json.loads((ledger / 'report.json').read_text())['03']
    assert row['state'] == 'REVIEW' and row['end_states'] == ['24 h']
    assert row['comparison_end_yr'] == pytest.approx(8.0)
    assert 'end_state' in row['changes']['reference']
    track().assign(F_atm=np.inf).to_csv(folder / 'rows.csv.gz', index=False)
    suite.write(folder / 'result.json', result | {'rows': suite.digest(folder / 'rows.csv.gz')})
    assert suite.main(get)
    (folder / 'rows.csv.gz').write_bytes(b'changed')
    assert suite.main(get)
    suite.write(folder / 'scheduler.json', {'id': ''})
    assert suite.main(get)


@pytest.mark.parametrize(
    ('field', 'index', 'value', 'code', 'elapsed'),
    [
        ('runtime', 3, np.nan, 11, 86405),
        ('runtime', 0, -1.0, 11, 86405),
        ('runtime', 1, 0.0, 12, 10),
        ('runtime', 4, 2.5, 11, 86405),
        ('runtime', 5, np.inf, 12, 86400),
        ('runtime', -1, np.inf, 11, 86401),
        ('runtime', -1, -1.0, 12, 10),
        ('runtime', -1, np.inf, 12, 10),
        ('runtime', -1, np.nan, 12, 10),
        ('Phi_global', 0, np.nan, 11, 86405),
        ('Phi_global', 3, np.nan, 11, 86405),
        ('Phi_global', 4, -np.inf, 12, 10),
        ('Phi_global', -1, np.inf, 12, 86400),
    ],
)
def test_invalid_restart_prefix(tmp_path, monkeypatch, field, index, value, code, elapsed):
    """Report a corrupt prefix before a resume or a clock timeout, even at zero age."""
    import proteus.atmos_clim as climate

    def write_prefix(model, agni, resume):
        """Write a prefix with one invalid field in the raw helpfile."""
        assert not resume
        output = Path(model.directories['output'])
        output.mkdir()
        count = 9 if code == 11 else 11
        rows = pd.DataFrame(
            dict(
                Time=[0, 0, 0, *range(1, count - 2)],
                runtime=np.arange(count, dtype=float),
                Phi_global=1.0,
            )
        )
        rows.loc[count - 1, 'runtime'] = elapsed
        rows.loc[rows.index[index], field] = value
        rows.to_csv(output / 'runtime_helpfile.csv', sep='\t', index=False)
        (output / 'status').write_text(str(code))

    monkeypatch.setattr(suite, 'run', lambda *args, **kwargs: '123')
    monkeypatch.setattr(suite, 'run_leg', write_prefix)
    monkeypatch.setattr(suite, 'provenance', lambda *_: ['test'])
    monkeypatch.setattr(climate, 'agni', object(), raising=False)
    monkeypatch.setattr(suite.os, 'sched_getaffinity', lambda _: {3}, raising=False)
    monkeypatch.setattr(suite.os, 'sched_setaffinity', lambda *_: None, raising=False)
    for key in ('FWL_DATA', 'RAD_DIR'):
        monkeypatch.setenv(key, str(tmp_path))
    monkeypatch.setenv('SLURM_JOB_ID', '123')
    args = ['--case', '4', '--restart', '8', '--ledger', str(tmp_path / 'ledger')]
    suite.main(['submit', *args, '--host', 'habrok', '--ref', 'HEAD'])
    job = tmp_path / 'ledger' / '04-r8-s0'
    monkeypatch.chdir(job)
    reason = 'invalid run time' if field == 'runtime' else 'invalid melt fraction'
    with pytest.raises(ValueError, match=reason + ' before restart'):
        suite.main(['execute'])
    assert not (job / 'planet-resume.toml').exists()


@pytest.mark.parametrize(
    ('case', 'impact', 'code', 'prefix_code', 'elapsed'),
    [
        (1, False, None, 11, 8),
        (6, False, 12, 12, 10),
        (4, False, 10, 12, 10),
        (4, True, 10, 12, 10),
        (4, False, 11, 12, 10),
        (4, False, None, 12, 86400),
        (4, False, None, 11, 86401),
        (4, False, None, 11, 8),
    ],
)
def test_restart_worker(tmp_path, monkeypatch, case, impact, code, prefix_code, elapsed):
    """Run the worker with a synthetic model output and the real helpfile reader."""
    from types import SimpleNamespace

    from netCDF4 import Dataset

    import proteus.atmos_clim as climate
    from proteus import Proteus

    def save(atmos, dirs, time, suffix):
        """Write scalar flags under a new inode on each pass."""
        data = Path(dirs['output']) / 'data'
        data.mkdir(exist_ok=True)
        with Dataset(data / 'temporary.nc', 'w') as ds:
            ds.createVariable('flag_continuum', 'S1')[...] = b'y'
            ds.createVariable('transparent', 'S1')[...] = b'n'
        (data / 'temporary.nc').replace(data / (str(time) + suffix))

    agni = SimpleNamespace(write_atmos_ncdf=save, format_subyear_time=str)
    monkeypatch.setattr(climate, 'agni', agni, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(suite.os, 'sched_getaffinity', lambda _: {3}, raising=False)
    monkeypatch.setattr(suite.os, 'sched_setaffinity', lambda *_: None, raising=False)
    for key in ('FWL_DATA', 'RAD_DIR'):
        monkeypatch.setenv(key, str(tmp_path))
    monkeypatch.setattr(suite, 'provenance', lambda *_: ['norma', 'cpu', 1])
    path = tmp_path / 'case.toml'
    source = CASES[case].read_text()
    if case == 4:
        source += '\n[params.stop.clock]\nenabled = true\nmaximum = 86400\n'
    path.write_text(source)
    job = dict(
        case=case,
        host='habrok',
        short=False,
        seed=0,
        config=suite.digest(path),
        method=None,
        data=None,
        restart=8,
    )
    suite.write(tmp_path / 'job.json', job)
    (tmp_path / 'manifest.json').write_text('{}')
    calls = []
    checks = []
    read = suite.atmosphere_flags

    def inspect(path):
        """Count snapshots only after the actual flag check."""
        checks.append(read(path))

    monkeypatch.setattr(suite, 'atmosphere_flags', inspect)

    def start(model, *, offline, resume):
        """Supply 3 initial rows and the model's strict upper iteration limit."""
        assert offline
        out = Path(model.directories['output'])
        assert out.exists() == resume
        out.mkdir(exist_ok=resume)
        agni.write_atmos_ncdf(None, model.directories, 0)
        (out / 'data/-1.sflux').write_bytes(b'abc')
        count = model.config.params.stop.iters.maximum + 1
        if resume and case == 4:
            count = 23
        if not resume and prefix_code == 11:
            count = 9
        calls.append((out.name, count, resume))
        frame = pd.DataFrame({'Time': [0, 0, 0, *range(1, count - 2)]})
        for field in suite.FIELDS:
            frame[field] = 1.0
        for e in 'HCNSO':
            frame['esc_rate_' + e] = frame[f'{e}_kg_floor_deleted'] = 0.0
            for reservoir in ('total', 'atm', 'liquid', 'solid', 'condensed', 'sealed'):
                frame[f'{e}_kg_{reservoir}'] = 0.0
        for term in (*suite.STEP, 'state_heat'):
            frame[f'step_dE_{term}_J'] = 0.0
        frame = frame.assign(
            esc_step_kg=0.0,
            esc_kg_cumulative=0.0,
            esc_rate_total=0.0,
            E_state_cons_J=10.0,
            step_solver_residual_J=0.0,
            runtime=np.arange(count, dtype=float),
            atm_converged=1,
            T_cmb=4000.0,
            R_core=3e6,
            M_planet=1.0e24,
            n_impacts_applied=0.0,
            E_state_heat_cons_J=0.0,
            dE_predicted_cons_J=0.0,
            E_residual_cons_J=0.0,
            solver_residual_J=0.0,
            E_residual_cons_frac=0.0,
            E_core_residual_frac=0.0,
        )
        if case == 4:
            frame.loc[5, 'E_core_residual_frac'] = 0.003
            frame['H_kg_total'] = frame['H_kg_atm'] = 100.0
        if resume:
            frame.loc[11, 'T_magma'] += 10
            frame.loc[11:, 'runtime'] -= 7
        if not resume and case == 4:
            frame.loc[count - 1, 'runtime'] = elapsed
        if case == 4 and resume:
            assert model.config.params.stop.clock.maximum == pytest.approx(86390)
            if code == 10:
                frame.loc[22, 'Phi_global'] = 0.01
            else:
                frame.loc[22, 'runtime'] = 86390.0
            frame.loc[15, 'E_core_residual_frac'] = 0.002
            frame.loc[12:, 'H_kg_floor_deleted'] = 8.0
            frame.loc[12:, ['H_kg_atm', 'H_kg_total']] = 92.0
            if impact:
                frame.loc[14:, 'n_impacts_applied'] = 1.0
        frame.to_csv(out / 'runtime_helpfile.csv', sep='\t', index=False)
        (out / 'status').write_text(f'{code if resume else prefix_code}\n')

    monkeypatch.setattr(Proteus, 'start', start)
    monkeypatch.setenv('SLURM_JOB_ID', '123')
    prefix_rows = 9 if prefix_code == 11 else 11
    if case == 1:
        with pytest.raises(TimeoutError, match='clock limit'):
            suite.main(['execute'])
        assert calls == [('planet', prefix_rows, False)]
        return
    if prefix_code == 11 and elapsed < suite.LIMIT:
        with pytest.raises(ValueError, match='stop predicate failed'):
            suite.main(['execute'])
        assert calls == [('planet', prefix_rows, False)]
        return
    if code is None:
        status = suite.main(['execute'])
        assert status == suite.RESTART_CLOCK_EXIT
        assert 2 < status < 124
        (tmp_path / 'exit_code').write_text(str(status))
        suite.write(tmp_path / 'scheduler.json', {'id': '123'})
        with pytest.raises(TimeoutError, match='clock limit before restart'):
            suite.collect_run(tmp_path, False)
        suite.write(tmp_path / 'job.json', job | {'restart': 0})
        with pytest.raises(ValueError, match='job exited'):
            suite.collect_run(tmp_path, False)
        assert calls == [('planet', prefix_rows, False)]
        assert not (tmp_path / 'result.json').exists()
        return
    suite.main(['execute'])
    result = json.loads((tmp_path / 'result.json').read_text())
    manifest_path = tmp_path / 'manifest.json'
    assert result['scheduler_id'] == '123'
    assert result['manifest'] == suite.digest(manifest_path)
    assert result['code'] == code
    assert result['spectrum'] == '900150983cd24fb0d6963f7d28e17f72'
    assert agni.write_atmos_ncdf is save
    if case == 4:
        assert calls == [('planet', 11, False), ('planet', 23, True)]
        frame = pd.read_csv(tmp_path / 'rows.csv.gz')
        assert frame.Time.tolist() == list(range(8, 21))
        assert frame.runtime.iloc[:2].tolist() == [10.0, 14.0]
        if code == 11:
            assert frame.runtime.iloc[-1] == pytest.approx(86400)
        assert result['run_steps'] == 12
        if impact:
            assert 'unexpected impact' in result['failure']
            assert result['diagnostics'] == {}
            assert not any(k.startswith(('peak_', 'delta_')) for k in frame)
            return
        assert result['diagnostics']['E_core_residual_frac'] == pytest.approx(0.003)
        assert result['failure'] is None
        run = (job | dict(key='04', sha='abc'), result, frame)
        snap = suite.snapshot({0: run}, [], False)
        assert snap['values']['E_core_residual_frac'] == pytest.approx(0.002)
        assert snap['values']['H_kg_deleted'] == pytest.approx(8.0)
        assert snap['values']['T_magma_max'] == pytest.approx(11)
        return
    assert checks == [(b'y', b'n')] * 3
    assert calls == [('control', 23, False), ('planet', 11, False), ('planet', 23, True)]
    assert result['flags']['max_row_s'] == pytest.approx(4.0)
    assert 'restart_T_magma' in result['flags']['marks']
    assert result['diagnostics']['restart_T_magma'] == pytest.approx(10)
    assert result['diagnostics']['restart_R_int'] == 0
    assert pd.read_csv(tmp_path / 'rows.csv.gz').Time.tolist() == list(range(8, 21))


def test_evection_zone(tmp_path):
    """Use the stored controller flag even when the time step has no cap."""
    from netCDF4 import Dataset

    from proteus.utils.helper import format_subyear_time

    frame = pd.DataFrame(dict(Time=np.arange(8, dtype=float), evection_dt_cap_yr=np.inf))
    for age in frame.Time[1:]:
        with Dataset(tmp_path / (format_subyear_time(age) + '_orbit.nc'), 'w') as ds:
            ds.Time = age
            ds.zone = int(age >= 6)
    result = suite.evection_rows(frame, tmp_path)
    assert suite.event_index(20, result) == 6
    assert result.evection_zone.tolist() == [False] * 6 + [True, True]
    assert np.isfinite(result.to_numpy(dtype=float)).all()
    with Dataset(tmp_path / (format_subyear_time(1.0) + '_orbit.nc'), 'a') as ds:
        ds.Time = 1.5
    assert 'inconsistent' in _outcome(suite.evection_rows, frame, tmp_path)
    with Dataset(tmp_path / (format_subyear_time(1.0) + '_orbit.nc'), 'a') as ds:
        ds.Time = 1.0
        ds.zone = 2
    with pytest.raises(ValueError, match='inconsistent'):
        suite.evection_rows(frame, tmp_path)
    for bad in (np.nan, -np.inf):
        with pytest.raises(ValueError, match='cap'):
            suite.evection_rows(frame.assign(evection_dt_cap_yr=bad), tmp_path)


def test_impact_before_remelt(monkeypatch):
    """Check melt on the landing step before the remelt changes the row."""
    from types import SimpleNamespace

    from proteus.accretion import wrapper

    calls = []

    def apply(handler, event):
        """Apply a synthetic remelt on the current row."""
        calls.append(event)
        handler.hf_row['Phi_global'] = 0.6

    monkeypatch.setattr(wrapper, 'apply_impact', apply)
    model = SimpleNamespace(hf_row={'Phi_global': 0.39})
    with suite.check_impact_melt():
        wrapper.apply_impact(model, 1)
        assert model.hf_row['Phi_global'] == pytest.approx(0.6)
        for value in (0.4, np.nan, -0.01):
            model.hf_row['Phi_global'] = value
            with pytest.raises(ValueError, match='partial solidification'):
                wrapper.apply_impact(model, 2)
    assert calls == [1]
    assert wrapper.apply_impact is apply


def test_retention_without_escape():
    """A consistent phase sum cannot hide a change to the inventory."""
    cfg = read_config_object(CASES[8])
    assert not cfg.escape.module
    frame = inventory()
    assert suite.closure(frame, cfg)['H_kg_error'] == pytest.approx(0)
    frame.loc[4, ['H_kg_atm', 'H_kg_total']] = [1, 8]
    with pytest.raises(ValueError, match='H escape imbalance'):
        suite.closure(frame, cfg)


@pytest.mark.parametrize('field', [*INSTALLATION, 'spectrum'])
def test_scatter_installation(field):
    """Two starts with different modules, data files or star spectra cannot set a tolerance."""
    records = {i: _cooling_record(seed=i) for i in range(2)}
    assert suite.snapshot(records, [], True)['starts'] == 2
    text = field in ('python', 'spectrum')
    records[1][1][field] = 'other' if text else {'other': '456'}
    with pytest.raises(ValueError, match='mixed scatter'):
        suite.snapshot(records, [], True)


def test_control_event_time(tmp_path, monkeypatch):
    """Preserve fractional years in an impact taken from a continuous trajectory."""
    from proteus.accretion.common import read_timeline

    monkeypatch.chdir(tmp_path)
    (tmp_path / 'impact.csv').write_bytes((suite.INPUT / 'impact.csv').read_bytes())

    def control(config, name):
        """Locate an event during the ninth advance of an uninterrupted run."""
        assert name == 'control'
        assert not config['params']['stop']['iters']['enabled']
        if 'accretion' in config:
            assert config['accretion']['module'] == 'none'
        t = np.arange(15)
        return pd.DataFrame(dict(Time=t + 0.25, Phi_global=(14 - t) / 14, age_star=t * 1e9)), 10

    monkeypatch.setattr(suite, 'leg', control)
    config = tomllib.loads(CASES[21].read_text())
    assert suite.prepare(config, 21) == 5
    (event,) = read_timeline(config['accretion']['timeline']['timeline_path'])
    assert event.time == pytest.approx(9.25)
    assert event.f_melt == pytest.approx(0.3)
    assert suite.prepare(tomllib.loads(CASES[10].read_text()), 10) == 6


def test_the_control_of_case_11_holds_one_new_spectrum():
    """The control must pass the first new spectrum by a full step and end before the second."""
    dt = read_config_object(CASES[11]).params.dt
    # PROTEUS writes the first spectrum at 1 yr and a new one when it is older than starspec.
    latest = 1 + dt.starspec + dt.mushy_maximum
    assert latest == pytest.approx(504001)
    assert latest + dt.mushy_maximum < suite.CONTROL_END[11] < 2 * dt.starspec


@pytest.mark.parametrize('case', sorted(suite.EVENTS))
def test_control_configuration(case, tmp_path, monkeypatch):
    """Read the control configuration of each late case with the reader of PROTEUS."""

    def control(config, name):
        """Read the configuration that the control run gets and report a failed run."""
        path = tmp_path / f'{name}.toml'
        path.write_text(suite.toml.dumps(config))
        stop = read_config_object(path).params.stop
        assert not stop.iters.enabled and stop.time.enabled
        # The controls of 10, 11, 15 and 18 end shortly after their events.
        end = {10: 2.1e6, 11: 5.2e5, 15: 6e3, 18: 4e3}.get(case, 5e9)
        assert stop.time.maximum == pytest.approx(end)
        return None, 99

    monkeypatch.setenv('PROTEUS_DIR', str(suite.INPUT.parents[1]))
    monkeypatch.setattr(suite, 'leg', control)
    config = tomllib.loads(CASES[case].read_text())
    with pytest.raises(ValueError, match='^control failed: 99$'):
        suite.prepare(config, case)
    # The replay keeps its end time, so the 12 steps after the restart are not cut.
    assert config['params']['stop']['time']['maximum'] == pytest.approx(5e9)


def test_compute_manifest(tmp_path, monkeypatch):
    """Check checkout identity, host class and table digests with local files."""
    import proteus
    import proteus.data as data

    monkeypatch.chdir(tmp_path)
    root = tmp_path / 'PROTEUS'
    (root / '.git').mkdir(parents=True)
    (root / 'aragog/.git').mkdir(parents=True)
    monkeypatch.setenv('PROTEUS_DIR', str(root))
    monkeypatch.setattr(proteus, '__file__', str(root / 'src/proteus/__init__.py'))
    for key in suite.THREADS:
        monkeypatch.setenv(key, '1')
    monkeypatch.setattr(suite.os, 'sched_getaffinity', lambda _: {3}, raising=False)
    monkeypatch.setattr(suite.platform, 'node', lambda: 'norma2.test')
    cpu = tmp_path / 'cpuinfo'
    cpu.write_text('model name : test cpu\n')
    monkeypatch.setattr(suite, 'CPU_INFO', cpu)
    monkeypatch.setattr(suite, 'run', lambda *args: 'abc' if 'rev-parse' in args else '')
    folder = tmp_path / 'r12'
    folder.mkdir()
    absent = []
    monkeypatch.setattr(data, 'missing_files', lambda _: absent)

    def dataset(key, data_root=None):
        """Put the spectral files in one folder and the other data in one folder each."""
        return folder if key.startswith('atmos_clim.') else tmp_path / key

    # The structure module binds dataset_dir at its first import, so patch it first.
    monkeypatch.setattr('proteus.interior_struct.zalmoxis.dataset_dir', dataset)
    monkeypatch.setattr(data, 'dataset_dir', dataset)
    monkeypatch.setenv('FWL_DATA', str(tmp_path))
    monkeypatch.setattr('proteus.utils.data.FWL_DATA_DIR', tmp_path)
    pair = tmp_path / 'interior.eos.paleos_mgsio3'
    tables = [
        tmp_path / 'interior.eos.paleos_iron' / IRON,
        *(pair / name for name in PAIR),
        tmp_path / 'interior.eos.paleos_h2o' / WATER,
        tmp_path / 'interior.eos.chabrier_2021_hhe/EOS_Chabrier2021_HHe' / HYDROGEN,
    ]
    spectra = dataset('star.spectra.phoenix') / 'FeH-0.0_alpha+0.0'
    for path in (*tables, spectra / 'LTE.txt'):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'abc')
    tracks = tmp_path / 'r13/fs255_grid'
    tracks.mkdir(parents=True)
    (tracks / 'M1.track').write_bytes(b'abc')
    monkeypatch.setattr('mors.data.spada_data_dir', lambda: tracks)
    cfg = read_config_object(CASES[3])
    job = dict(host='norma2', sha='abc')
    with pytest.raises(ValueError, match='requested commit'):
        suite.provenance(job | dict(sha='def'), cfg)
    from importlib.metadata import version

    for i in (2, 1):
        info = tmp_path / str(i) / f'probe_pkg-{i}.dist-info'
        info.mkdir(parents=True)
        (info / 'METADATA').write_text(f'Name: Probe_Pkg\nVersion: {i}\n')
        monkeypatch.syspath_prepend(str(info.parent))
    monkeypatch.setenv('RAD_DIR', str(root / 'socrates'))
    (folder / 'solid').write_bytes(b'abc')
    absent.append('band.sf')
    with pytest.raises(FileNotFoundError, match='band.sf'):
        suite.provenance(job, cfg)
    absent.clear()
    for path in tables:
        away = path.rename(tmp_path / 'away')
        with pytest.raises(FileNotFoundError, match=path.name):
            suite.provenance(job, cfg)
        away.rename(path)
    # The record holds the tables that PROTEUS reads, not the caches or tables beside them.
    for name in ('solid.cache.pkl', 'solid.cache.pkl.tmp.123', 'solid_highres.dat'):
        (pair / name).write_bytes(b'other')
    with pytest.raises(ValueError, match='unexpected host'):
        suite.provenance(job | dict(host='norma1'), cfg)
    assert suite.provenance(job, cfg) == ['norma', 'test cpu', 1]
    result = json.loads((tmp_path / 'manifest.json').read_text())
    assert result['modules'] == dict(proteus='abc', aragog='abc')
    assert result['packages']['probe-pkg'] == version('probe-pkg') == '1'
    assert result['rad_dir'] == str(root / 'socrates')
    for name in ('socrates', 'prt', 'AGNI.kept-20261222-1'):
        (root / name / '.git').mkdir(parents=True)

    def status(*args):
        """Simulate a configured SOCRATES tree and edited unrelated checkouts."""
        if 'rev-parse' in args:
            return 'abc'
        folder = Path(args[2])
        if folder.name == 'socrates':
            return '' if ':(exclude)make/Mk_cmd' in args else ' M make/Mk_cmd'
        return ' M file' if folder.name in ('prt', 'AGNI.kept-20261222-1') else ''

    monkeypatch.setattr(suite, 'run', status)
    assert suite.provenance(job, cfg) == ['norma', 'test cpu', 1]
    for dirty in (
        'src',
        'aragog',
        'input/all_options.toml',
        'input/tutorials/tutorial_earth_moon.json',
    ):

        def changed(*args):
            """Return the tracked edit only when the query includes its location."""
            if 'rev-parse' in args:
                return 'abc'
            return ' M file' if Path(args[2]) == root / dirty or dirty in args else ''

        monkeypatch.setattr(suite, 'run', changed)
        with pytest.raises(ValueError, match='modified|requested commit'):
            suite.provenance(job, cfg)
    duplicate = tmp_path / 'modules/Aragog'
    (duplicate / '.git').mkdir(parents=True)
    monkeypatch.setattr(
        suite,
        'run',
        lambda *args: 'def' if args[2] == duplicate and 'rev-parse' in args else status(*args),
    )
    assert 'conflicting' in _outcome(suite.provenance, job, cfg)
    checksum = '900150983cd24fb0d6963f7d28e17f72'
    assert result['tables'] == {
        'interior.eos': {str(path.relative_to(tmp_path)): checksum for path in tables},
        'atmos_clim.spectral_files.proudspire.64': {'r12/solid': checksum},
        'star.tracks.spada': {'fs255_grid/M1.track': checksum},
    }


@pytest.mark.parametrize(
    ('case', 'dataset', 'filename'),
    [(1, STELLAR_SPECTRA_SOLAR, 'sun.txt'), (7, STELLAR_SPECTRA_MUSCLES, 'trappist-1.txt')],
)
def test_observed_spectrum_without_phoenix_helper(
    tmp_path, monkeypatch, case, dataset, filename
):
    """Check the observed spectrum even when MORS lacks the PHOENIX path helper."""
    monkeypatch.setenv('FWL_DATA', str(tmp_path))
    monkeypatch.setattr('proteus.utils.data.FWL_DATA_DIR', tmp_path)
    monkeypatch.setattr('mors.data.FWL_DATA_DIR', tmp_path)
    monkeypatch.delattr('mors.data.phoenix_composition', raising=False)
    cfg = read_config_object(CASES[case])
    missing = set(suite.missing_data(cfg))
    spectrum = dataset_dir(dataset) / filename
    assert str(spectrum) in missing
    assert spectrum.is_relative_to(tmp_path)
    spectrum.parent.mkdir(parents=True, exist_ok=True)
    spectrum.touch()
    assert set(suite.missing_data(cfg)) == missing - {str(spectrum)}


def test_phoenix_composition(tmp_path, monkeypatch):
    """Only a spectrum at the composition of the star satisfies the data check."""
    monkeypatch.setenv('FWL_DATA', str(tmp_path))
    monkeypatch.setattr('proteus.utils.data.FWL_DATA_DIR', tmp_path)
    monkeypatch.setattr('mors.data.FWL_DATA_DIR', tmp_path)
    cfg = read_config_object(CASES[3])
    cfg.star.mors.phoenix_FeH = -0.5
    cfg.star.mors.phoenix_alpha = 0.2
    root = dataset_dir(STELLAR_SPECTRA_PHOENIX)
    solar = root / 'FeH-0.0_alpha+0.0'
    solar.mkdir(parents=True)
    (solar / f'LTE_T05000_logg4.50_{solar.name}_phoenixMedRes_R05000.txt').touch()
    target = root / 'FeH-0.5_alpha+0.2'
    missing = set(suite.missing_data(cfg))
    assert str(target) in missing
    target.mkdir()
    (target / f'LTE_T05000_logg4.50_{target.name}_phoenixMedRes_R05000.txt').touch()
    assert set(suite.missing_data(cfg)) == missing - {str(target)}


def test_missing_data(tmp_path, monkeypatch, capsys):
    """Name the tables, tracks and spectra that PROTEUS reads but the data directory lacks."""
    from proteus.data import _fetcher

    root = tmp_path / 'fwl_data'
    monkeypatch.setenv('FWL_DATA', str(root))
    monkeypatch.setattr('proteus.utils.data.FWL_DATA_DIR', root)
    monkeypatch.setattr('mors.data.FWL_DATA_DIR', root)
    options = (_ROOT / suite.OPTIONS).read_text()
    assert options.count('"spada"') == 1
    target = tmp_path / 'target' / suite.OPTIONS
    target.parent.mkdir(parents=True)
    target.write_text(options.replace('"spada"', '"baraffe"'))
    monkeypatch.setenv('PROTEUS_DIR', str(tmp_path / 'target'))
    jobs = tmp_path / 'jobs'
    jobs.mkdir()
    monkeypatch.chdir(jobs)
    for case in (0, 1, 7, 24):
        (jobs / f'{case:02}.toml').write_bytes(CASES[case].read_bytes())

    def lacking():
        """Return the paths in the report relative to the data directory."""
        suite.main(['check'])
        report = json.loads(capsys.readouterr().out.splitlines()[-1])
        for case in (0, 1, 7, 24):
            assert (jobs / f'{case:02}.toml').read_bytes() == CASES[case].read_bytes()
        lines = {
            k: [f.strip() for text in v for f in text.splitlines()] for k, v in report.items()
        }
        return {
            k: {str(Path(f).relative_to(root)) for f in v if f.startswith(str(root))}
            for k, v in lines.items()
        }

    assert lacking() == dict.fromkeys(('00', '01', '07', '24'), {'.'})
    root.mkdir()
    first = lacking()
    for key in (
        'interior.eos.paleos_iron',
        'interior.eos.paleos_mgsio3',
        'interior.eos.paleos_mgsio3_unified',
        'atmos_clim.spectral_files.proudspire.64',
        'atmos_clim.spectral_files.dayspring.48',
    ):
        fetcher = _fetcher(key)
        fetcher.target_dir.mkdir(parents=True)
        for name in fetcher.registry:
            if 'highres' not in name:
                (fetcher.target_dir / name).touch()
    second = lacking()
    assert second['00'] < first['00'] and second['24'] < first['24']
    volatiles = {f for f in second['24'] if f.startswith('interior/eos/')}
    assert any(f.endswith('chabrier2021_H.dat') for f in volatiles)
    assert not any(f.startswith('interior/') for k in ('00', '01', '07') for f in second[k])
    stars = {k: v - volatiles for k, v in second.items()}
    assert all(len(v) == 2 for v in stars.values())
    # Case 0 takes the options of the target checkout, here with the Baraffe tracks.
    (grid,) = stars['00'] & stars['24']
    assert grid.endswith('FeH-0.0_alpha+0.0')
    assert any('baraffe' in f for f in stars['00'])
    assert any('spada' in f.lower() for f in stars['24'])
    (sun,) = {f for f in stars['01'] if f.endswith('/sun.txt')}
    (trappist,) = {f for f in stars['07'] if f.endswith('/trappist-1.txt')}
    assert 'solar' in sun.lower() and 'muscles' in trappist.lower()
    assert any('baraffe' in f for f in stars['07'])
    for name in set().union(*second.values()):
        path = root / name
        if path.suffix in ('.dat', '.txt'):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        else:
            path.mkdir(parents=True)
    # A folder under the name of a spectrum file does not replace the file.
    for key, name in (('01', sun), ('07', trappist)):
        assert name not in lacking()[key]
        (root / name).unlink()
        (root / name).mkdir()
        (root / name / 'file').touch()
        assert name in lacking()[key]
        (root / name / 'file').unlink()
        (root / name).rmdir()
        (root / name).touch()
    # A folder of spectra or tracks without a visible file still counts as missing.
    for name in set().union(*stars.values()):
        if (root / name).is_dir():
            (root / name / '.DS_Store').touch()
            (root / name / 'empty').mkdir()
    assert lacking()['24'] == stars['24']
    for name in set().union(*stars.values()):
        if (root / name).is_dir():
            (root / name / 'file').touch()
    assert lacking() == dict.fromkeys(('00', '01', '07', '24'), set())


@pytest.fixture
def eos_files(tmp_path, monkeypatch):
    """Create an empty file for each table that the EOS registry of PROTEUS names."""
    from proteus.interior_struct import zalmoxis

    root = tmp_path / 'fwl_data'
    root.mkdir()
    monkeypatch.setenv('FWL_DATA', str(root))
    monkeypatch.setattr('proteus.utils.data.FWL_DATA_DIR', root)
    monkeypatch.setattr('mors.data.FWL_DATA_DIR', root)
    monkeypatch.setenv('PROTEUS_DIR', str(_ROOT))
    registry = zalmoxis.load_zalmoxis_material_dictionaries()
    files = {Path(f) for entry in registry.values() for f in zalmoxis._table_paths(entry)}
    assert len(files) > 10
    for file in files:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
    return files


def absent_tables(cfg):
    """Return the names of the EOS tables that the data check calls missing."""
    text = '\n'.join(suite.missing_data(cfg))
    return {Path(f).name for f in re.findall(r'\S+/interior/eos/\S+', text)}


@pytest.mark.parametrize('path', CASES, ids=lambda p: p.stem)
def test_each_missing_table(path, eos_files):
    """Name each table that a case reads when it is the only one absent, and no other table."""
    case = int(path.stem[:2])
    _, cfg = suite.effective_config(path, case == 0)
    required = {IRON, *PAIR}
    if case == 0:
        required.add('paleos_mgsio3_eos_table_pt.dat')
    if case not in (0, 1, 2, 7):
        required |= {WATER, HYDROGEN}
    assert not absent_tables(cfg)
    for file in eos_files:
        expected = {file.name} & required
        file.unlink()
        assert absent_tables(cfg) == expected
        # A folder under the name of the table does not replace it.
        file.mkdir()
        (file / 'readme').touch()
        assert absent_tables(cfg) == expected
        (file / 'readme').unlink()
        file.rmdir()
        file.touch()
        required -= expected
    assert not required


@pytest.mark.parametrize(
    ('option', 'value', 'name'),
    [
        ('core_eos', 'Seager2007:iron', 'eos_seager07_iron.txt'),
        ('mantle_eos', 'PALEOS-2phase:MgSiO3-highres', 'solid_highres.dat'),
        ('ice_layer_eos', 'PALEOS:H2O', WATER),
        ('lowt_extension', True, 'solid_lowT.dat'),
    ],
)
def test_table_of_another_option(tmp_path, monkeypatch, eos_files, option, value, name):
    """Follow the options of the target checkout to a table that no numbered case reads."""
    options = tomllib.loads((_ROOT / suite.OPTIONS).read_text())
    options['interior_struct']['zalmoxis'][option] = value
    target = tmp_path / 'target' / suite.OPTIONS
    target.parent.mkdir(parents=True)
    target.write_text(suite.toml.dumps(options))
    monkeypatch.setenv('PROTEUS_DIR', str(tmp_path / 'target'))
    _, cfg = suite.effective_config(CASES[0], True)
    (solid,) = (f for f in eos_files if f.name == PAIR[0])
    extension = solid.with_name(solid.stem + '_lowT.dat')
    extension.touch()
    assert not absent_tables(cfg)
    (file,) = (f for f in (*eos_files, extension) if f.name.endswith(name))
    file.unlink()
    assert absent_tables(cfg) == {file.name}


@pytest.mark.parametrize('host', ['norma3', 'habrok'])
def test_data_check_before_submission(tmp_path, monkeypatch, capsys, complete_data, host):
    """Check all cases in one call at the site and submit nothing if a file is missing."""
    import tarfile

    calls = []
    monkeypatch.setattr(suite, 'lacking_data', complete_data)
    monkeypatch.setenv('NORMA_GATEWAY', 'door')
    report = {'24': ['/data/chabrier2021_H.dat'], '25': []}

    def command(*cmd, **kwargs):
        """Stand in for git, the Norma client, the gateway and the check at the site."""
        if cmd[0] == 'git':
            return 'a' * 40
        calls.append(cmd)
        if cmd[:3] == ('norma', 'submit', '--dry-run'):
            assert cmd[cmd.index('--install') + 1] == 'main'
            return 'if ! source /site/installs/main/env.sh; then\n'
        if cmd[0] == 'ssh':
            assert cmd[1] == 'door'
            assert 'source /site/installs/main/env.sh' in cmd[2]
            assert "export FWL_DATA='/data/with space'" in cmd[2]
            with tarfile.open(fileobj=kwargs['stdin']) as archive:
                assert sorted(archive.getnames()) == ['24.toml', '25.toml', 'regime_set.py']
        else:
            assert host == 'habrok' and cmd[:3] == ('python', 'regime_set.py', 'check')
            assert kwargs['env']['FWL_DATA'] == '/data/with space'
            assert (kwargs['cwd'] / '25.toml').is_file()
        return 'a note from the login shell\n' + json.dumps(report)

    monkeypatch.setattr(suite, 'run', command)
    ledger = tmp_path / 'week01'
    args = ['submit', '--ref', 'main', '--install', 'main', '--host', host, '--ledger']
    args += [str(ledger), '--data', '/data/with space', '--case', '24', '25']
    assert suite.main(args)
    text = capsys.readouterr().out
    assert '24' in text and '/data/chabrier2021_H.dat' in text
    assert len(calls) == (2 if host == 'norma3' else 1)
    assert not ledger.exists()


def test_tool_commit(tmp_path, monkeypatch):
    """Name the commit of the tool and mark a checkout with tracked edits."""
    import subprocess

    monkeypatch.setenv('GIT_CONFIG_GLOBAL', '/dev/null')
    monkeypatch.setenv('GIT_CONFIG_SYSTEM', '/dev/null')
    folder = tmp_path / 'input/regimes'
    folder.mkdir(parents=True)
    monkeypatch.setattr(suite, 'INPUT', folder)
    file = folder / 'case.toml'
    file.write_text('a')

    def git(*args):
        """Run Git in the temporary checkout."""
        user = ('-c', 'user.name=test', '-c', 'user.email=test@localhost')
        out = subprocess.run(
            ['git', '-C', tmp_path, *user, *args], check=True, capture_output=True, text=True
        )
        return out.stdout.strip()

    git('init', '-q')
    git('add', '.')
    git('commit', '-qm', 'Add a case')
    git('tag', 'v1')
    sha = git('rev-parse', 'HEAD')
    (folder / 'untracked').write_text('b')
    assert suite.tool_commit() == sha
    file.write_text('b')
    assert suite.tool_commit() == sha + '-modified'


def test_solver_start(tmp_path, monkeypatch):
    """Perturb the state at the solver call once, leaving zeros and the caller intact."""
    solver = pytest.importorskip('aragog.solver.entropy_solver').EntropySolver
    monkeypatch.chdir(tmp_path)

    def receive(self, start_time, end_time, y0, *args, **kwargs):
        """Return the input that reaches the solver."""
        return y0

    monkeypatch.setattr(solver, '_solve_cvode', receive)
    state = np.array([1.0, 0.0, -2.0])
    suite.kick(3)
    # The initial loop solves over a zero interval, then builds the state again.
    np.testing.assert_array_equal(solver._solve_cvode(None, 0.0, 0.0, state), state)
    assert not Path('start.npz').exists()
    actual = solver._solve_cvode(None, 0.0, 1.0, state)
    assert not np.array_equal(actual, state)
    assert actual[1] == 0
    np.testing.assert_array_equal(np.load('start.npz')['perturbed'], actual)
    np.testing.assert_array_equal(solver._solve_cvode(None, 0.0, 1.0, state), [1.0, 0.0, -2.0])
    suite.kick(1)
    with pytest.raises(ValueError, match='ineffective'):
        solver._solve_cvode(None, 0.0, 1.0, np.zeros(2))


def test_reject_incomplete_jobs(tmp_path):
    """Reject ambiguous requests and malformed CSV metadata before a comparison."""
    sha = suite.run(suite.sys.executable, '-c', 'print(1234)')
    assert sha == '1234'
    for text in ('broken,{}\n', 'meta,{}\nx,1,1\nx,1,1\n'):
        file = tmp_path / 'invalid.csv'
        file.write_text(text)
        with pytest.raises(ValueError):
            suite.load_csv(file)
    args = ['--case', '3', '--ledger', str(tmp_path)]
    with pytest.raises(SystemExit):
        suite.main(
            ['collect', '--sha', 'a' * 40, *args, '--measure', '--previous', str(tmp_path)]
        )
    with pytest.raises(SystemExit):
        suite.main(['collect', '--sha', 'a' * 40, *args, '--hysteresis', '3'])
    with pytest.raises(SystemExit):
        suite.main(
            [
                'collect',
                '--sha',
                'a' * 40,
                '--case',
                '3',
                '--ledger',
                str(tmp_path / 'missing'),
                '--measure',
            ]
        )


def test_job_name_length(tmp_path, monkeypatch):
    """A job name has at most 64 characters, the limit of norma, so a longer one stops the plan."""
    monkeypatch.setattr(suite, 'run', lambda *cmd, **kwargs: 'run x: cluster 7, folder y')
    args = ['submit', '--ref', 'main', '--install', 'main', '--host', 'norma3', '--case', '3']
    # The suffix '-03-s0-' and 12 hexadecimal digits take 19 characters.
    assert not suite.main([*args, '--ledger', str(tmp_path / ('a' * 45))])
    job = json.loads((tmp_path / ('a' * 45) / '03-s0/job.json').read_text())
    assert len(job['name']) == 64
    with pytest.raises(ValueError, match='ledger name'):
        suite.main([*args, '--ledger', str(tmp_path / ('a' * 46))])
    assert not (tmp_path / ('a' * 46)).exists()


def test_refuse_ambiguous_submission(tmp_path, monkeypatch):
    """A missing installation or an unknown job ID cannot count as a submission."""
    monkeypatch.setattr(suite, 'run', lambda *cmd, **kwargs: 'unknown')
    args = [
        'submit',
        '--host',
        'norma2',
        '--ref',
        'HEAD',
        '--ledger',
        str(tmp_path / 'batch'),
        '--case',
        '3',
    ]
    with pytest.raises(ValueError, match='install'):
        suite.main(args)
    args.extend(['--install', 'setup'])
    with pytest.raises(ValueError, match='absolute'):
        suite.main([*args, '--data', 'relative'])
    with pytest.raises(ValueError, match='restart'):
        suite.main([*args, '--restart', '3'])
    with pytest.raises(ValueError, match='job id'):
        suite.main(args)
    assert (tmp_path / 'batch/03-s0/submission.txt').read_text() == 'unknown\n'
    assert not (tmp_path / 'batch/03-s0/scheduler.json').exists()


WAITING = 'norma: proteus-dev-6 has 20 waiting jobs; submit more when some of them started'
BUILD = (
    'norma: b/week01 uses the same folder or install as a job in the pool: '
    'b/install:main (cluster 9, {state}); wait until it ends, or remove it with norma rm'
)
NO_JOB = '\nnorma: no job went to the pool; you can repeat the command'
UNSURE = """
norma: no look into the pool either: timed out
norma: the job is in the pool now, or it never comes. Its FleetId is 0a. Before you repeat \
the command, run norma status --id 0a: it shows if the job waits, runs or has ended"""
QOS = (
    'sbatch: error: Batch job submission failed: Job violates accounting/QOS policy '
    "(job submit limit, user's size and/or time limits)"
)


@pytest.mark.parametrize(
    ('host', 'code', 'text', 'refused'),
    [
        ('norma3', 1, WAITING, True),
        ('norma3', 1, BUILD.replace('{state}', 'running'), True),
        (
            'norma3',
            1,
            BUILD.replace('{state}', 'position 2 in the line, starts by itself'),
            True,
        ),
        ('norma3', 1, 'norma: install a of b is not ready (/x/INSTALL_OK missing)', True),
        ('norma3', 1, f'norma: no connection to x: timed out{NO_JOB}', True),
        (
            'norma3',
            1,
            f'norma: remote command failed (exit 1): ERROR: a\nERROR: b{NO_JOB}',
            True,
        ),
        ('habrok', 1, QOS, True),
        ('habrok', 1, f'sbatch: error: QOSMaxSubmitJobPerUserLimit\n{QOS}', True),
        # The scheduler can hold a job after each of these answers.
        ('norma3', 255, WAITING, False),
        ('norma3', 1, f'norma: no connection to x: timed out{UNSURE}', False),
        ('norma3', 1, f'{NO_JOB.strip()}{UNSURE}', False),
        ('norma3', 1, f'norma: no connection to x: timed out\n{WAITING}', False),
        ('norma3', 1, f'{WAITING}\nnorma: no connection to x: timed out', False),
        ('norma3', 1, BUILD.replace('install:', '').replace('{state}', 'running'), False),
        ('norma3', 1, BUILD.replace('{state}', 'running\nnorma: a new error'), False),
        ('norma3', 1, 'norma: limit: a new kind of limit', False),
        ('norma3', 1, 'norma: no connection to x: the service is not ready', False),
        ('norma3', 1, QOS, False),
        ('habrok', 1, WAITING, False),
        ('habrok', 1, f'{QOS}\nsbatch: error: Socket timed out', False),
        ('habrok', 1, 'sbatch: error: Batch job submission failed: Socket timed out', False),
    ],
)
def test_refused_submission(tmp_path, monkeypatch, capsys, host, code, text, refused):
    """Keep no folder for a refused job, list the rest and continue in the same ledger."""
    import subprocess

    program = 'sbatch' if host == 'habrok' else 'norma'
    sent = []
    full = True

    def scheduler(*cmd, **kwargs):
        """Accept one job and refuse the second until the queue has room."""
        if cmd[0] == 'git':
            return 'a' * 40
        assert cmd[0] == program and kwargs['stderr'] == subprocess.STDOUT
        key = kwargs['cwd'].name
        name = json.loads((kwargs['cwd'] / 'job.json').read_text())['name']
        assert cmd[cmd.index('--name' if program == 'norma' else '--job-name') + 1] == name
        if full and sent:
            raise subprocess.CalledProcessError(code, cmd, output=text + '\n')
        sent.append(key)
        number = 100 + len(sent)
        return str(number) if host == 'habrok' else f'run x: cluster {number}, folder y'

    monkeypatch.setattr(suite, 'run', scheduler)
    ledger = tmp_path / 'week01'
    args = ['submit', '--ref', 'main', '--install', 'main', '--host', host]
    args += ['--ledger', str(ledger), '--case', '0', '25', '24']
    assert suite.main(args)
    out = capsys.readouterr().out
    assert text in out and ('look by hand' in out) != refused
    assert sent == ['00-s0']
    left = '25-s0 24-s0' if refused else '24-s0'
    assert f'not submitted: {left}\n' in out
    assert (ledger / '25-s0').exists() != refused
    assert not (ledger / '24-s0').exists()
    assert len(list(ledger.iterdir())) == (1 if refused else 2)
    first = (ledger / '00-s0/job.json').read_bytes()
    full = False
    monkeypatch.setattr(suite, 'tool_commit', lambda: 'b' * 40)
    if not refused:
        assert (ledger / '25-s0/submission.txt').read_text() == text + '\n'
        with pytest.raises(FileExistsError, match='25-s0'):
            suite.main(args)
        assert sent == ['00-s0']
        return
    assert not suite.main(args)
    assert sent == ['00-s0', '25-s0', '24-s0']
    assert (ledger / '00-s0/job.json').read_bytes() == first
    assert not suite.main(args) and len(sent) == 3
    suite.main([*args, '--method', 'maximum'])
    assert len(sent) == 6
    with pytest.raises(FileExistsError, match='00-s0'):
        suite.main([*args, '--data', '/other'])


def test_depleted_inventory(capsys):
    """Apply only the absolute margin once a reservoir reaches zero."""
    cfg = read_config_object(CASES[9])
    cfg.outgas.solver_rtol = 1e-6
    frame = inventory().assign(
        N_kg_total=[1e10, 0, 0, 0, 0],
        N_kg_atm=[1e10 - 7, 9993, 0, 0, 0],
        N_kg_floor_deleted=[0, 1e10, 1e10, 1e10, 1e10],
    )
    with pytest.raises(ValueError) as exc:
        suite.closure(frame.assign(C_kg_total=[10, 10, -1, 10, 10]), cfg)
    assert str(exc.value) == "['C'] reservoir imbalance"
    assert suite.closure(frame, cfg)['N_kg_error'] == pytest.approx(10000)
    capsys.readouterr()
    frame.loc[1, 'N_kg_atm'] += 1
    frame.loc[2, ['N_kg_total', 'N_kg_atm']] = [2e10, 2e10 - 7]
    with pytest.raises(ValueError, match=r"^\['N'\] reservoir imbalance$"):
        suite.closure(frame, cfg)
    assert 'N_kg_error = 10001' in capsys.readouterr().out


def test_escape_integral():
    """Separate the capped debit from requested mass and floor deletions."""
    from proteus.utils.constants import secs_per_year

    cfg = read_config_object(CASES[9])
    cfg.planet.fO2_source = 'user_constant'
    rate = np.array([0, 4, 1, 0, 0]) / secs_per_year
    hydrogen = np.array([0, 1, 0.5, 0, 0]) / secs_per_year
    rows = inventory().assign(
        esc_rate_total=rate,
        esc_rate_H=hydrogen,
        esc_rate_O=rate - hydrogen,
        esc_step_kg=[0, 2, 2, 0, 0],
        esc_kg_cumulative=[0, 2, 4, 4, 4],
        H_kg_total=[10, 9.5, 7.75, 7.75, 7.75],
        H_kg_atm=[3, 2.5, 0.75, 0.75, 0.75],
        H_kg_floor_deleted=[3, 3, 3.75, 3.75, 3.75],
    )
    with pytest.raises(ValueError, match=r'^H escape imbalance of -1\.25 kg$'):
        suite.closure(rows.assign(H_kg_total=[10, 9, 9, 9, 9], H_kg_atm=[3, 2, 2, 2, 2]), cfg)
    result = suite.closure(rows, cfg)
    assert result['H_kg_requested'] == pytest.approx(2)
    assert result['H_kg_escaped'] == pytest.approx(1.5)
    assert result['H_kg_deleted'] == pytest.approx(0.75)
    for key in ('esc_kg_cumulative', 'esc_rate_total'):
        with pytest.raises(ValueError, match='inconsistent escape ledger'):
            suite.closure(rows.assign(**{key: 0.0}), cfg)
    for key, error in [('H_kg_floor_deleted', 0.75), ('esc_rate_H', 1.5)]:
        with pytest.raises(ValueError) as exc:
            suite.closure(rows.assign(**{key: 0.0}), cfg)
        assert str(exc.value) == f'H escape imbalance of {error} kg'
    for key, values in (
        ('H_kg_floor_deleted', [3, 4, 3.75, 3.75, 3.75]),
        ('esc_rate_H', np.array([0, -1, 1, 0, 0]) / secs_per_year),
        ('esc_rate_H', np.array([0, 1, 0.5, 1, 0]) / secs_per_year),
    ):
        with pytest.raises(ValueError, match='H escape imbalance'):
            suite.closure(rows.assign(**{key: values}), cfg)
    cfg.planet.fO2_source = 'from_O_budget'
    with pytest.raises(ValueError, match=r'^O escape imbalance of -2\.5 kg$'):
        suite.closure(rows, cfg)


@pytest.mark.parametrize('flags', ['yn', 'ny', 'yy', 'nn', 'xn', 'y'])
def test_atmosphere_flags(tmp_path, flags):
    """Only complementary scalar byte flags describe a valid atmosphere."""
    from netCDF4 import Dataset

    path = tmp_path / '1_atm.nc'
    with Dataset(path, 'w') as ds:
        for name, value in zip(('flag_continuum', 'transparent'), flags):
            ds.createVariable(name, 'S1')[...] = value.encode()
    if flags in ('yn', 'ny'):
        assert suite.atmosphere_flags(path) == tuple(c.encode() for c in flags)
    else:
        with pytest.raises(ValueError, match='atmosphere'):
            suite.atmosphere_flags(path)
    with Dataset(path, 'w') as ds:
        ds.createDimension('one', 1)
        ds.createVariable('flag_continuum', 'S1', ('one',))[:] = b'y'
        ds.createVariable('transparent', 'S1')[...] = b'n'
    with pytest.raises(ValueError, match='atmosphere'):
        suite.atmosphere_flags(path)


def test_stale_snapshot(tmp_path):
    """Reject an absent write even if an earlier snapshot has the same name."""
    from types import SimpleNamespace

    def ignore(*args, **kwargs):
        """Return without a write, as for an unallocated column."""

    agni = SimpleNamespace(write_atmos_ncdf=ignore, format_subyear_time=str)
    model = SimpleNamespace(start=ignore)
    with pytest.raises(ValueError, match='no atmosphere'):
        suite.run_leg(model, agni, False)
    (tmp_path / 'data').mkdir()
    (tmp_path / 'data/0_atm.nc').touch()
    model.start = lambda **kw: agni.write_atmos_ncdf(None, dict(output=tmp_path), 0)
    with pytest.raises(ValueError, match='stale atmosphere'):
        suite.run_leg(model, agni, True)
    assert agni.write_atmos_ncdf is ignore


def test_escape_across_impact():
    """Charge the dry impact row for escape without inventing delivered carbon."""
    from proteus.utils.constants import secs_per_year

    cfg = read_config_object(CASES[21])
    mass = pd.read_csv(suite.INPUT / 'impact.csv').M_impactor.iloc[0]
    rows = inventory().assign(
        n_impacts_applied=[0, 0, 1, 1, 1],
        esc_kg_cumulative=[0, 0, 1, 1, 1],
        esc_step_kg=[0, 0, 1, 0, 0],
        esc_rate_total=np.array([0, 0, 0.5, 0, 0]) / secs_per_year,
        C_kg_total=[10, 10, 9, 9, 9],
        C_kg_atm=[3, 3, 2, 2, 2],
    )
    rows['esc_rate_C'] = rows.esc_rate_total
    rows['M_accreted_rock'] = mass * rows.n_impacts_applied
    rows['M_planet'] += rows.M_accreted_rock
    assert suite.closure(rows, cfg)['C_kg_escaped'] == pytest.approx(1)
    for i in [1, 2, 4]:
        bad = rows.copy()
        bad.loc[i, 'C_kg_total'] -= 1
        with pytest.raises(ValueError, match='impact|escape'):
            suite.closure(bad, cfg)


def test_buffered_oxygen_phase_sum():
    """A changing oxygen total must still equal the sum of its phases."""
    cfg = read_config_object(CASES[9])
    cfg.planet.fO2_source = 'user_constant'
    rows = inventory().assign(O_kg_total=[10, 10, 10, 10, 2e5], O_kg_atm=[3, 3, 3, 3, 2e5 - 7])
    assert suite.closure(rows, cfg)['O_change_kg'] == pytest.approx(199990)
    with pytest.raises(ValueError, match='reservoir'):
        suite.closure(rows.assign(O_kg_atm=3.0), cfg)


def test_late_escape_step():
    """Recover a step duration to the precision of the recorded age."""
    from proteus.utils.constants import secs_per_year

    step = 10.1
    age = 4e9
    assert (age + step) - age < step
    rows = (
        inventory()
        .iloc[:2]
        .assign(
            Time=[age, age + step],
            esc_step_kg=[0, step],
            esc_kg_cumulative=[0, step],
            esc_rate_total=[0, 1 / secs_per_year],
            esc_rate_H=[0, 1 / secs_per_year],
            H_kg_total=[100, 100 - step],
        )
    )
    assert suite.escape_budget(rows, 'H')['H_kg_escaped'] == pytest.approx(step)
    with pytest.raises(ValueError, match='escape'):
        suite.escape_budget(rows.assign(Time=[age, age + step - 1e-4]), 'H')


@pytest.mark.parametrize('initial,limit', [(0, 10000), (200, 2)])
def test_escape_tolerance(initial, limit):
    """Distinguish a missing inventory from a small positive one."""
    rows = inventory().iloc[:2].assign(C_kg_total=[float(initial), initial + limit])
    assert suite.escape_budget(rows, 'C')['C_kg_escaped'] == 0
    rows.loc[1, 'C_kg_total'] += 0.01
    with pytest.raises(ValueError, match='escape'):
        suite.escape_budget(rows, 'C')


def test_prefix_preserves_stop(tmp_path, monkeypatch):
    """The iteration limit for a prefix must not leak into a resumed run."""
    from types import SimpleNamespace

    import proteus
    import proteus.atmos_clim as climate

    def stop_after_config(config_path):
        """Read the exact stop sent to the model without starting a run."""
        stop = read_config_object(Path(config_path)).params.stop
        assert stop.iters.maximum == 10 and not stop.strict
        raise RuntimeError('prefix written')

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(climate, 'agni', SimpleNamespace(), raising=False)
    monkeypatch.setattr(proteus, 'Proteus', stop_after_config)
    config = tomllib.loads(CASES[1].read_text())
    with pytest.raises(RuntimeError, match='prefix written'):
        suite.leg(config, 'planet', 8)
    assert config == tomllib.loads(CASES[1].read_text())


def test_malformed_snapshot_text(tmp_path):
    """A variable length string cannot replace a scalar character flag."""
    from netCDF4 import Dataset

    path = tmp_path / '1_atm.nc'
    with Dataset(path, 'w') as ds:
        ds.createVariable('flag_continuum', str)[...] = 'y'
        ds.createVariable('transparent', 'S1')[...] = b'n'
    with Dataset(path) as ds:
        assert ds['flag_continuum'][...] == 'y'
    with pytest.raises(ValueError, match='atmosphere'):
        suite.atmosphere_flags(path)


def test_impact_counter():
    """Refuse extra impacts and invalid sequences of impact counts."""
    cfg = read_config_object(CASES[21])
    rows = inventory()
    with pytest.raises(ValueError, match='unexpected impact'):
        suite.closure(
            rows.assign(n_impacts_applied=[0, 0, 1, 1, 1]), read_config_object(CASES[12])
        )
    for counter in (
        [0, 1, 1, 2, 2],
        [0, 0, 0, 0, 0],
        [1, 2, 2, 3, 3],
        [0, 1, 1, 3, 3],
        [0, 1, 1, 0, 0],
        [0, 0, 0.5, 1, 1],
    ):
        with pytest.raises(ValueError, match='impact'):
            suite.closure(rows.assign(n_impacts_applied=counter), cfg)


def test_case14_nitrogen():
    """Accept the largest measured discrepancy and reject a 0.1% deficit in one row."""
    cfg = read_config_object(CASES[14])
    total = 7.882316985267012e18
    rows = inventory().assign(
        N_kg_total=total,
        N_kg_atm=7.69383610525069e18,
        N_kg_liquid=1.8843961347368218e17,
        N_kg_solid=0.0,
        N_kg_condensed=0.0,
        N_kg_sealed=0.0,
    )
    error = suite.closure(rows, cfg)['N_kg_error']
    assert error / total == pytest.approx(5.23533153e-6)
    assert error < cfg.outgas.solver_rtol * total < 0.001 * total < cfg.outgas.mass_thresh
    rows.loc[2, 'N_kg_atm'] = 0.999 * total - rows.loc[2, 'N_kg_liquid']
    with pytest.raises(ValueError, match=r"^\['N'\] reservoir imbalance$"):
        suite.closure(rows, cfg)


def test_mass_threshold_limits_absolute_margin():
    """A small mass threshold also limits the discrepancy at zero inventory."""
    cfg = read_config_object(CASES[14])
    cfg.outgas.mass_thresh = 500.0
    rows = inventory().assign(N_kg_total=0.0, N_kg_atm=493.0)
    assert suite.closure(rows, cfg)['N_kg_error'] == pytest.approx(500)
    rows.loc[2, 'N_kg_atm'] += 1
    with pytest.raises(ValueError, match=r"^\['N'\] reservoir imbalance$"):
        suite.closure(rows, cfg)


def test_solver_mass_tolerance():
    """Use the case tolerance even when the initial inventory exceeds the floor."""
    cfg = read_config_object(CASES[14])
    rows = inventory().assign(N_kg_total=1e10, N_kg_atm=1e10 - 7 + 62000)
    assert suite.closure(rows, cfg)['N_kg_error'] == pytest.approx(62000)
    cfg.outgas.solver_rtol = 5e-6
    with pytest.raises(ValueError, match='reservoir imbalance'):
        suite.closure(rows, cfg)


@pytest.mark.parametrize('sign', [-1, 1])
def test_report_limits(tmp_path, sign):
    """Exclude the initial state and include the first excess of either sign."""
    rows = inventory().assign(
        E_residual_cons_J=[2, 0, 0.01 * sign, 0, 0],
        E_state_heat_cons_J=0.0,
        runtime=[0, 300, 450, 600, 601],
    )
    log = tmp_path / 'proteus_00.log'
    log.write_text('[ INFO  ] Interior module   aragog version 26.12.18+g1234\n')
    flags = suite.run_flags(rows, tmp_path)
    assert flags['first_excess_yr'] is None and flags['marks'] == []
    assert flags['aragog_version'] == '26.12.18+g1234'
    rows.loc[1, 'E_residual_cons_J'] = sign * 0.011
    rows.loc[3, 'E_residual_cons_J'] = sign * 0.4
    flags = suite.run_flags(rows, tmp_path)
    assert flags['first_excess_yr'] == pytest.approx(rows.Time[1])
    assert flags['max_abs_residual'] == pytest.approx(0.4)
    with pytest.raises(ValueError, match='non-finite'):
        suite.run_flags(rows.assign(E_residual_cons_J=np.nan), tmp_path)
    with pytest.raises(ValueError, match='runtime'):
        suite.run_flags(rows.assign(runtime=[0, 9, 3, 5, 6]), tmp_path)


def test_scatter_failure_keeps_cost(tmp_path, monkeypatch):
    """Reject an excess in a perturbed run before computing the spread."""

    def sample(folder, fetch):
        """Return a single excess in the third perturbation."""
        seed = int(folder.name[-1])
        flags = dict(max_abs_residual=0.1 if seed == 3 else 0, max_row_s=420, marks=[])
        return dict(case=3, seed=seed, key='03', sha='a' * 40), dict(flags=flags), track()

    monkeypatch.setattr(suite, 'collect_run', sample)
    assert suite.main(
        [
            'collect',
            '--sha',
            'a' * 40,
            '--case',
            '3',
            '--ledger',
            str(tmp_path),
            '--measure',
            '--scatter',
        ]
    )
    report = json.loads((tmp_path / 'report.json').read_text())['03']
    assert report['state'] == 'FAIL' and 'seed 3' in report['reason']
    assert report['seed_flags']['3']['max_row_s'] == 420
    assert not (tmp_path / '03.csv').exists()


def test_invalid_measurements():
    """Reject unbounded mass tolerances."""
    assert suite.closure(inventory(), read_config_object(CASES[14]))['N_kg_error'] == 0
    for name in ('solver_rtol', 'mass_thresh'):
        for value in (np.inf, True):
            cfg = read_config_object(CASES[14])
            setattr(cfg.outgas, name, value)
            with pytest.raises(ValueError, match='tolerance'):
                suite.closure(inventory(), cfg)


def _cooling_record(case=12, seed=0, end=4.0, frozen=True):
    """Build a common linear cooling path with a hot row after solidification."""
    times = np.array([0.0, 1.0, 2.0, end, end + 1])
    rows = track().assign(
        Time=times,
        T_magma=3500 - 100 * times,
        runtime=100 * times,
        Phi_global=[1.0, 0.8, 0.5, 0.01 if frozen else 0.2, 0.9],
        n_impacts_applied=0.0,
    )
    rows.loc[4, 'T_magma'] = 9999.0
    if not frozen:
        rows.loc[3, 'runtime'] = 86400.0
        rows = rows.iloc[:-1]
    job = dict(
        case=case,
        key=f'{case:02}',
        seed=seed,
        sha='a' * 40,
        config='c',
        tool='t',
        install='i',
        data=None,
    )
    meta = dict(
        code=10 if frozen else 11,
        **INSTALLATION,
        spectrum='abc',
        flags=dict(aragog_version='test'),
        machine=['norma', 'cpu', 1],
        wall_s=9000.0,
        diagnostics={},
        phi_crit=0.01,
    )
    return job, meta, rows


@pytest.mark.parametrize('case', [3, 4, 12, 17])
def test_first_solid_row_limits_the_reference(case, tmp_path):
    """At equality keep the first solid state and exclude a subsequent remelt."""
    runs = {i: _cooling_record(case, i) for i in range(4)}
    snap = suite.snapshot(runs, [1.0, 2.0, 4.0], True)
    assert snap['values']['end_yr'] == pytest.approx(4.0)
    assert snap['values']['T_magma_min'] == pytest.approx(3100.0)
    assert snap['values']['T_magma_max'] == pytest.approx(3500.0)
    assert snap['values']['wall_s'] == pytest.approx(400.0)
    assert snap['values']['remelts'] == 0
    file = tmp_path / 'measured.csv'
    suite.save_csv(file, snap)
    assert suite.load_csv(file) == snap
    with np.load(file.with_suffix('.npz'), allow_pickle=False) as data:
        assert len(data.files) == 4
        for key in data.files:
            assert data[key].shape[0] == 4
            assert np.max(data[key][:, 0]) == pytest.approx(4.0)
    file.with_suffix('.npz').write_bytes(b'changed')
    with pytest.raises(ValueError, match='trajectory'):
        suite.load_csv(file)


def test_compare_every_start_at_the_same_model_age():
    """The shortest reference start sets the age for all three measurements."""
    runs = {i: _cooling_record(seed=i, end=4.0 + i) for i in range(4)}
    runs[2] = _cooling_record(seed=2, end=3.0, frozen=False)
    runs[2][2].loc[3, 'T_magma'] += 7.0
    ref = suite.snapshot(runs, [1.0, 2.0, 4.0], True)
    assert ref['values']['end_yr'] == pytest.approx(3.0)
    assert ref['spread']['T_magma'] == pytest.approx(7.0)
    with pytest.raises(ValueError, match='unstable reference'):
        suite.evaluate({0: _cooling_record()}, ref)
    runs = {i: _cooling_record(seed=i, end=3.0, frozen=False) for i in range(4)}
    runs[2][2].loc[3, 'T_magma'] += 7.0
    ref = suite.snapshot(runs, [], True)
    previous = suite.snapshot({0: _cooling_record(end=2.5, frozen=False)}, [], False)
    current, changes = suite.evaluate({0: _cooling_record(end=6.0)}, ref, previous)
    assert current['values']['end_yr'] == pytest.approx(2.5)
    assert current['values']['T_magma'] == pytest.approx(3250.0)
    assert current['values']['wall_s'] == pytest.approx(250.0)
    assert current['states'] == ['solid'] and previous['states'] == ['24 h']
    corrupt = suite.snapshot({0: _cooling_record(end=4.0, frozen=False)}, [], False)
    corrupt['tracks'][0][-2][suite.TRACK.index('runtime')] = 86400.0
    with pytest.raises(ValueError, match='trajectory'):
        suite.evaluate({0: _cooling_record()}, ref, corrupt)
    with pytest.raises(ValueError, match='incompatible'):
        suite.evaluate({0: _cooling_record()}, ref, previous | dict(code=13))
    assert 'T_magma' not in changes['previous']
    assert 'end_state' in changes['previous'] and 'end_state' in changes['reference']
    with pytest.raises(ValueError, match='incompatible'):
        suite.evaluate({0: _cooling_record()}, ref, previous | dict(code=10))
    bad = _cooling_record()
    bad[2]['Time'] += 10
    with pytest.raises(ValueError, match='overlap'):
        suite.evaluate({0: bad}, ref, previous)


def test_no_interpolation_through_an_impact_or_invalid_melt():
    """Reject missing brackets and corrupt thresholds before publication."""
    runs = {i: _cooling_record(seed=i) for i in range(4)}
    ref = suite.snapshot(runs, [], True)
    other = suite.snapshot({0: _cooling_record(end=3.0)}, [], False)
    bad = _cooling_record()
    bad[2].loc[3:, 'n_impacts_applied'] = 1
    with pytest.raises(ValueError, match='bracket'):
        suite.evaluate({0: bad}, ref, other)
    for phi in [np.nan, np.inf, -0.01, 1.1]:
        bad = _cooling_record()
        bad[2].loc[1, 'Phi_global'] = phi
        with pytest.raises(ValueError, match='melt'):
            suite.snapshot({0: bad}, [], False)
    for phi in (0.0, 1.0, np.nan, True):
        bad = _cooling_record()
        bad[1]['phi_crit'] = phi
        with pytest.raises(ValueError, match='threshold'):
            suite.snapshot({0: bad}, [], False)


def test_short_case_excludes_the_solidification_cap():
    """A short run keeps the prescribed time stop even if it freezes earlier."""
    job, result, rows = _cooling_record(3)
    job.update(short=True, key='03-short')
    snap = suite.snapshot({0: (job, result, rows)}, [1.0, 2.0], False)
    assert snap['values']['end_yr'] == pytest.approx(5.0)
    assert 'tracks' not in snap
    assert snap['values']['remelts'] == 1


def test_adjacent_melt_fractions_and_invalid_measurements():
    """Use the first row below the threshold and reject corrupted measurements."""
    record = _cooling_record()
    _, result, frame = record
    frame.loc[2:3, 'Phi_global'] = [np.nextafter(0.01, 1.0), np.nextafter(0.01, 0.0)]
    assert len(suite.solid_prefix(frame, 0.01)) == 4
    result['diagnostics']['mass'] = np.inf
    with pytest.raises(ValueError, match='measurement'):
        suite.snapshot({0: record}, [], False)
    result['diagnostics'].clear()
    frame.loc[0, 'runtime'] = -1.0
    with pytest.raises(ValueError, match='trajectory'):
        suite.snapshot({0: record}, [], False)


def test_solid_endpoints_do_not_create_partial_crossings():
    """Compare the solidification times separately from the overlapping samples."""
    runs = {i: _cooling_record(seed=i, end=4.0 + i) for i in range(4)}
    ref = suite.snapshot(runs, [], True)
    assert ref['mixed_crossings']
    assert 'first_0.05_yr' not in ref['values']
    for _, _, rows in runs.values():
        rows.loc[2, 'Phi_global'] = 0.04
    ref = suite.snapshot(runs, [], True)
    assert not ref['mixed_crossings']
    assert ref['spread']['solid_yr'] == pytest.approx(3.0)
    assert 'first_0.01_yr' not in ref['values']
    with pytest.raises(ValueError, match='unstable reference'):
        suite.evaluate({0: _cooling_record()}, ref)
    runs = {i: _cooling_record(seed=i, end=4.0 + 0.001 * i) for i in range(4)}
    for _, _, frame in runs.values():
        frame.loc[2, 'Phi_global'] = 0.04
        frame['P_surf'] = frame['F_atm'] = 1.0
    ref = suite.snapshot(runs, [], True)
    assert ref['spread']['solid_yr'] == pytest.approx(0.003)
    later = _cooling_record(end=9.0)
    later[2].loc[2, 'Phi_global'] = 0.04
    current, changes = suite.evaluate({0: later}, ref, ref)
    assert current['values']['end_yr'] == pytest.approx(4.0)
    assert changes['reference']['solid_yr']['review'] == 'owner'
    assert 'crossings' not in changes['reference']


def test_shared_age_diagnostic_scatter_and_trajectory_checks():
    """A large late residual cannot change the comparison at an earlier age."""
    runs = {i: _cooling_record(seed=i) for i in range(4)}
    for seed, (_, meta, frame) in runs.items():
        meta['diagnostics'] = {'solver_residual_J': 100.0}
        frame['peak_solver_residual_J'] = [0.0, 0.0, float(seed), 100.0, 200.0]
    ref = suite.snapshot(runs, [], True)
    short = _cooling_record(end=3.0, frozen=False)
    short[1]['diagnostics'] = {'solver_residual_J': 8.0}
    short[2]['peak_solver_residual_J'] = [0.0, 0.0, 8.0, 0.0]
    sample = suite.snapshot({0: short}, [], False)
    base, trial = suite.aligned(ref, sample)
    assert base['values']['solver_residual_J'] == 0
    assert base['spread']['solver_residual_J'] == pytest.approx(3.0)
    assert trial['values']['solver_residual_J'] == pytest.approx(8.0)
    assert 'solver_residual_J' not in suite.evaluate({0: short}, ref, sample)[1]['reference']
    with pytest.raises(ValueError, match='trajectory'):
        suite.evaluate({0: short}, ref, sample | dict(key='17'))
    with pytest.raises(ValueError, match='trajectory'):
        suite.aligned(ref | dict(tracks=ref['tracks'][:1]))
    with pytest.raises(ValueError, match='solidification'):
        suite.solid_prefix(track().assign(Phi_global=0.0), 0.01)
    part = suite.interval(track().astype(float), 1.5, 2.5)
    np.testing.assert_allclose(part.T_magma, [2975.0, 2725.0])
    with pytest.raises(ValueError, match='bracket'):
        suite.interval(track().assign(n_impacts_applied=[0, 0, 1, 1, 1]), 1.5, 3.0)


def test_case12_accepted_peaks(tmp_path):
    """Compare the low-flux runs across the last complete step of the shorter run."""
    data = pd.read_csv(Path(__file__).with_name('regime_case12.csv'))
    samples = []
    for run in ('longer', 'shorter'):
        rows = (
            data.loc[data.run == run]
            .drop(columns='run')
            .assign(**dict.fromkeys(suite.TOTALS, 0.0))
        )
        job, meta, _ = _cooling_record(case=12)
        meta['diagnostics'] = {
            k.removeprefix('peak_'): rows[k].max() for k in rows if k.startswith('peak_')
        }
        meta['diagnostics']['H_kg_escaped'] = rows.delta_H_kg_escaped.diff().sum()
        path = tmp_path / f'{run}.csv'
        suite.save_csv(path, suite.snapshot({0: (job, meta, rows)}, [], False))
        samples.append(suite.load_csv(path))
    longer, shorter = suite.aligned(*samples)
    values = longer['values']
    assert values['end_yr'] == pytest.approx(802464.7515825882, abs=1e-9)
    assert values['H_kg_error'] == pytest.approx(500558823424, abs=0)
    assert values['C_kg_error'] == pytest.approx(76409372672, abs=0)
    assert values['solver_residual_J'] == pytest.approx(5512720429514136, abs=0)
    assert shorter['values']['solver_residual_J'] == pytest.approx(6197127809979893, abs=0)
    rows = data.loc[data.run == 'longer']
    levels = np.interp(
        [790464.7515825882, values['end_yr']], rows.Time, rows.delta_H_kg_escaped
    )
    assert values['H_kg_escaped'] == pytest.approx(levels[1] - levels[0], abs=0.01)


def test_peak_boundaries():
    """Exclude the initial heat ratio at zero age and retain a later restart row."""

    def sample(times):
        """Supply a residual at the first row and a smaller peak later."""
        job, meta, frame = _cooling_record(frozen=False)
        meta['diagnostics'] = {'E_residual_cons_frac': 0.003}
        frame = frame.assign(Time=times, peak_E_residual_cons_frac=[0.009, 0.003, 0.001, 0.002])
        return suite.snapshot({0: (job, meta, frame)}, [], False)

    full = sample([0, 1, 2, 4])
    restart = sample([1, 2, 3, 4])
    assert full['values']['E_residual_cons_frac'] == pytest.approx(0.003)
    assert restart['values']['E_residual_cons_frac'] == pytest.approx(0.009)
    with pytest.raises(ValueError, match='no accepted'):
        suite.aligned(full, sample([2.1, 2.2, 2.3, 2.4]))


def test_trajectory_diagnostic_columns():
    """Reject missing metadata, inconsistent seeds and two reductions of the same field."""
    runs = {i: _cooling_record(seed=i) for i in range(4)}
    for _, meta, frame in runs.values():
        meta['diagnostics'] = {'mass': 1.0}
        frame['peak_mass'] = 1.0
    ref = suite.snapshot(runs, [], True)
    damaged = ref.copy()
    del damaged['columns']
    with pytest.raises(ValueError, match='trajectory'):
        suite.evaluate({0: runs[0]}, ref, damaged)
    with pytest.raises(ValueError, match='trajectory'):
        suite.aligned(damaged)
    runs[1][2]['delta_mass'] = 1.0
    with pytest.raises(ValueError, match='trajectory'):
        suite.snapshot(runs, [], True)
    del runs[1][2]['peak_mass']
    with pytest.raises(ValueError, match='trajectory'):
        suite.snapshot(runs, [], True)
    for _, _, frame in runs.values():
        frame['peak_mass'] = frame['delta_mass'] = 1.0
    with pytest.raises(ValueError, match='trajectory'):
        suite.snapshot(runs, [], True)


def test_pair_scatter_reference_and_four_seed_extension(tmp_path, monkeypatch, capsys):
    """Keep the pair intact when the extra starts increase the common-age spread."""
    runs = {i: _cooling_record(seed=i, end=3.99 if i == 1 else 4.0) for i in range(4)}
    for seed, (_, sample, frame) in runs.items():
        sample['flags'].update(max_abs_residual=0, marks=[])
        sample['prepare_s'] = 1.0
        frame['P_surf'] = frame['F_atm'] = 1.0
        frame.T_magma += [0, 5, -12, 10][seed]
    seen = []

    def sample_run(folder, fetch):
        """Read only the requested seeds."""
        seen.append(int(folder.name[-1]))
        if folder.parent == weekly:
            frame = runs[0][2]
            return *runs[0][:2], frame.assign(T_magma=frame.T_magma + 9)
        return runs[seen[-1]]

    monkeypatch.setattr(suite, 'collect_run', sample_run)
    weekly = tmp_path / 'week'
    weekly.mkdir()
    collect = ['collect', '--sha', 'a' * 40, '--case', '12', '--ledger']
    args = [*collect, str(tmp_path), '--measure', '--scatter']
    assert not suite.main([*args, '2'])
    assert seen == [0, 1]
    assert capsys.readouterr().out.startswith('12-pair ')
    pair = tmp_path / '12-pair.csv'
    snap = suite.load_csv(pair)
    assert snap['starts'] == len(snap['tracks']) == 2
    assert snap['values']['end_yr'] == pytest.approx(3.99)
    assert snap['spread']['T_magma'] == pytest.approx(5.0)
    report = json.loads((tmp_path / 'report.json').read_text())['12-pair']
    assert set(report['seed_flags']) == {'1'}
    assert report['above_half_percent'] == []
    sources = ['--reference', str(tmp_path), '--previous', str(tmp_path)]
    compare = [*collect, str(weekly), *sources]
    with pytest.raises(SystemExit):
        suite.main([*collect, str(tmp_path), *sources])
    with pytest.raises(FileNotFoundError, match='12-pair.csv'):
        suite.reference_path(weekly, '12')
    assert suite.main(compare)
    first = json.loads((weekly / 'report.json').read_text())['12']
    assert first['state'] == 'REVIEW'
    assert suite.load_csv(weekly / '12.csv')['values']['end_yr'] == pytest.approx(4.0)
    assert first['reference_file'] == str(pair) and first['reference_starts'] == 2
    assert first['previous_file'] == str(pair) and first['previous_starts'] == 2
    assert 'T_magma' in first['changes']['reference']
    runs[1][2].loc[1, 'T_magma'] += 2
    assert suite.main([*args, '4'])
    assert 'different pair' in (tmp_path / 'report.json').read_text()
    runs[1][2].loc[1, 'T_magma'] -= 2
    assert not suite.main(args)
    assert suite.load_csv(pair) == snap
    full = suite.load_csv(tmp_path / '12.csv')
    assert full['starts'] == 4 and full['spread']['T_magma'] == pytest.approx(12)
    assert json.loads((tmp_path / 'report.json').read_text())['12-pair'] == report
    assert not suite.main(compare)
    second = json.loads((weekly / 'report.json').read_text())['12']
    assert second['state'] == 'PASS'
    assert second['reference_file'] == str(tmp_path / '12.csv')
    assert second['reference_starts'] == second['previous_starts'] == 4


def test_pair_scatter_rejects_partial_or_mixed_runs(tmp_path, monkeypatch):
    """One failed seed or a different installation must prevent a reference."""
    runs = {i: _cooling_record(seed=i) for i in range(2)}
    for _, sample, _ in runs.values():
        sample['flags'].update(max_abs_residual=0, marks=[])

    def read_seed(path, fetch):
        """Reject a missing seed directory."""
        seed = int(path.name[-1])
        if seed not in runs:
            raise FileNotFoundError(path)
        return runs[seed]

    monkeypatch.setattr(suite, 'collect_run', read_seed)
    args = [
        'collect',
        '--sha',
        'a' * 40,
        '--case',
        '12',
        '--ledger',
        str(tmp_path),
        '--measure',
        '--scatter',
    ]
    with pytest.raises(SystemExit):
        suite.main([*args, '3'])
    missing = runs.pop(1)
    assert suite.main([*args, '2'])
    failure = json.loads((tmp_path / 'report.json').read_text())['12-pair']
    assert failure['state'] == 'FAIL' and '12-s1' in failure['reason']
    (tmp_path / '12-pair.csv').touch()
    assert suite.main(
        [
            'collect',
            '--sha',
            'a' * 40,
            '--case',
            '12',
            '--ledger',
            str(tmp_path),
            '--reference',
            str(tmp_path / 'refs'),
            '--previous',
            str(tmp_path / 'prev'),
        ]
    )
    assert 'pair in the weekly ledger' in (tmp_path / 'report.json').read_text()
    (tmp_path / '12-pair.csv').unlink()
    runs[1] = missing
    runs[1][0]['install'] = 'different'
    assert suite.main([*args, '2'])
    assert 'mixed scatter' in (tmp_path / 'report.json').read_text()
    runs[1][1]['flags']['max_abs_residual'] = 0.1
    assert suite.main([*args, '2'])
    assert 'seed 1 energy residual' in (tmp_path / 'report.json').read_text()
    assert not list(tmp_path.glob('*.csv'))


@pytest.mark.parametrize('delta, expected', [(10, []), (-10.01, ['T_magma@1.0'])])
def test_pair_scatter_at_half_percent(delta, expected):
    """Only equal-age samples strictly outside the relative band need extra starts."""
    values = {'T_magma@1.0': 2000, 'wall_s': 10, 'Phi_global@1.0': 0}
    spread = {'T_magma@1.0': abs(delta), 'wall_s': 30, 'Phi_global@1.0': 0}
    assert suite.above_half_percent(dict(values=values, spread=spread)) == expected
    spread['Phi_global@1.0'] = 0.005
    assert suite.above_half_percent(dict(values=values, spread=spread)) == expected
    spread['Phi_global@1.0'] = 0.0051
    assert 'Phi_global@1.0' in suite.above_half_percent(dict(values=values, spread=spread))


def test_interrupted_measurement(tmp_path, monkeypatch):
    """A failed CSV write must leave the path free for a repeat measurement."""
    path = tmp_path / '12.csv'
    sample = suite.snapshot({0: _cooling_record()}, [], False)

    def full(*_):
        """Simulate a full disk after the trajectory write."""
        raise OSError('disk full')

    with monkeypatch.context() as context:
        context.setattr(suite.csv, 'writer', full)
        with pytest.raises(OSError, match='disk full'):
            suite.save_csv(path, sample)
    assert not path.exists()
    assert not path.with_suffix('.npz').exists()
    suite.save_csv(path, sample)
    assert suite.load_csv(path) == sample


@pytest.fixture
def worker(tmp_path, monkeypatch):
    """Use a temporary worker directory without Linux CPU controls."""
    monkeypatch.chdir(tmp_path)
    for name in ('RAD_DIR', 'FWL_DATA'):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.setattr(suite.os, 'sched_getaffinity', lambda _: {1}, raising=False)
    monkeypatch.setattr(suite.os, 'sched_setaffinity', lambda *_: None, raising=False)
    monkeypatch.setattr(suite, 'provenance', lambda *_: ['norma', 'cpu', 1])


def test_target_defaults(tmp_path, monkeypatch, worker):
    """Use the target checkout for the control and keep the case stop and spectrum."""
    monkeypatch.setenv('SLURM_JOB_ID', '123')
    monkeypatch.setenv('PROTEUS_DIR', str(tmp_path))
    path = tmp_path / 'case.toml'
    options = tomllib.loads((_ROOT / 'input/all_options.toml').read_text())
    options['atmos_clim'].update(spectral_group='Dayspring', spectral_bands='48')
    options['star']['mors']['tracks'] = 'baraffe'
    (tmp_path / 'input').mkdir()
    (tmp_path / 'input/all_options.toml').write_text(suite.toml.dumps(options))
    source = CASES[0].read_text()
    assert source.count('mass_tot = 1.0\n') == 1
    path.write_text(source.replace('mass_tot = 1.0\n', 'mass_tot = 7.0\n'))
    job = dict(
        case=0,
        host='habrok',
        seed=0,
        config=suite.digest(path),
        method='maximum',
        hysteresis=3,
        data=None,
        restart=0,
    )
    suite.write(tmp_path / 'job.json', job)

    def observe(config, name, limit, resume):
        """Stop after the actual input reaches the model boundary."""
        assert config['planet'] == options['planet']
        assert config['params']['stop'] == tomllib.loads(source)['params']['stop']
        assert config['atmos_clim']['spectral_bands'] == '64'
        assert config['atmos_clim']['spectral_group'] == 'Proudspire'
        assert config['params']['dt']['method'] == 'maximum'
        assert config['params']['dt']['hysteresis_iters'] == 3
        assert name == 'planet' and limit == 12 and not resume
        raise RuntimeError('input checked')

    seen = []
    monkeypatch.setattr(suite, 'provenance', lambda _, cfg: seen.append(cfg))
    monkeypatch.setattr(suite, 'leg', observe)
    with pytest.raises(RuntimeError, match='input checked'):
        suite.execute()
    assert seen[0].star.mors.tracks == 'baraffe'
    assert seen[0].atmos_clim.spectral_group == 'Proudspire'
    assert seen[0].planet.mass_tot == options['planet']['mass_tot']
    assert suite.digest(path) == job['config']


@pytest.mark.parametrize('impacts', [[9], [5], [9, 10]])
def test_impact_replay(tmp_path, monkeypatch, worker, impacts):
    """The row before landing can still be above the melt threshold."""
    path = tmp_path / 'case.toml'
    path.write_bytes(CASES[21].read_bytes())
    (tmp_path / 'impact.csv').write_bytes((suite.INPUT / 'impact.csv').read_bytes())
    ad = tmp_path / 'job.ad'
    ad.write_text('ProcId = 0\nClusterId = 123\n')
    monkeypatch.setenv('_CONDOR_JOB_AD', str(ad))
    job = dict(
        case=21,
        host='norma2',
        impact=suite.digest(tmp_path / 'impact.csv'),
        seed=0,
        config=suite.digest(path),
        method=None,
        data=None,
        restart=0,
    )
    suite.write(tmp_path / 'job.json', job)
    suite.write(tmp_path / 'manifest.json', {})
    (tmp_path / 'planet/data').mkdir(parents=True)
    (tmp_path / 'planet/data/-1.sflux').touch()
    monkeypatch.setattr(suite, 'inspect_run', lambda *_: ({}, {}, None))
    observed = []

    def replay(config, name, limit=None, resume=False, **kwargs):
        """Locate the control crossing at year 9 and apply the impact there."""
        times = np.arange(10 if name == 'control' else limit + 1)
        frame = pd.DataFrame(
            dict(Time=times, Phi_global=np.maximum(0, (14 - times) / 14), f_remelt=0.0)
        )
        for column in suite.TRACK:
            if column not in frame:
                frame[column] = 0.0
        if name == 'control':
            return frame, 10
        if impacts == [5]:
            frame.loc[5, 'f_remelt'] = 0.3
        if resume:
            age = pd.read_csv(config['accretion']['timeline']['timeline_path']).time.iloc[0]
            assert age == pytest.approx(9)
            assert frame.Phi_global[8] > 0.4 > frame.Phi_global[9]
            frame.loc[impacts, 'f_remelt'] = 0.3
            frame.loc[9, 'Phi_global'] = 0.6
            observed.append(age)
        return frame, 12

    monkeypatch.setattr(suite, 'leg', replay)
    outcome = _outcome(suite.execute)
    assert observed == [9]
    if impacts != [9]:
        assert 'expected one impact' in outcome
        return
    assert outcome == 'accepted'
    result = json.loads(Path('result.json').read_text())
    assert result['offset'] == 5 and result['scheduler_id'] == '123'
    ad.write_text('ProcId = 0\n')
    assert 'scheduler' in _outcome(suite.scheduler_id, 'norma2')
    ad.write_text('ClusterId = 123\n')
    (tmp_path / 'impact.csv').write_text('changed')
    assert 'impact file changed' in _outcome(suite.execute)


@pytest.mark.parametrize(
    ('step', 'reason'),
    [(0, 'outside'), (2, 'outside'), (3, 'accepted'), (5, 'accepted'), (14, 'accepted')],
)
def test_event_replay(tmp_path, monkeypatch, worker, step, reason):
    """The event of the replay falls in the 12 steps after the restart at step 2."""
    monkeypatch.setenv('SLURM_JOB_ID', '123')
    monkeypatch.setenv('PROTEUS_DIR', str(tmp_path))
    path = tmp_path / 'case.toml'
    path.write_bytes(CASES[20].read_bytes())
    job = dict(case=20, host='habrok', seed=0, method=None, data=None, restart=0)
    suite.write(tmp_path / 'job.json', job | dict(config=suite.digest(path)))
    suite.write(tmp_path / 'manifest.json', {})
    (tmp_path / 'planet/data').mkdir(parents=True)
    (tmp_path / 'planet/data/-1.sflux').touch()
    monkeypatch.setattr(suite, 'inspect_run', lambda *_: ({}, {}, None))

    def replay(config, name, limit=14, **kwargs):
        """Reach the evection zone at step 6 of the control and at `step` of the replay."""
        times = np.arange(limit + 1)
        event = 6 if name == 'control' else step
        frame = pd.DataFrame(0.0, index=times, columns=suite.TRACK)
        return frame.assign(Time=times, evection_zone=times >= event), (
            13 if name == 'control' else 12
        )

    monkeypatch.setattr(suite, 'leg', replay)
    assert reason in _outcome(suite.execute)
    assert Path('result.json').exists() == (reason == 'accepted')
    if reason == 'accepted':
        assert json.loads(Path('result.json').read_text())['offset'] == 2


@pytest.mark.parametrize('case', [20, 21])
def test_event_leg(tmp_path, monkeypatch, case):
    """Apply the event checks at the boundary of the model call."""
    from types import SimpleNamespace

    import proteus
    import proteus.atmos_clim as climate
    from proteus.accretion import wrapper
    from proteus.utils import coupler

    monkeypatch.chdir(tmp_path)
    target = tmp_path / 'planet'
    model = SimpleNamespace(
        config=read_config_object(CASES[case]),
        directories={'output': str(target)},
        init_directories=target.mkdir,
        hf_row={'Phi_global': 0.5},
    )
    monkeypatch.setattr(climate, 'agni', SimpleNamespace(), raising=False)
    monkeypatch.setattr(proteus, 'Proteus', lambda **kw: model)
    monkeypatch.setattr(wrapper, 'apply_impact', lambda *_: None)

    def advance(model, *args):
        """Stand in for an accepted model step with the requested event."""
        if case == 21:
            wrapper.apply_impact(model, 1)
        (target / 'status').write_text('13')

    monkeypatch.setattr(suite, 'run_leg', advance)
    monkeypatch.setattr(
        coupler, 'read_helpfile_table', lambda _: pd.DataFrame({'Time': [0.0, 1.0]})
    )
    monkeypatch.setattr(
        suite, 'evection_rows', lambda rows, folder: rows.assign(evection_zone=[0, 1])
    )
    cfg = tomllib.loads(CASES[case].read_text())
    if case == 21:
        with pytest.raises(ValueError, match='partial solidification'):
            suite.leg(cfg, 'planet')
        assert (tmp_path / 'planet.toml').is_file()
    else:
        rows, code = suite.leg(cfg, 'planet')
        assert code == 13
        assert rows.evection_zone.tolist() == [0, 1]


def _outcome(function, *args, **kwargs):
    """Distinguish acceptance from a specific rejection at the tool boundary."""
    try:
        function(*args, **kwargs)
    except (ValueError, OSError, SystemExit) as exc:
        return str(exc)
    return 'accepted'


@pytest.mark.parametrize(
    ('field', 'value', 'reason'),
    [
        ('solver_residual_J', 1e-10, 'inconsistent solver_residual_J'),
        ('E_state_cons_J', 0, 'missing Aragog heat ledger'),
        ('E_residual_cons_J', 2, 'inconsistent energy residual'),
    ],
)
def test_one_bad_energy_row(field, value, reason):
    """A single bad row must fail even when the last row closes."""
    cfg = read_config_object(CASES[3])
    frame = inventory()
    assert suite.closure(frame, cfg)['solver_residual_J'] == 0
    frame.loc[2, field] = value
    assert _outcome(suite.closure, frame, cfg) == reason


def test_energy_cancellation_and_initial_row():
    """Large signed increments can cancel to a small residual in J."""
    cfg = read_config_object(CASES[3])
    frame = inventory().assign(
        step_solver_residual_J=[0, 1e12, -1e12, 0, 0],
        solver_residual_J=[0, 1e12, 0.001, 0.001, 0.001],
        E_residual_cons_frac=[1, 0, 0, 0, 0],
    )
    assert _outcome(suite.closure, frame, cfg) == 'accepted'
    assert suite.closure(frame, cfg)['E_residual_cons_frac'] == 0
    object.__setattr__(cfg.outgas, 'solver_rtol', 0)
    assert _outcome(suite.closure, frame, cfg) == 'invalid element mass tolerance'


def test_sample_verdict():
    """Reject an energy residual between one and two percent."""
    for peak in [0.015, np.nan, -1.0]:
        flags = dict(max_abs_residual=peak)
        assert 'energy residual' in _outcome(suite.check_sample, dict(flags=flags), 0)
    assert (
        _outcome(suite.check_sample, dict(flags=dict(max_abs_residual=0.01)), 0) == 'accepted'
    )


@pytest.mark.parametrize(
    ('case', 'code', 'change', 'expected'),
    [
        (1, 14, dict(F_tidal=95), 'predicate'),
        (1, 14, dict(Time=[0, 1]), 'predicate'),
        (9, 15, dict(P_surf=[1, 0.1]), 'predicate'),
        (9, 15, dict(esc_kg_cumulative=0), 'predicate'),
        (9, 15, {}, 'accepted'),
        (2, 10, {}, 'accepted'),
        (3, 13, {}, 'accepted'),
    ],
)
def test_stop_boundaries(case, code, change, expected):
    """Check equality at the stop and reject an unearned balance or loss."""
    stop = read_config_object(CASES[case]).params.stop
    rows = (
        track()
        .tail(2)
        .assign(
            Time=[1, stop.time.maximum],
            F_atm=100.0,
            F_tidal=100.0,
            F_radio=0.0,
            atm_fluxes_carried=0,
            atm_converged=1,
            esc_kg_cumulative=1.0,
            Phi_global=stop.solid.phi_crit,
        )
    )
    assert expected in _outcome(
        suite.check_end, rows.assign(**change), case, code, stop, short=code == 13
    )
    if expected != 'accepted':
        assert _outcome(suite.check_end, rows, case, code, stop) == 'accepted'


@pytest.mark.parametrize('case', [10, 11, 15, 18, 20, 21])
def test_late_case_requires_preparation(tmp_path, case):
    """A case around a late event starts with a search for that event."""
    args = ['submit', '--ref', 'HEAD', '--host', 'habrok', '--case', str(case)]
    assert case in suite.EVENTS
    assert '--prepare' in _outcome(suite.main, [*args, '--ledger', str(tmp_path / 'week01')])
    assert not list(tmp_path.iterdir())


def test_first_threshold_and_exclusive_sidecar(tmp_path):
    """Reject late solidification and preserve the original trajectory file."""
    rows = track().assign(runtime=1.0, Phi_global=[1, 0.8, 0.5, 0.01, 0.009])
    assert 'predicate' in _outcome(suite.check_cooling_end, rows, 10, 0.01)
    sample = suite.snapshot({0: _cooling_record()}, [], False)
    sidecar = tmp_path / '12.npz'
    sidecar.write_bytes(b'original')
    assert _outcome(suite.save_csv, tmp_path / '12.csv', sample) != 'accepted'
    assert sidecar.read_bytes() == b'original'


@pytest.mark.parametrize(
    ('fault', 'reason'),
    [
        ('job', 'identity'),
        ('machine', 'identity'),
        ('digest', 'checksum'),
        ('scheduler', 'scheduler'),
        ('impact', 'impact file changed'),
        ('empty', 'empty installation'),
        ('status', 'wrong termination'),
        ('short', 'accepted'),
        ('clock', 'job exited'),
    ],
)
def test_fetched_verdict(tmp_path, fault, reason):
    """Change one part of a retrieved job while keeping the other checks valid."""
    job = dict(case=9, restart=2, short=fault == 'short')
    if fault == 'impact':
        job.update(case=21, impact=suite.digest(suite.INPUT / 'impact.csv'))
        (tmp_path / 'impact.csv').write_text('changed')
    suite.write(tmp_path / 'job.json', job)
    suite.write(tmp_path / 'scheduler.json', dict(id='123'))
    (tmp_path / 'exit_code').write_text(
        str(suite.RESTART_CLOCK_EXIT if fault == 'clock' else 0)
    )
    manifest = dict(job=job, machine=['cpu'], **INSTALLATION)
    if fault == 'job':
        manifest['job'] = job | dict(case=1)
    if fault == 'machine':
        manifest['machine'] = ['other']
    if fault == 'empty':
        manifest['tables'] = {}
    suite.write(tmp_path / 'manifest.json', manifest)
    track().to_csv(tmp_path / 'rows.csv.gz', index=False)
    result = dict(
        machine=['cpu'],
        scheduler_id='124' if fault == 'scheduler' else '123',
        code=13 if fault in ('short', 'status') else 15,
        rows=suite.digest(tmp_path / 'rows.csv.gz'),
        manifest=suite.digest(tmp_path / 'manifest.json'),
    )
    if fault == 'digest':
        result['manifest'] = 'wrong'
    suite.write(tmp_path / 'result.json', result)
    assert reason in _outcome(suite.collect_run, tmp_path, False)
    assert not (tmp_path / 'report.json').exists()


@pytest.mark.parametrize(('limit', 'code'), [(3, 12), (4, 13)])
def test_leg_stop_contract(tmp_path, monkeypatch, limit, code):
    """Reject extra steps or an unexpected status after the requested steps."""
    from types import SimpleNamespace

    import proteus
    import proteus.atmos_clim as climate
    from proteus.utils import coupler

    monkeypatch.chdir(tmp_path)
    target = tmp_path / 'planet'
    model = SimpleNamespace(
        config=read_config_object(CASES[5]),
        directories={'output': str(target)},
        init_directories=target.mkdir,
    )
    monkeypatch.setattr(climate, 'agni', SimpleNamespace(), raising=False)
    monkeypatch.setattr(proteus, 'Proteus', lambda **kw: model)
    monkeypatch.setattr(suite, 'run_leg', lambda *_: (target / 'status').write_text(str(code)))
    monkeypatch.setattr(coupler, 'read_helpfile_table', lambda _: track())
    cfg = tomllib.loads(CASES[5].read_text())
    assert 'expected' in _outcome(suite.leg, cfg, 'planet', limit)
    assert (target / 'status').read_text() == str(code)


@pytest.mark.parametrize('bad_sha', [True, False])
def test_report_rejects_malformed_values(tmp_path, monkeypatch, bad_sha):
    """Reject matching malformed commits and non-finite result fields."""
    import yaml

    monkeypatch.chdir(tmp_path)
    jobs = yaml.load(
        (_ROOT / '.github/workflows/regime-set.yml').read_text(), Loader=yaml.BaseLoader
    )['jobs']
    monkeypatch.setenv('GITHUB_SHA', 'bad' if bad_sha else 'a' * 40)
    monkeypatch.setenv('GITHUB_RUN_ID', '42')
    monkeypatch.setenv('GITHUB_EVENT_PATH', 'event.json')
    monkeypatch.setenv('GITHUB_STEP_SUMMARY', 'summary')
    exec(jobs['request']['steps'][0]['run'], {})
    request = json.loads(Path('request.json').read_text())
    cases = {
        key: dict(verdict='pass')
        for group in ('github', 'norma', 'known_failures', 'variants')
        for key in request[group]
    }
    if not bad_sha:
        cases['01']['wall_s'] = float('nan')
    reply = dict(sha=request['sha'], run_id='42', cases=cases)
    Path('event.json').write_text(json.dumps(dict(client_payload=reply)))
    assert _outcome(exec, jobs['report']['steps'][1]['run'], {}) != 'accepted'
    assert not Path('results.json').exists()


def test_metric_decisions():
    """Distinguish cost changes from primary crossings and missing fields."""
    ref = dict(wall_s=10, first_yr=100)
    spread = dict.fromkeys(ref, 0)
    assert suite.compare(dict(wall_s=15, first_yr=102), ref, spread) == {
        'first_yr': dict(delta=2, percent=2, review='owner')
    }
    assert 'missing metric' in _outcome(suite.compare, ref | dict(extra=1), ref, spread)
    assert 'invalid metric' in _outcome(suite.compare, ref, ref, spread | dict(wall_s=-1))


def _starts(case):
    """Return two measured starts with matching installation records."""
    records = {i: _cooling_record(case=case, seed=i) for i in range(2)}
    for seed, (job, result, frame) in records.items():
        result.update(prepare_s=1.0)
        result['flags'].update(max_abs_residual=0.0, marks=[])
        if case == 1:
            result['code'] = 14
            records[seed] = job, result, track()
    return records


@pytest.mark.parametrize(
    'fault',
    ['ages', 'config', 'machine', 'code'],
)
def test_scalar_comparators(fault):
    """Keep the reference scatter when the previous batch has no spread."""
    records = _starts(1)
    records[1][2]['T_magma'] += 8
    ref = suite.snapshot(records, [1.0, 2.0, 3.0], True)
    prior = suite.snapshot(records, ref['ages'], False)
    records[0][2]['T_magma'] += 5
    assert suite.evaluate(records, ref, prior)[1] == dict(reference={}, previous={})
    assert 'incompatible' in _outcome(suite.evaluate, records, ref, prior | {fault: None})


@pytest.mark.parametrize(
    ('fault', 'expected'),
    [
        ('crossing', 'REVIEW'),
        ('balance', 'FAIL'),
        ('state', 'REVIEW'),
        ('seed', 'FAIL'),
        ('ledger', 'FAIL'),
    ],
)
def test_measurement_verdict(tmp_path, monkeypatch, fault, expected):
    """Separate an incompatible scalar pair from different cooling endpoints."""
    case = 1 if fault == 'balance' else 12
    records = _starts(case)
    if fault == 'crossing':
        records[1][2]['Phi_global'] = [0.8, 0.8, 0.5, 0.01, 0.9]
    elif fault == 'balance':
        records[0][2].loc[4, 'Phi_global'] = 0.09
    elif fault == 'state':
        job, result, rows = _cooling_record(seed=1, frozen=False)
        result.update(flags=records[1][1]['flags'], prepare_s=1.0)
        records[1] = job, result, rows
    elif fault == 'seed':
        records[1][0]['seed'] = 0
    monkeypatch.setattr(
        suite, 'collect_run', lambda folder, fetch: records[int(folder.name[-1])]
    )
    args = ['collect', '--sha', 'a' * 40, '--case', str(case), '--ledger', str(tmp_path)]
    args += ['--measure', '--scatter', '2']
    if fault == 'ledger':
        assert not suite.main(args)
        records[0][2]['T_magma'] += 10
    assert suite.main(args)
    row = json.loads((tmp_path / 'report.json').read_text())[f'{case:02}-pair']
    assert row['state'] == expected
    if fault == 'state':
        assert 'end_state' in row['changes']['starts']
    if fault == 'crossing':
        assert 'crossings' in row['changes']['starts']
    if fault == 'ledger':
        assert row['end_states'] == ['solid', 'solid']


def test_cooling_verdicts():
    """Separate a missing solidification age from different melt crossings."""
    records = _starts(12)
    ref = suite.snapshot(records, [], True)
    hot = _cooling_record(frozen=False)
    hot[2].loc[3, 'Phi_global'] = 0.03
    prior = suite.snapshot({0: hot}, [], False)
    changes = suite.evaluate(records, ref, prior)[1]['previous']
    assert 'end_state' in changes and 'crossings' not in changes
    prior['tracks'][0][0][suite.TRACK.index('Phi_global')] = 0.8
    assert 'crossings' in suite.evaluate(records, ref, prior)[1]['previous']
    prior['tracks'][0][-1][suite.TRACK.index('runtime')] = 400.0
    assert 'incompatible' in _outcome(suite.evaluate, records, ref, prior)


def test_shorter_previous_interval(tmp_path, monkeypatch):
    """A shorter overlap can exclude a melt crossing from only one reference start."""
    refs, previous = tmp_path / 'refs', tmp_path / 'previous'
    refs.mkdir()
    previous.mkdir()
    starts = _starts(12)
    for seed, (job, result, _) in list(starts.items()):
        frame = _cooling_record(frozen=False)[2].assign(P_surf=1.0, F_atm=1.0)
        frame.loc[2, 'Phi_global'] = 0.4001 if seed else 0.3999
        starts[seed] = job, result | {'code': 11}, frame
    ref = suite.snapshot(starts, [], True)
    assert not ref['mixed_crossings']
    job, result, frame = starts[0]
    shortened = suite.interval(frame, 0, 2.0005)
    elapsed = shortened.runtime.iloc[-1]
    shortened.loc[3, 'runtime'] = suite.LIMIT
    prior = job, result, shortened
    suite.save_csv(refs / '12.csv', ref)
    suite.save_csv(previous / '12.csv', suite.snapshot({0: prior}, [], False))
    monkeypatch.setattr(suite, 'collect_run', lambda *_: starts[0])
    args = ['collect', '--sha', 'a' * 40, '--ledger', str(tmp_path), '--case', '12']
    args += ['--reference', str(refs), '--previous', str(previous)]
    assert suite.main(args)
    row = json.loads((tmp_path / 'report.json').read_text())['12']
    assert row['changes']['reference'] == {}
    assert row['state'] == 'REVIEW' and 'crossings' in row['changes']['previous']
    assert row['comparison_end_yr'] == pytest.approx(4.0)
    assert row['previous_end_yr'] == pytest.approx(2.0005)
    assert row['previous_wall_s'] == pytest.approx(elapsed)


def test_publish_each_case(tmp_path, monkeypatch):
    """Keep other case entries and finish a verdict before the next fetch."""
    refs = tmp_path / 'refs'
    refs.mkdir()
    records = _starts(1)
    suite.save_csv(refs / '01.csv', suite.snapshot(records, [1.0, 2.0, 3.0], True))
    report = tmp_path / 'report.json'

    def fetch(folder, *_):
        """Interleave a report update with a fetch, then interrupt the next fetch."""
        if folder.name.startswith('01'):
            suite.write(report, {'03': dict(state='FAIL')})
            return records[0]
        raise KeyboardInterrupt

    monkeypatch.setattr(suite, 'collect_run', fetch)
    args = ['collect', '--sha', 'a' * 40, '--ledger', str(tmp_path), '--case', '1', '2']
    args += ['--reference', str(refs), '--previous', str(refs)]
    with pytest.raises(KeyboardInterrupt):
        suite.main(args)
    saved = json.loads(report.read_text())
    assert saved['01']['state'] == 'PASS'
    assert saved['03']['state'] == 'FAIL'


@pytest.mark.parametrize(
    ('fault', 'cause'),
    [
        ('absent', 'missing'),
        ('empty', 'metadata'),
        ('cut', 'incomplete measurements'),
        ('partial', 'incomplete CSV row'),
        ('huge', 'field larger'),
        ('deep', 'recursion'),
        ('bad', 'decode'),
        ('machine', 'incompatible'),
        ('ages', 'incompatible'),
        ('code', 'incompatible'),
        ('config', 'incompatible'),
        ('directory', 'directory'),
        ('reference', 'field larger'),
        ('empty_reference', 'metadata'),
        ('starts', 'number of starts'),
        ('nan', 'invalid measurement'),
        ('spread', 'invalid measurement'),
        ('overflow', 'non-finite'),
        ('archive', 'badzipfile'),
        ('index', 'indexerror'),
        ('eof', 'eoferror'),
        ('limit', 'overflowerror'),
        ('intact', None),
    ],
)
def test_previous_batch(tmp_path, monkeypatch, fault, cause):
    """Publish the current result before consulting a separate previous ledger."""
    ledger, refs, prev = [tmp_path / p for p in ('week', 'refs', 'previous')]
    for path in (ledger, refs, prev):
        path.mkdir()
    records = _starts(1)
    sample = suite.snapshot(records, [1.0, 2.0, 3.0], True)
    ref = refs / '01.csv'
    suite.save_csv(ref, sample)
    path = prev / '01.csv'
    huge = b'"' + b'a' * 200000 + b'\n'
    content = {
        'empty': b'',
        'cut': b''.join(ref.read_bytes().splitlines(keepends=True)[:-1]),
        'partial': ref.read_bytes()[:-3],
        'huge': huge,
        'bad': b'\xff',
        'deep': b'meta,' + b'[' * 50000 + b'\n',
        'reference': huge,
        'empty_reference': b'',
    }
    if fault in content:
        (ref if fault.endswith('reference') else path).write_bytes(content[fault])
    elif fault == 'directory':
        path.mkdir()
    elif fault != 'absent':
        if fault in ('nan', 'overflow'):
            sample['values']['P_surf'] = float('nan') if fault == 'nan' else 1e-320
        elif fault == 'spread':
            sample['spread']['P_surf'] = -1
        elif fault != 'intact':
            sample[fault] = None
        suite.save_csv(path, sample)
    errors = dict(archive=suite.BadZipFile, index=IndexError, eof=EOFError, limit=OverflowError)
    if fault in errors:
        load = suite.load_csv

        def unreadable(file):
            """Simulate a reader error confined to the previous batch."""
            if file == path.resolve():
                raise errors[fault]
            return load(file)

        monkeypatch.setattr(suite, 'load_csv', unreadable)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(suite, 'collect_run', lambda *_: records[0])
    args = ['collect', '--sha', 'a' * 40, '--case', '1', '--ledger', str(ledger)]
    args += ['--reference', str(refs), '--previous', prev.name]
    assert _outcome(suite.main, [*args[:-1], str(ledger)]) == '2'
    original = suite.reference_path
    visits = []

    def lookup(folder, key):
        """Read the on-disk verdict at the first access to the previous batch."""
        if folder.resolve() == prev.resolve():
            visits.append(key)
            saved = json.loads((ledger / 'report.json').read_text())['01']
            assert saved['changes'] == {'reference': {}}
            assert saved['state'] == 'REVIEW' and 'pending' in saved['reason']
            assert (ledger / '01.csv').is_file()
        return original(folder, key)

    monkeypatch.setattr(suite, 'reference_path', lookup)
    assert suite.main(args) == (fault != 'intact')
    row = json.loads((ledger / 'report.json').read_text())['01']
    if fault.endswith('reference'):
        assert row['state'] == 'FAIL' and not visits
        filename, reason = row['reason'].split(': ', 1)
        assert filename == str(ref.resolve()) and cause in reason
    elif fault == 'intact':
        assert row['state'] == 'PASS' and visits == ['01']
        assert row['previous_file'] == str(path.resolve())
    else:
        assert row['state'] == 'REVIEW'
        if fault == 'absent':
            assert row['reason'].startswith('missing ')
        else:
            assert cause.lower() in row['reason'].split(': ', 1)[1].lower()
        assert str(path.resolve()) in row['reason']
        assert row['changes'] == {'reference': {}}
        assert visits == ['01']


@pytest.mark.parametrize(
    'fault',
    [
        'control',
        'temperature',
        'mass',
        'energy',
        'commit',
        'interrupt',
        'atmosphere',
        'cut',
        'elements',
        'restart',
    ],
)
def test_weekly_verdict(tmp_path, monkeypatch, fault):
    """Run the same comparison with one bad measurement or fetch at a time."""
    refs = tmp_path / 'refs'
    refs.mkdir()
    records = _starts(1)
    job, meta, frame = records[0]
    for _, sample, _ in records.values():
        sample['diagnostics']['restart_T_magma'] = 0.0
    base = suite.snapshot(records, [1.0, 2.0, 3.0], True)
    suite.save_csv(refs / '01.csv', base)
    report = tmp_path / 'report.json'
    suite.write(report, {'01': {'state': 'PASS'}, '02': {'state': 'PASS'}})
    args = ['collect', '--sha', job['sha'], '--ledger', str(tmp_path), '--local']
    args += ['--reference', str(refs), '--previous', str(refs), '--case', '1']
    if fault == 'temperature':
        frame['T_magma'] *= 1.05
    elif fault == 'mass':
        frame.loc[4, 'M_planet'] *= 5
    elif fault == 'elements':
        frame.loc[4, 'O_kg_total'] *= 5
    elif fault == 'energy':
        rows = inventory().assign(
            runtime=np.arange(5),
            step_dE_F_int_J=-100.0,
            dE_predicted_cons_J=-96 * np.arange(5),
            E_residual_cons_J=101 * np.arange(5),
            atm_converged=1,
        )
        meta['flags'].update(suite.run_flags(rows, tmp_path))
        assert rows.E_residual_cons_J.iloc[-1] == 404
    elif fault == 'commit':
        job['sha'] = 'b' * 40
    elif fault == 'interrupt':
        args.append('2')
    elif fault == 'atmosphere':
        rows = inventory().assign(
            runtime=np.arange(5),
            atm_converged=[1, 1, -1, -1, 1],
        )
        meta['flags'].update(suite.run_flags(rows, tmp_path))
    elif fault == 'cut':
        path = refs / '01.csv'
        path.write_bytes(path.read_bytes()[:-3])
    elif fault == 'restart':
        meta['diagnostics']['restart_T_magma'] = 300.0

    def fetch(*_):
        """Interrupt before the first result arrives."""
        if fault == 'interrupt':
            raise KeyboardInterrupt
        return records[0]

    monkeypatch.setattr(suite, 'collect_run', fetch)
    if fault == 'interrupt':
        with pytest.raises(KeyboardInterrupt):
            suite.main(args)
        assert all(r['state'] != 'PASS' for r in json.loads(report.read_text()).values())
        return
    failed = suite.main(args)
    row = json.loads(report.read_text())['01']
    expected = (
        'PASS'
        if fault == 'control'
        else 'FAIL'
        if fault in ('commit', 'cut', 'energy')
        else 'REVIEW'
    )
    assert row['state'] == expected
    assert failed == (fault != 'control')


@pytest.mark.parametrize('count', [2, 4])
@pytest.mark.parametrize('fault', ['temperature', 'restart', 'melt', 'atmosphere'])
def test_unstable_reference(tmp_path, monkeypatch, count, fault):
    """Refuse a bad pair or quartet even if the weekly start matches the plain start."""
    runs = {i: _starts(1)[0] for i in range(count)}
    for seed, (job, meta, frame) in runs.items():
        job['seed'] = seed
        meta['diagnostics']['restart_T_magma'] = 300.0 if fault == 'restart' else 0.0
    if fault == 'temperature':
        frame['T_magma'] += 1000
    if fault == 'melt':
        frame.loc[4, 'Phi_global'] = 0.006
    if fault == 'atmosphere':
        meta['flags']['marks'] = ['atm_unconverged', 'atm_repeated']
    monkeypatch.setattr(suite, 'collect_run', lambda folder, _: runs[int(folder.name[-1])])
    args = ['collect', '--sha', job['sha'], '--ledger', str(tmp_path), '--local']
    args += ['--case', '1', '--measure', '--scatter', str(count)]
    failed = suite.main(args)
    row = next(iter(json.loads((tmp_path / 'report.json').read_text()).values()))
    assert row['state'] == 'REVIEW' and failed
    snap = suite.load_csv(suite.reference_path(tmp_path, '01'))
    assert 'unstable reference' in _outcome(suite.evaluate, runs, snap)


@pytest.mark.parametrize(
    'field,base,floor',
    [
        ('T_magma@2', 2000.0, 0.1),
        ('Phi_global', 0.4, 1e-4),
        ('R_int', 6e6, 600.0),
        ('P_surf_min', 0.01, 1e-6),
        ('M_planet', 1e24, 1e20),
        ('H_kg_total', 1e10, 1e6),
    ],
)
def test_roundoff_floor(field, base, floor):
    """Separate numerical noise from a physical change with identical reference starts."""

    def changes(delta):
        """Compare a single positive shift."""
        return suite.compare({field: base + delta}, {field: base}, {field: 0.0})

    assert not changes(0.99 * floor)
    assert field in changes(1.01 * floor)
    assert field in changes(0.005 if field == 'Phi_global' else 0.005 * base)


def test_residual_limits():
    """Judge accepted residuals only against the physical ledger limits."""
    values = dict(
        H_kg_error=1.0,
        E_residual_cons_frac=0.004,
        solver_residual_J=1e16,
        E_core_residual_frac=0.002,
    )
    trial = {k: v / 2 for k, v in values.items()}
    assert not suite.compare(trial, values, dict.fromkeys(values, 0.0))
    assert not suite.above_half_percent(dict(values=values, spread=trial))


def test_energy_fraction_from_heat():
    """A zero fraction in the file cannot conceal a large energy deficit."""
    rows = inventory().assign(
        step_dE_F_int_J=-100.0,
        dE_predicted_cons_J=-96 * np.arange(5),
        E_residual_cons_J=101 * np.arange(5),
    )
    profile = {}
    result = suite.closure(rows, read_config_object(CASES[1]), profile)
    assert result['E_residual_cons_frac'] == pytest.approx(20.2)
    assert profile['peak_E_residual_cons_frac'][-1] == pytest.approx(20.2)


def test_impact_delivery():
    """A dry impact delivers the input rock mass and no volatile elements."""
    cfg = read_config_object(CASES[21])
    impact = pd.read_csv(suite.INPUT / 'impact.csv').iloc[0]
    rows = inventory().assign(n_impacts_applied=[0, 0, 1, 1, 1])
    rows['M_accreted_rock'] = impact.M_impactor * rows.n_impacts_applied
    rows['M_planet'] = impact.M_target_before + rows.M_accreted_rock
    assert _outcome(suite.closure, rows, cfg) == 'accepted'
    for field in ['M_accreted_rock', 'M_planet', 'H_kg_total', 'O_kg_total']:
        bad = rows.copy()
        bad.loc[2:, field] *= 5
        if field.endswith('_total'):
            bad.loc[2:, field[0] + '_kg_atm'] += 40
        assert 'impact' in _outcome(suite.closure, bad, cfg)


def test_impact_roundoff():
    """A sample within one representable age of either endpoint belongs to that row."""
    frame = track().assign(n_impacts_applied=[0, 0, 1, 1, 1])
    for i, direction in [(1, np.inf), (2, -np.inf)]:
        age = np.nextafter(frame.Time[i], direction)
        assert suite.landmarks(frame, [age])[f'T_magma@{age}'] == frame.T_magma[i]
        assert suite.interval(frame, age, 5.0).T_magma.iloc[0] == frame.T_magma[i]
        with pytest.raises(ValueError, match='bracket'):
            suite.landmarks(frame, [np.nextafter(age, direction)])


def test_twelve_step_overlap(tmp_path):
    """Compare two samplings of a linear path over the common model ages."""

    refs = {0: _steps(0, 1.0), 1: _steps(1, 0.8)}
    path = tmp_path / '05.csv'
    suite.save_csv(path, suite.snapshot(refs, [3.0, 6.0, 9.0], True))
    sample, changes = suite.evaluate({0: _steps(0, 0.7)}, suite.load_csv(path))
    assert changes == {'reference': {}}
    assert sample['values']['end_yr'] == pytest.approx(8.4)
    assert sample['values']['steps'] == 12
    sample['tracks'][0].append(sample['tracks'][0][-1].copy())
    sample['tracks'][0][-1][0] += 1
    assert 'invalid trajectory length' in _outcome(suite.aligned, sample)


def test_atomic_pair_retry(tmp_path, monkeypatch):
    """An interruption at CSV publication leaves a reusable, complete sidecar."""
    sample = suite.snapshot({0: _cooling_record()}, [], False)
    path = tmp_path / '12.csv'
    replace = Path.replace

    def interrupt(src, dst):
        """Stop after the trajectory rename."""
        if dst == path:
            assert not path.exists()
            assert path.with_suffix('.npz').exists()
            raise KeyboardInterrupt
        return replace(src, dst)

    with monkeypatch.context() as m:
        m.setattr(Path, 'replace', interrupt)
        with pytest.raises(KeyboardInterrupt):
            suite.save_csv(path, sample)
    suite.save_csv(path, sample)
    assert suite.load_csv(path) == sample


def test_job_identity(tmp_path, monkeypatch):
    """Identical ledger names in separate folders must give distinct job names."""
    monkeypatch.setattr(
        suite, 'run', lambda *cmd, **kw: '123' if cmd[0] == 'sbatch' else 'a' * 40
    )
    names = []
    for parent in ['first', 'second']:
        ledger = tmp_path / parent / 'week01'
        suite.main(
            [
                'submit',
                '--host',
                'habrok',
                '--case',
                '5',
                '--ledger',
                str(ledger),
                '--ref',
                'main',
            ]
        )
        names.append(json.loads((ledger / '05-s0/job.json').read_text())['name'])
    assert len(set(names)) == 2
    assert all(name.startswith('week01-05-s0-') for name in names)


@pytest.mark.parametrize('bad', [None, 'b' * 40, 'a' * 40])
def test_workflow_case_commit(tmp_path, monkeypatch, bad):
    """Match the commit of every pass against the requested commit before publication."""
    import yaml

    jobs = yaml.load(
        (_ROOT / '.github/workflows/regime-set.yml').read_text(), Loader=yaml.BaseLoader
    )['jobs']
    monkeypatch.chdir(tmp_path)
    for key, value in dict(
        SHA='a' * 40, RUN_ID='42', EVENT_PATH='event.json', STEP_SUMMARY='summary'
    ).items():
        monkeypatch.setenv('GITHUB_' + key, value)
    exec(jobs['request']['steps'][0]['run'], {})
    request = json.loads(Path('request.json').read_text())
    cases = {
        key: dict(verdict='pass', sha=request['sha'])
        for group in ('github', 'norma', 'known_failures', 'variants')
        for key in request[group]
    }
    if bad is None:
        del cases['05']['sha']
    else:
        cases['05']['sha'] = bad
    reply = dict(sha=request['sha'], run_id='42', cases=cases)
    Path('event.json').write_text(json.dumps(dict(client_payload=reply)))

    def validate():
        """Run all Python steps before publication."""
        for step in jobs['report']['steps']:
            for key, value in step.get('env', {}).items():
                monkeypatch.setenv(key, value)
            if step.get('shell') == 'python':
                exec(step['run'], {})

    assert (_outcome(validate) == 'accepted') == (bad == request['sha'])
    if bad and bad != request['sha']:
        cases['05']['verdict'] = 'review'
        Path('event.json').write_text(json.dumps(dict(client_payload=reply)))
        assert 'Case commit differs' in _outcome(validate)
    assert request['collect_args'] == ['--sha', request['sha']]
    assert not Path('summary').exists()
    if bad == request['sha']:
        assert '| 05 | pass |' in Path('regimes.md').read_text()
        assert 'cat regimes.md' in jobs['report']['steps'][3]['run']


def test_atmosphere_status(tmp_path):
    """Mark each isolated failure and distinguish consecutive failures on advances."""
    rows = inventory().assign(runtime=np.arange(5), T_cmb=4000.0, R_core=3e6)
    for values, marks in [
        ([-1, 1, 1, 1, 1], []),
        ([-1, -1, 1, -1, 1], ['atm_unconverged']),
        ([1, 1, -1, -1, 1], ['atm_unconverged', 'atm_repeated']),
    ]:
        flags = suite.run_flags(rows.assign(atm_converged=values), tmp_path)
        assert flags['marks'] == marks
        assert flags['unconverged_rows'] == values[1:].count(-1)


def test_mixed_ledger(tmp_path):
    """Reject the entire comparison before retrieval if jobs use different commits."""
    for key in ['05', '16']:
        folder = tmp_path / (key + '-s0')
        folder.mkdir()
        suite.write(folder / 'job.json', dict(sha=('a' if key == '05' else 'b') * 40))
    args = ['collect', '--case', '5', '16', '--ledger', str(tmp_path), '--measure']
    with pytest.raises(SystemExit):
        suite.main(args)
    with pytest.raises(SystemExit):
        suite.main([*args, '--sha', 'a'])
    assert suite.main([*args, '--sha', 'a' * 40])
    report = json.loads((tmp_path / 'report.json').read_text())
    assert set(report) == {'05', '16'}
    assert all(r['state'] == 'FAIL' and 'wrong commit' in r['reason'] for r in report.values())


def _steps(seed=0, dt=1.0, case=5):
    """Sample a linear cooling path at 12 advances of dt yr."""
    job, meta, _ = _starts(1)[0]
    job.update(case=case, key=f'{case:02}', seed=seed, impact='same' if case == 21 else None)
    meta.update(code=12, phi_crit=None, wall_s=12.0)
    t = np.arange(13) * dt
    rows = track().iloc[[0] * 13].reset_index(drop=True)
    return job, meta, rows.assign(Time=t, T_magma=3500 - 10 * t, runtime=2 * np.arange(13))


@pytest.mark.parametrize('outlier', [1, 2, 3])
def test_shorter_extension_keeps_pair_excess(outlier):
    """A late excess in a reference pair cannot disappear behind shorter starts."""
    runs = {i: _steps(i, 1.0 if i in (0, outlier) else 0.9) for i in range(4)}
    runs[outlier][2].loc[12, 'T_magma'] += 200.0
    pair = suite.snapshot({0: runs[0], 1: runs[outlier]}, [], True)
    assert 'T_magma' in suite.above_half_percent(pair)
    full = suite.snapshot(runs, [], True)
    assert 'T_magma' in suite.above_half_percent(full)
    assert 'unstable reference' in _outcome(suite.evaluate, runs, full)


def test_shorter_window_exposes_spread():
    """Keep the current measurement when a new common age exposes excess scatter."""
    runs = {i: _steps(i) for i in range(2)}
    runs[1][2].loc[8, 'T_magma'] += 30.0
    ref = suite.snapshot(runs, [], True)
    assert not suite.above_half_percent(ref)
    snap, changes = suite.evaluate({0: _steps(dt=2 / 3)}, ref)
    assert snap['values']['end_yr'] == pytest.approx(8.0)
    assert 'T_magma' in changes['reference'].get('scatter', [])


def test_step_collapse_and_uncompared_mass():
    """Retain the cost per simulated year and the actual final mass."""
    ref = suite.snapshot({i: _steps(i) for i in range(2)}, [], True)
    tiny = {0: _steps(dt=0.0001)}
    assert suite.evaluate(tiny, ref)[1]['reference']
    longer = {0: _steps(dt=1.1)}
    assert not suite.evaluate(longer, ref)[1]['reference']
    longer[0][2].loc[12, 'M_planet'] *= 5
    assert suite.evaluate(longer, ref)[1]['reference']


def test_impact_sample():
    """Use one common age on the same side of each impact in the batch."""
    runs = {i: _steps(i, case=21) for i in range(2)}
    for _, _, frame in runs.values():
        frame['Time'] = [0.0, 1.0, 2.0, 2.8, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
        frame.loc[4:, 'n_impacts_applied'] = 1
        frame.loc[4:, 'T_magma'] += 500.0
    runs[1][2].loc[3, 'Time'] = 2.9
    ref = suite.snapshot(runs, [], True)
    assert not any(2.8 < t < 4.0 for t in ref['ages'])
    assert not suite.evaluate(runs, ref)[1]['reference']
    assert ref['values']['T_magma@4.0'] == pytest.approx(3960.0)


def test_impact_uncertainty_and_floor():
    """Allow the configured mass precision while checking each lost kilogram."""
    cfg = read_config_object(CASES[21])
    mass = pd.read_csv(suite.INPUT / 'impact.csv').M_impactor.iloc[0]
    rows = inventory().assign(n_impacts_applied=[0, 0, 1, 1, 1])
    rows['M_accreted_rock'] = mass * rows.n_impacts_applied
    rows['M_planet'] += rows.M_accreted_rock
    rows.loc[2:, 'M_planet'] *= 1 + cfg.interior_struct.zalmoxis.newton_tol
    rows.loc[2:, 'C_kg_total'] -= 2
    rows.loc[2:, 'C_kg_atm'] -= 2
    rows.loc[2:, 'C_kg_floor_deleted'] = 2
    assert _outcome(suite.closure, rows, cfg) == 'accepted'
    rows.loc[2:, 'C_kg_floor_deleted'] = 1
    assert 'impact delivery' in _outcome(suite.closure, rows, cfg)


@pytest.mark.parametrize('bad', ['core', 'solver'])
def test_secondary_heat_residuals(tmp_path, bad):
    """Large core or solver errors must remain visible despite global heat balance."""
    rows = inventory().assign(runtime=np.arange(5))
    if bad == 'core':
        rows['E_core_residual_frac'] = 0.9
    else:
        rows['solver_residual_J'] = np.arange(5) * 1e30
        rows['step_solver_residual_J'] = 1e30
    flags = suite.run_flags(rows, tmp_path)
    assert flags['max_abs_residual'] == 0
    assert bad + '_residual' in flags['marks']
    records = _starts(1)
    records[0][1]['flags'].update(flags)
    assert bad + '_residual' in suite.snapshot(records, [], False)['review']


def test_scheduler_before_compute(tmp_path, monkeypatch, worker):
    """Refuse an unknown Slurm ID before opening a case or running a leg."""
    monkeypatch.delenv('SLURM_JOB_ID', raising=False)
    suite.write(tmp_path / 'job.json', dict(host='habrok', case=5, seed=0, data=None))
    assert 'scheduler' in _outcome(suite.execute)
    assert not Path('planet').exists()
    monkeypatch.setenv('SLURM_JOB_ID', 'invalid')
    assert 'scheduler' in _outcome(suite.scheduler_id, 'habrok')


def test_restart_control_scale():
    """The uninterrupted pressure sets the bound on negative restart differences."""
    starts = _starts(1)
    for _, meta, frame in starts.values():
        frame['P_surf'] = [900.0, 995.01, 995.01, 995.01, 995.01]
        meta['diagnostics']['restart_P_surf'] = 4.99
    ref = suite.snapshot(starts, [], True)
    assert ref['review'] == []
    assert suite.evaluate(starts, ref)[1] == {'reference': {}}


def test_buffer_difference_roundoff():
    """Scale round-off in buffered oxygen by the total oxygen inventory."""
    starts = _starts(1)
    for seed, (_, meta, frame) in starts.items():
        frame['O_kg_total'] = 1e21
        meta['diagnostics']['O_change_kg'] = seed * np.spacing(1e21)
    ref = suite.snapshot(starts, [], True)
    assert not suite.above_half_percent(ref)
    starts[0][1]['diagnostics']['O_change_kg'] = -2 * np.spacing(1e21)
    assert not suite.evaluate(starts, ref)[1]['reference']


def test_mixed_impact_files():
    """Reject starts with identical TOML but different timeline files."""
    runs = {i: _steps(i, case=21) for i in range(2)}
    assert suite.snapshot(runs, [], True)['impact'] == 'same'
    runs[1][0]['impact'] = 'wrong'
    assert 'mixed' in _outcome(suite.snapshot, runs, [], True)


@pytest.mark.parametrize('row,direction', [(3, -np.inf), (4, np.inf)])
def test_shared_age_at_impact_endpoint(row, direction):
    """Keep a nominal sample one floating-point step from either side of the impact."""
    runs = {i: _steps(i, case=21) for i in range(2)}
    for _, _, frame in runs.values():
        frame.loc[4:, 'n_impacts_applied'] = 1
        frame.loc[4:, 'T_magma'] += 500.0
        if row == 4:
            frame.loc[3, 'Time'] = 2.8
        frame.loc[row, 'Time'] = np.nextafter(3.0, direction)
    ref = suite.snapshot(runs, [], True)
    assert ref['ages'] == [3.0, 6.0, 9.0]
    assert ref['values']['T_magma@3.0'] == runs[0][2].loc[row, 'T_magma']


def test_mixed_reference_beyond_overlap():
    """A shorter weekly track cannot erase an unequal melt crossing in the reference."""
    starts = {i: _cooling_record(seed=i, frozen=False) for i in range(2)}
    for seed, (_, _, frame) in starts.items():
        frame.loc[2, 'runtime'] = 80000.0
        frame.loc[3, 'Phi_global'] = 0.4001 if seed else 0.3999
    ref = suite.snapshot(starts, [], True)
    assert ref['mixed_crossings'] and not suite.above_half_percent(ref)
    job, result, frame = starts[0]
    early = frame.iloc[:3].copy()
    early.loc[2, 'runtime'] = suite.LIMIT
    outcome = _outcome(suite.evaluate, {0: (job, result, early)}, ref)
    assert 'unstable reference end states or crossings' in outcome


def test_solver_heat_floor(tmp_path):
    """Below 1 J of heat, 0.01 J is the largest accepted solver residual."""
    rows = inventory().assign(runtime=np.arange(5), E_state_heat_cons_J=0.1)
    rows.loc[1, 'solver_residual_J'] = -0.01
    assert 'solver_residual' not in suite.run_flags(rows, tmp_path)['marks']
    rows.loc[1, 'solver_residual_J'] = -0.011
    assert 'solver_residual' in suite.run_flags(rows, tmp_path)['marks']


def test_dry_timeline_mass(tmp_path):
    """The mass added to the rock must agree with the impactor mass in the input."""
    cfg = read_config_object(CASES[21])
    timeline = pd.read_csv(suite.INPUT / 'impact.csv')
    mass = timeline.M_impactor.iloc[0]
    rows = inventory().assign(n_impacts_applied=[0, 0, 1, 1, 1])
    rows['M_accreted_rock'] = mass * rows.n_impacts_applied
    rows['M_planet'] += rows.M_accreted_rock
    assert _outcome(suite.check_delivery, rows, cfg) == 'accepted'
    timeline['M_impactor'] *= 1.0000001
    path = tmp_path / 'impact.csv'
    timeline.to_csv(path, index=False)
    cfg.accretion.timeline.timeline_path = str(path)
    assert 'wrong impact rock mass' in _outcome(suite.check_delivery, rows, cfg)


def test_impact_loss_terms():
    """Use large losses to distinguish both terms from the mass tolerance."""
    cfg = read_config_object(CASES[21])
    event = pd.read_csv(suite.INPUT / 'impact.csv').iloc[0]
    rows = inventory().assign(n_impacts_applied=[0, 0, 1, 1, 1], C_kg_total=1e22)
    rows['M_accreted_rock'] = event.M_impactor * rows.n_impacts_applied
    rows['M_planet'] = event.M_target_before + rows.M_accreted_rock
    rows.loc[2, 'esc_step_kg'] = 2e21
    rows.loc[2, ['esc_rate_total', 'esc_rate_C']] = 1e15
    rows.loc[2:, 'C_kg_floor_deleted'] = 2e21
    rows.loc[2:, ['C_kg_total', 'M_planet']] -= 4e21
    assert _outcome(suite.check_delivery, rows, cfg) == 'accepted'
    error = cfg.interior_struct.zalmoxis.newton_tol * event.M_target_before
    rows.loc[2:, 'M_planet'] += 1.5 * error
    assert _outcome(suite.check_delivery, rows, cfg) == 'accepted'
    rows.loc[2:, 'M_planet'] += 1.5 * error
    assert 'wrong planet mass' in _outcome(suite.check_delivery, rows, cfg)
    cfg.accretion.impactor_volatiles = 'match_planet'
    assert 'expected a dry impact' in _outcome(suite.check_delivery, rows, cfg)


def test_nearest_impact_age():
    """Only the first floating-point neighbour of a row shares its age."""
    times = np.array([1.0, 3.0])
    for time, direction in [(1.0, np.inf), (3.0, -np.inf)]:
        near = np.nextafter(time, direction)
        far = np.nextafter(near, direction)
        assert suite.snap_age(times, near) == time
        assert suite.snap_age(times, far) == far


def test_common_impact_bracket():
    """Every track must include the event inside the shortest interval."""
    full = _steps(case=21)[2]
    short = full.iloc[:-4].copy()
    full.loc[4:, 'n_impacts_applied'] = 1
    tracks = [[full, short]]
    assert 'no common bracket' in _outcome(suite.common_ages, tracks)
    short.loc[4:, 'n_impacts_applied'] = 1
    full.loc[2, 'Time'] = 1.9
    full.loc[3, 'Time'] = 1.95
    assert suite.common_ages(tracks) == (0.0, 8.0, [4.0, 6.0])
    full.loc[4:8, 'n_impacts_applied'] = 0
    assert 'no common bracket' in _outcome(suite.common_ages, tracks)
