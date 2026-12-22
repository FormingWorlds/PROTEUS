"""Orbit snapshots, including incomplete and older runs."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import netCDF4 as nc
import numpy as np
import pandas as pd
import pytest

from proteus.config._orbit import OrbitSolver
from proteus.orbit.common import Tides_t
from proteus.orbit.resume import restore_orbit, save_orbit
from proteus.utils import archive
from proteus.utils.constants import M_earth, R_earth
from proteus.utils.coupler import SnapshotCheckError, select_resumable_snapshot
from proteus.utils.helper import format_subyear_time

pytestmark = [
    pytest.mark.unit,
    pytest.mark.timeout(30),
    pytest.mark.usefixtures('snapshot_hansen_limits'),
]

# Interior profiles that Obliqua reads for the response table of a star orbit
PROFILES = (
    'porosity',
    'density',
    'visc',
    'bulk_visc',
    'shear',
    'bulk',
    'bulkd',
    'bulk_liq',
    'perm',
    'mass',
    'radius',
)


def _case(model='ps1d_evec'):
    """Build two distinct spectra sharing the same modes."""
    orbit = SimpleNamespace(
        star_planet_model=None,
        planet_satellite_model=model,
        module='lovepy',
        perturber='satellite',
        solver=OrbitSolver(),
        satellite=SimpleNamespace(include_satellite=True),
    )
    row = dict(
        Time=12.25,
        M_int=M_earth,
        R_int=R_earth,
        semimajorax_sat=3.8e8,
        eccentricity_sat=0.02,
        axial_period=45000.0,
        axial_period_sat=2e6,
        evection_angle=1.0,
    )
    interior = SimpleNamespace(
        nlev_s=2, phi=np.array([0.13, 0.87]), tides=np.array([1.345678912e-6, 1.0e-7])
    )
    tides = Tides_t(
        dt_yr=0.3,
        fine_csv_last_t_yr=12.0,
        fine_csv_next_target_yr=13.0,
        evection_cooldown_remaining=2,
        evection_zone_active=True,
        evection_ecc_history=[(11.0, 0.03), (12.25, 0.02)],
        resonance_state=dict(active=True, hist_d_a_rel=[0.1, 0.2], d_a_rel_now=0.2),
    )
    for primary, other, sign in [('planet', 'satellite', 1), ('satellite', 'planet', -1)]:
        response = tides.add(primary, other)
        response.nmk = np.array([[2, 0, 1], [2, 2, -2]])
        response.sigma = sign * np.array([0.003, 0.001])
        response.LNk = sign * np.array([0.5 + 0.01j, -0.05j])
    return orbit, row, tides, interior


@pytest.mark.parametrize('model', ['ps1d', 'ps1d_evec'])
def test_archived_orbit_restores_both_spectra_and_interior(tmp_path, model):
    """The selected time can be fractional and the response can have either sign."""
    orbit, row, tides, interior = _case(model)
    row.update(semimajorax=1.5e11, eccentricity=0.07)
    if model == 'ps1d':
        tides.resonance_state = {}
        tides.evection_ecc_history = []
        tides.dt_yr = None
    save_orbit(orbit, tmp_path, row, tides, interior)
    path = tmp_path / '12p250_orbit.nc'
    assert path.is_file()
    with nc.Dataset(path) as ds:
        assert 'semimajorax_sat' in ds.ncattrs() and 'semimajorax' not in ds.ncattrs()
        assert ds.semimajorax_sat == row['semimajorax_sat']
    archive.create(str(tmp_path))
    assert not list(tmp_path.glob('*_orbit.nc'))
    archive.extract_latest(str(tmp_path))
    target = SimpleNamespace(nlev_s=2, phi=None, tides=None)
    result = restore_orbit(orbit, tmp_path, row, target)
    for key in ('phi', 'tides'):
        np.testing.assert_array_equal(getattr(target, key), getattr(interior, key))
    for entry in tides.interactions:
        other = result.get(entry.primary, entry.perturber)
        for key in ('nmk', 'sigma', 'LNk'):
            np.testing.assert_array_equal(getattr(other, key), getattr(entry, key))
    assert vars(result) | {'interactions': None} == vars(tides) | {'interactions': None}
    assert not result.needs_response


@pytest.mark.parametrize(
    'reason',
    [
        'missing',
        'truncated',
        'grid',
        'satellite model',
        'wrong model',
        'bad spectrum',
        'bad heat',
        'masked heat',
    ],
)
def test_bad_orbit_keeps_no_partial_state(tmp_path, caplog, reason):
    """A missing or invalid file requires one approximate first step."""
    orbit, row, tides, interior = _case()
    if reason != 'missing':
        save_orbit(orbit, tmp_path, row, tides, interior)
        path = next(tmp_path.glob('*_orbit.nc'))
        if reason == 'truncated':
            path.write_bytes(b'bad')
        elif reason == 'satellite model':
            orbit.planet_satellite_model = 'ps1d'
        elif reason == 'wrong model':
            orbit.module = 'obliqua'
        elif reason in ('bad spectrum', 'bad heat'):
            with nc.Dataset(path, 'a') as ds:
                ds['satellite_imag' if reason == 'bad spectrum' else 'tides'][0] = np.nan
        elif reason == 'masked heat':
            with nc.Dataset(path, 'a') as ds:
                ds['tides'][0] = np.ma.masked
                assert np.ma.is_masked(ds['tides'][:])
    cells = 3 if reason == 'grid' else interior.nlev_s
    target = SimpleNamespace(nlev_s=cells)
    result = restore_orbit(orbit, tmp_path, row, target)
    assert vars(target) == {'nlev_s': cells}
    assert result == Tides_t(needs_response=True)
    assert len(caplog.records) == 1
    if reason == 'masked heat':
        assert 'bad orbit field tides' in caplog.text
    assert 'approximate' in caplog.text and 'tides_recent.dat' in caplog.text
    assert ('cooldown' in caplog.text) == (orbit.planet_satellite_model == 'ps1d_evec')


@pytest.mark.parametrize(
    'key',
    [
        'Time',
        'semimajorax_sat',
        'eccentricity_sat',
        'axial_period',
        'axial_period_sat',
        'evection_angle',
    ],
)
def test_response_requires_an_exact_orbit(tmp_path, caplog, key):
    """One representable change in any orbit coordinate invalidates the spectra."""
    orbit, row, tides, interior = _case('ps1d')
    save_orbit(orbit, tmp_path, row, tides, interior)
    row[key] = np.nextafter(row[key], np.inf)
    assert restore_orbit(orbit, tmp_path, row, interior) == Tides_t(needs_response=True)
    assert 'does not match' in caplog.text


@pytest.mark.parametrize(
    'key,value',
    [
        ('cooldown', -1),
        ('cooldown', 0.5),
        ('zone', 2),
        ('active', -1),
        ('history', [0.1, 0.2, 0.3]),
    ],
)
def test_invalid_evection_controller_requires_fresh_spectra(tmp_path, caplog, key, value):
    """A bad filter state or a third distance invalidates the entire response."""
    orbit, row, tides, interior = _case()
    if key == 'history':
        tides.resonance_state['hist_d_a_rel'] = value
    save_orbit(orbit, tmp_path, row, tides, interior)
    if key != 'history':
        with nc.Dataset(next(tmp_path.glob('*_orbit.nc')), 'a') as ds:
            ds.setncattr(key, value)
    target = SimpleNamespace(nlev_s=2)
    assert restore_orbit(orbit, tmp_path, row, target) == Tides_t(needs_response=True)
    assert vars(target) == {'nlev_s': 2}
    assert 'invalid evection' in caplog.text


@pytest.mark.parametrize('model', [None, 'ps0d', 'ps1d', 'ps1d_evec'])
def test_no_checkpoint_without_satellite(tmp_path, model):
    """A disabled satellite neither writes nor requests a snapshot."""
    orbit, row, tides, interior = _case(model)
    orbit.satellite.include_satellite = False
    save_orbit(orbit, tmp_path, row, tides, interior)
    assert not list(tmp_path.iterdir())
    assert restore_orbit(orbit, tmp_path, row, interior) == Tides_t()


def test_drop_later_orbit_with_incomplete_snapshot(tmp_path):
    """A missing atmosphere selects the previous pair and its orbit."""
    data = tmp_path / 'data'
    data.mkdir()
    orbit, row, tides, interior = _case()
    for t in (12.25, 13.25):
        save_orbit(orbit, data, dict(row, Time=t), tides, interior)
    name = format_subyear_time(row['Time'])
    with nc.Dataset(data / f'{name}_atm.nc', 'w') as ds:
        ds.createVariable('time', 'f8', ())[...] = row['Time']
    table, dropped = select_resumable_snapshot(
        str(tmp_path),
        pd.DataFrame({'Time': [12.25, 13.25]}),
        interior_module='dummy',
        require_atm=True,
    )
    assert dropped == [13]
    assert [p.name for p in data.glob('*_orbit.nc')] == [f'{name}_orbit.nc']
    assert restore_orbit(
        orbit, data, row | table.iloc[-1].to_dict(), interior
    ).dt_yr == pytest.approx(0.3)


def test_unreadable_orbit_uses_fresh_tides(tmp_path, monkeypatch, caplog):
    """A failed file probe must keep a damaged HDF5 file out of the solver process."""
    orbit, row, tides, interior = _case()
    save_orbit(orbit, tmp_path, row, tides, interior)
    monkeypatch.setattr('proteus.utils.coupler._netcdf_readable', lambda path: False)
    result = restore_orbit(orbit, tmp_path, row, interior)
    assert result.needs_response
    assert 'unreadable' in caplog.text


@pytest.mark.parametrize('model', ['ps1d_evec', 'sp1d'])
def test_invalid_orbit_clock_uses_initial_substep(tmp_path, monkeypatch, model):
    """Invalid substeps must never enter the adaptive loop."""
    pytest.importorskip('hypothesis')
    from hypothesis import given, settings
    from hypothesis import strategies as st

    orbit, row, tides, interior = _star_case() if model == 'sp1d' else _case()
    save_orbit(orbit, tmp_path, row, tides, interior)
    path = next(tmp_path.glob('*_orbit.nc'))
    monkeypatch.setattr('proteus.utils.coupler._netcdf_readable', lambda path: True)

    @settings(max_examples=20, deadline=None)
    @given(
        st.one_of(
            st.floats(max_value=0.0).filter(lambda x: x != -1),
            st.sampled_from([np.nan, np.inf, -np.inf]),
        )
    )
    def check(value):
        """Write an invalid substep and check the whole response is rejected."""
        with nc.Dataset(path, 'a') as ds:
            ds.dt_yr = value
        result = restore_orbit(orbit, tmp_path, row, interior)
        assert result.needs_response
        assert result.dt_yr is None
        assert not result.interactions

    check()


@pytest.mark.parametrize(
    'model,angle', [('ps1d', np.nextafter(1.0, 2.0)), ('ps1d', np.nan), ('sp1d', None)]
)
def test_orbit_matches_the_helpfile_on_disk(tmp_path, model, angle):
    """The selected row must retain each orbit value to the last bit."""
    from proteus.orbit.resume import _ROW, _STAR_ROW
    from proteus.utils.coupler import GetHelpfileKeys, ReadHelpfileFromCSV, WriteHelpfileToCSV

    orbit, row, tides, interior = _star_case() if model == 'sp1d' else _case(model)
    fields = _STAR_ROW if model == 'sp1d' else _ROW
    row = {key: np.nextafter(row[key], np.inf) for key in fields}
    if angle is not None:
        row['evection_angle'] = angle
    save_orbit(orbit, tmp_path, row, tides, interior)
    WriteHelpfileToCSV(
        str(tmp_path), pd.DataFrame([dict.fromkeys(GetHelpfileKeys(), 0.0) | row])
    )
    disk = ReadHelpfileFromCSV(str(tmp_path)).iloc[-1].to_dict()
    np.testing.assert_array_equal([disk[k] for k in fields], [row[k] for k in fields])
    result = restore_orbit(orbit, tmp_path, disk, interior)
    assert not result.needs_response
    assert result.dt_yr == pytest.approx(tides.dt_yr)
    disk['eccentricity' if model == 'sp1d' else 'evection_angle'] = 1.0
    assert restore_orbit(orbit, tmp_path, disk, interior).needs_response


def test_in_band_snapshot_preserves_unscheduled_csv_target(tmp_path):
    """An in-band first sample precedes the first out-of-band storage target."""
    from proteus.orbit.satellite import _flush_fine_evection_csv

    orbit, row, tides, interior = _case()
    tides.fine_csv_next_target_yr = None
    fields = (
        'omega_p omega_s sma ecc phi da_planet_tide_cum da_sat_tide_cum '
        'de_planet_tide_cum de_sat_tide_cum filter'
    )
    sample = dict.fromkeys(fields.split(), np.ones(1))
    sample['t_abs_yr'] = np.array([row['Time']])
    _flush_fine_evection_csv(tides, tmp_path, sample, True, 1.0)
    assert tides.fine_csv_next_target_yr == -np.inf
    save_orbit(orbit, tmp_path, row, tides, interior)
    result = restore_orbit(orbit, tmp_path, row, interior)
    assert result.fine_csv_next_target_yr == -np.inf
    assert result.resonance_state == tides.resonance_state
    assert not result.needs_response


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('distance', [0.071, 0.319])
def test_legacy_evection_requires_a_known_band_state(tmp_path, sign, distance):
    """Inside the neighbourhood a restart needs the saved resonance history."""
    from proteus.orbit.satellite import compute_a_res_prime

    orbit, row, tides, interior = _case()
    orbit.solver = OrbitSolver(resonance_margin_enter=0.07, resonance_margin_exit=0.32)
    row['semimajorax_sat'] = R_earth * compute_a_res_prime(row) * (1 + sign * distance)
    with pytest.raises(ValueError, match=r'\|d\|=.*0.07.*0.32') as exc:
        restore_orbit(orbit, tmp_path, row, interior)
    assert 'matching orbit snapshot' in str(exc.value) and 'start again' in str(exc.value)
    save_orbit(orbit, tmp_path, row, tides, interior)
    assert (
        restore_orbit(orbit, tmp_path, row, interior).resonance_state == tides.resonance_state
    )


@pytest.mark.parametrize('distance', [-0.8, 0.8, np.inf, np.nan])
def test_legacy_evection_outside_the_band_starts_with_filter_off(tmp_path, caplog, distance):
    """A distant or undefined resonance requires no filter history."""
    from proteus.orbit.satellite import compute_a_res_prime

    orbit, row, _, interior = _case()
    row['semimajorax_sat'] = R_earth * compute_a_res_prime(row) * (1 + distance)
    result = restore_orbit(orbit, tmp_path, row, interior)
    assert result.needs_response and not result.resonance_state
    assert len(caplog.records) == 1 and 'approximate' in caplog.text


@pytest.mark.parametrize(
    'distance, previous, active', [(0.0, 0.16, False), (0.7495, 0.2495, True)]
)
def test_missing_evection_history_changes_the_filter(tmp_path, distance, previous, active):
    """The last distance can change the decision on either side of the margins."""
    from proteus.orbit.satellite import _in_evection_band, compute_a_res_prime

    orbit, row, _, interior = _case()
    row['eccentricity_sat'] = 0.95
    row['semimajorax_sat'] = R_earth * compute_a_res_prime(row) * (1 + distance)
    margins = orbit.solver.resonance_margin_enter, orbit.solver.resonance_margin_exit
    history = dict(active=active, hist_d_a_rel=[previous])
    assert _in_evection_band(row, history, *margins) is active
    assert _in_evection_band(row, {}, *margins) is not active
    with pytest.raises(ValueError, match=r'\|d\|=.*limit=0\.75'):
        restore_orbit(orbit, tmp_path, row, interior)
    orbit.planet_satellite_model = 'ps1d'
    assert restore_orbit(orbit, tmp_path, row, interior).needs_response


@pytest.mark.physics_invariant
@pytest.mark.parametrize('enter, leave', [(0.125, 0.0625), (0.0625, 0.125)])
@pytest.mark.parametrize('offset_m, inside', [(-1, True), (0, True), (1, False)])
def test_missing_orbit_uses_live_evection_limit(
    tmp_path, monkeypatch, enter, leave, offset_m, inside
):
    """A missing history can change the filter up to and including the outer limit."""
    from proteus.orbit.satellite import _in_evection_band

    orbit, row, _, interior = _case()
    orbit.solver = OrbitSolver(resonance_margin_enter=enter, resonance_margin_exit=leave)
    monkeypatch.setattr('proteus.orbit.satellite.compute_a_res_prime', lambda row: 1.0)
    row['semimajorax_sat'] = R_earth * (1 + 0.1875) + offset_m

    try:
        tides = restore_orbit(orbit, tmp_path, row, interior)
    except ValueError as exc:
        assert inside and 'Unknown evection state' in str(exc)
    else:
        assert not inside and tides.needs_response

    # Select the larger margin and keep the two-point mean inside it.
    history = dict(active=leave > enter, hist_d_a_rel=[0.0])
    assert _in_evection_band(row, history, enter, leave) is inside


def test_evection_neighbourhood_includes_its_boundary(tmp_path, monkeypatch):
    """The larger margin sets the limit, even if it is the entry margin."""
    pytest.importorskip('hypothesis')
    from hypothesis import given, settings
    from hypothesis import strategies as st

    orbit, row, _, interior = _case()
    monkeypatch.setattr('proteus.orbit.satellite.compute_a_res_prime', lambda row: 1.0)

    @settings(max_examples=30, deadline=None)
    @given(st.integers(1, 32), st.booleans(), st.sampled_from([-1, 1]))
    def check(n, swap, sign):
        """Use binary fractions so that the distance at the limit is exact."""
        larger = n / 64
        smaller = larger / 2
        orbit.solver = OrbitSolver(
            resonance_margin_enter=larger if swap else smaller,
            resonance_margin_exit=smaller if swap else larger,
        )
        limit = 1.5 * larger
        row['semimajorax_sat'] = R_earth * (1 + sign * limit)
        with pytest.raises(ValueError, match='matching orbit snapshot'):
            restore_orbit(orbit, tmp_path, row, interior)
        row['semimajorax_sat'] += sign
        assert restore_orbit(orbit, tmp_path, row, interior).needs_response

    check()


@pytest.mark.parametrize('locked', [False, True])
def test_inconclusive_orbit_probe_stops_resume(tmp_path, monkeypatch, locked):
    """Neither a timeout nor a lock after a successful probe proves file damage."""
    orbit, row, tides, interior = _case()
    save_orbit(orbit, tmp_path, row, tides, interior)
    if locked:
        probe = Mock(return_value=True)
        monkeypatch.setattr(nc, 'Dataset', Mock(side_effect=OSError(-101, 'HDF error')))
        reason = 'another process'
    else:
        reason = 'probe timeout'
        probe = Mock(side_effect=SnapshotCheckError(reason))
    monkeypatch.setattr('proteus.utils.coupler._netcdf_readable', probe)
    target = SimpleNamespace(nlev_s=2)
    with pytest.raises(SnapshotCheckError, match=reason):
        restore_orbit(orbit, tmp_path, row, target)
    assert vars(target) == {'nlev_s': 2}


@pytest.mark.parametrize(
    'modes,dtype',
    [
        *[
            ([[2, 0, 1], mode], 'i8')
            for mode in [
                (0, 0, 0),
                (1, 0, 1),
                (2, 3, 1),
                (2, -3, 0),
                (2, 2, 1433),
                (2, 0, 1433),
            ]
        ],
        ([[2, 1, 1], [2, 1, -2]], 'i8'),
        ([[2, 0, 1], [2, 2, 1]], 'u8'),
        ([[2, 0, 1], [2, 2, 1]], 'f8'),
    ],
)
def test_invalid_mode_requires_fresh_spectra(tmp_path, caplog, modes, dtype):
    """Require signed indices and at least one mode that supplies planar torque."""
    orbit, row, tides, interior = _case('ps1d')
    save_orbit(orbit, tmp_path, row, tides, interior)
    with nc.Dataset(next(tmp_path.glob('*_orbit.nc')), 'a') as ds:
        ds.renameVariable('nmk', 'old')
        ds.createVariable('nmk', dtype, ('mode', 'index'))[:] = modes
    target = SimpleNamespace(nlev_s=2)
    assert restore_orbit(orbit, tmp_path, row, target) == Tides_t(needs_response=True)
    assert 'invalid tidal modes' in caplog.text
    assert vars(target) == {'nlev_s': 2}


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'order,k,valid', [(2, -3, False), (0, 3, False), (2, -2, True), (2, 4, True)]
)
def test_snapshot_hansen_limits_include_the_order_zero_mirror(
    tmp_path, monkeypatch, caplog, order, k, valid
):
    """Both endpoints are valid, but order zero also needs the coefficient at -k."""
    monkeypatch.setattr('proteus.orbit.resume.snapshot_k_limits', lambda: (-2, 4))
    orbit, row, tides, interior = _case('ps1d')
    modes = np.array([[2, 0, 1], [2, order, k]])
    for entry in tides.interactions:
        entry.nmk = modes
    save_orbit(orbit, tmp_path, row, tides, interior)
    result = restore_orbit(orbit, tmp_path, row, SimpleNamespace(nlev_s=2))
    if valid:
        assert not result.needs_response
        for entry in tides.interactions:
            np.testing.assert_array_equal(result.get(entry.primary, entry.perturber).nmk, modes)
    else:
        assert result.needs_response
        assert 'invalid tidal modes' in caplog.text


@pytest.mark.parametrize('bad_mode', [False, True])
def test_bad_snapshot_stops_near_resonance(tmp_path, bad_mode):
    """Neither a lost mode nor a lost distance permits a fresh start in the band."""
    from proteus.orbit.satellite import compute_a_res_prime

    orbit, row, tides, interior = _case()
    row['semimajorax_sat'] = R_earth * compute_a_res_prime(row)
    if bad_mode:
        tides.interactions[0].nmk[1] = 0
    else:
        tides.resonance_state = dict(active=True, hist_d_a_rel=[])
    save_orbit(orbit, tmp_path, row, tides, interior)
    target = SimpleNamespace(nlev_s=2)
    with pytest.raises(ValueError, match='Unknown evection state'):
        restore_orbit(orbit, tmp_path, row, target)
    assert vars(target) == {'nlev_s': 2}


@pytest.mark.parametrize('model', ['ps1d', 'sp1d'])
def test_lost_heat_data_does_not_restore_zero_heating(tmp_path, model):
    """A full-length file with lost heat data still has a readable header."""
    orbit, row, tides, interior = _star_case() if model == 'sp1d' else _case(model)
    save_orbit(orbit, tmp_path, row, tides, interior)
    path = tmp_path / '12p250_orbit.nc'
    assert path.is_file()
    data = path.read_bytes()
    heat = interior.tides.tobytes()
    assert data.count(heat) == 1
    path.write_bytes(data.replace(heat, bytes(len(heat))))
    target = SimpleNamespace(nlev_s=2)
    assert restore_orbit(orbit, tmp_path, row, target) == Tides_t(needs_response=True)
    assert vars(target) == {'nlev_s': 2}


def _star_case():
    """Give the planet a signed spectrum and omit all satellite fields."""
    orbit, row, tides, interior = _case(None)
    orbit.star_planet_model = 'sp1d'
    orbit.perturber = 'star'
    orbit.satellite.include_satellite = False
    response = tides.get('planet', 'satellite')
    response.perturber = 'star'
    for i, key in enumerate(PROFILES):
        setattr(interior, key, 1.1 ** np.arange(2.0 + (key == 'radius')) * 10**i)
    return (
        orbit,
        dict(
            Time=row['Time'],
            semimajorax=1.5e10,
            eccentricity=0.07,
            axial_period=row['axial_period'],
        ),
        Tides_t(interactions=[response], dt_yr=tides.dt_yr),
        interior,
    )


@pytest.mark.parametrize('response', ['star', 'satellite'])
def test_star_checkpoint_requires_stellar_forcing(tmp_path, caplog, response):
    """A satellite perturber cannot supply the spectrum for a star orbit."""
    orbit, row, tides, interior = _star_case()
    orbit.perturber = 'satellite'
    tides.interactions[0].perturber = response
    save_orbit(orbit, tmp_path, row, tides, interior)
    assert not list(tmp_path.iterdir())
    assert caplog.messages == [
        f"Cannot save {tmp_path}/12p250_orbit.nc (sp1d requires orbit.perturber = 'star')."
    ]
    assert caplog.records[0].levelname == 'WARNING'
    assert restore_orbit(orbit, tmp_path, row, interior) == Tides_t(needs_response=True)


def test_no_checkpoint_before_first_response(tmp_path):
    """An empty response list needs no lookup and leaves no file."""
    orbit, row, source, interior = _star_case()
    tides = Tides_t()
    tides.get = Mock(return_value=source.interactions[0])
    save_orbit(orbit, tmp_path, row, tides, interior)
    tides.get.assert_not_called()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('module,step', [('obliqua', 0.3), ('lovepy', None)])
def test_star_archive_restores_only_the_planet(tmp_path, caplog, module, step):
    """A fractional checkpoint carries one spectrum and the next interior source."""
    orbit, row, tides, interior = _star_case()
    orbit.module = module
    # Only Obliqua samples the response at the present rotation
    profiles = PROFILES if module == 'obliqua' else ()
    tides.dt_yr = step
    if step is None:
        # Even with other responses in memory, only the star drives this orbit.
        _, satellite_row, other, _ = _case()
        row.update(satellite_row)
        tides.interactions.extend(other.interactions)
    save_orbit(orbit, tmp_path, row, tides, interior)
    path = tmp_path / '12p250_orbit.nc'
    assert path.is_file()
    with nc.Dataset(path) as ds:
        assert ds.model == 'sp1d' and ds.module == module
        assert set(ds.variables) == {
            'nmk',
            'planet_sigma',
            'planet_real',
            'planet_imag',
            'phi',
            'tides',
            *profiles,
        }
        assert set(ds.dimensions) == {'mode', 'index', 'cell'} | (
            {'edge'} if profiles else set()
        )
        assert all(v.filters()['fletcher32'] for v in ds.variables.values())
        assert set(ds.ncattrs()) == {
            'model',
            'module',
            'Time',
            'semimajorax',
            'eccentricity',
            'axial_period',
            'dt_yr',
        }
    archive.create(str(tmp_path))
    assert not path.exists()
    archive.extract_latest(str(tmp_path))
    target = SimpleNamespace(nlev_s=2, phi=None, tides=None)
    result = restore_orbit(orbit, tmp_path, row, target)
    assert not result.needs_response and len(result.interactions) == 1
    assert result.dt_yr == step
    for key in ('nmk', 'sigma', 'LNk'):
        np.testing.assert_array_equal(
            getattr(result.get('planet', 'star'), key),
            getattr(tides.get('planet', 'star'), key),
        )
    for key in ('phi', 'tides', *profiles):
        np.testing.assert_array_equal(getattr(target, key), getattr(interior, key))
    assert set(vars(target)) == {'nlev_s', 'phi', 'tides', *profiles}
    assert 'approximate' not in caplog.text


@pytest.mark.parametrize(
    'bad',
    [
        'missing',
        'model',
        'module',
        'perturber',
        'Time',
        'semimajorax',
        'eccentricity',
        'axial_period',
        'cells',
    ],
)
def test_star_resume_warns_about_first_interior_step(tmp_path, caplog, bad):
    """Reject the entire response even for a one-bit orbit mismatch."""
    orbit, row, tides, interior = _star_case()
    if bad != 'missing':
        save_orbit(orbit, tmp_path, row, tides, interior)
        path = tmp_path / '12p250_orbit.nc'
        assert path.is_file()
        if bad == 'perturber':
            orbit.perturber = 'satellite'
        elif bad in ('model', 'module'):
            with nc.Dataset(path, 'a') as ds:
                ds.setncattr(bad, 'ps1d' if bad == 'model' else 'obliqua')
        elif bad in row:
            row[bad] = np.nextafter(row[bad], np.inf)
    cells = 3 if bad == 'cells' else 2
    target = SimpleNamespace(nlev_s=cells)
    assert restore_orbit(orbit, tmp_path, row, target) == Tides_t(needs_response=True)
    assert vars(target) == {'nlev_s': cells}
    assert caplog.text.count('dt0_yr') == 1 and 'tides_recent.dat' in caplog.text
    reason = {
        'missing': 'missing orbit snapshot',
        'cells': 'bad orbit field phi',
        'perturber': "sp1d requires orbit.perturber = 'star'",
    }
    assert reason.get(bad, 'does not match') in caplog.text


@pytest.mark.parametrize('eccentricity_sat', [np.nan, 0.96])
def test_star_restart_ignores_the_satellite_eccentricity(tmp_path, caplog, eccentricity_sat):
    """The Hansen limit of a satellite orbit does not apply to a run without a moon."""
    orbit, row, tides, interior = _star_case()
    orbit.module = 'obliqua'
    row['eccentricity_sat'] = eccentricity_sat
    save_orbit(orbit, tmp_path, row, tides, interior)
    reason = None
    try:
        result = restore_orbit(orbit, tmp_path, row, interior)
    except ValueError as exc:
        reason = str(exc)
    assert reason is None and not caplog.messages
    np.testing.assert_array_equal(
        result.get('planet', 'star').LNk, tides.get('planet', 'star').LNk
    )


@pytest.mark.parametrize('field', ['Time', 'semimajorax', 'eccentricity', 'axial_period'])
@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_star_coordinates_must_be_finite(tmp_path, caplog, field, value):
    """Reject nonfinite star orbits on write and on restart from a damaged file."""
    orbit, row, tides, interior = _star_case()
    save_orbit(orbit, tmp_path, row, tides, interior)
    good = tmp_path / '12p250_orbit.nc'
    original = good.read_bytes()
    row[field] = value
    save_orbit(orbit, tmp_path, row, tides, interior)
    assert list(tmp_path.iterdir()) == [good]
    assert good.read_bytes() == original

    path = tmp_path / (format_subyear_time(row['Time']) + '_orbit.nc')
    assert caplog.messages == [f'Cannot save {path} (nonfinite star orbit coordinate {field}).']
    assert caplog.records[0].levelname == 'WARNING'
    caplog.clear()
    damaged = good.rename(path)
    with nc.Dataset(damaged, 'a') as ds:
        ds.setncattr(field, value)
    target = SimpleNamespace(nlev_s=2)
    assert restore_orbit(orbit, tmp_path, row, target) == Tides_t(needs_response=True)
    assert vars(target) == {'nlev_s': 2}
    assert f'nonfinite star orbit coordinate {field}' in caplog.text


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize(
    'field', ['planet_real', 'planet_imag', 'planet_sigma', 'phi', 'tides', 'dt_yr']
)
def test_star_damage_discards_every_field(tmp_path, monkeypatch, field, value):
    """Invalid clocks or nonfinite data cannot leave heat or a partial spectrum."""
    orbit, row, tides, interior = _star_case()
    monkeypatch.setattr('proteus.utils.coupler._netcdf_readable', lambda path: True)
    save_orbit(orbit, tmp_path, row, tides, interior)
    path = tmp_path / '12p250_orbit.nc'
    assert path.is_file()
    with nc.Dataset(path, 'a') as ds:
        if field == 'dt_yr':
            ds.dt_yr = value
        else:
            ds[field][-1] = value
    target = SimpleNamespace(nlev_s=2)
    assert restore_orbit(orbit, tmp_path, row, target) == Tides_t(needs_response=True)
    assert vars(target) == {'nlev_s': 2}


def test_ps0d_law_on_every_candidate_row(tmp_path):
    """Refuse an earlier unmarked row even when the last snapshot uses reduced mass."""
    pytest.importorskip('hypothesis')
    from hypothesis import given, settings
    from hypothesis import strategies as st

    from proteus.orbit.resume import check_ps0d_restart

    orbit = SimpleNamespace(planet_satellite_model='ps0d')
    record = tmp_path / 'init_coupler.toml'
    table = tmp_path / 'runtime_helpfile.csv'
    record.write_text('orbit.planet_satellite_model="ps0d"\n')

    @settings(deadline=None)
    @given(st.floats().filter(lambda value: value != 1) | st.sampled_from(['true', '', 'bad']))
    def check(value):
        """Check malformed and unsupported values without rewriting the header."""
        text = f'Time\tps0d_law\tM_planet_ps0d\tps0d_dt_yr\n2\t{value}\t5e24\t0.5\n3\t1\t6e24\t0.3\n'
        table.write_text(text)
        with pytest.raises(RuntimeError, match='reduced-mass'):
            check_ps0d_restart(orbit, tmp_path)
        assert table.read_text() == text

    check()
    header = 'Time\tps0d_law\tM_planet_ps0d\tps0d_dt_yr\tps0d_time_yr\teccentricity_sat\n'

    @settings(deadline=None)
    @given(st.floats() | st.just(0.0))
    def circular(eccentricity):
        """Check the eccentricity of every possible resume row."""
        table.write_text(
            header + f'2\t1\t5e24\t0.5\t2\t{eccentricity}\n3\t1\t6e24\t0.3\t3\t0\n'
        )
        if eccentricity == 0:
            assert check_ps0d_restart(orbit, tmp_path) is None
        else:
            with pytest.raises(RuntimeError, match='eccentricity_sat'):
                check_ps0d_restart(orbit, tmp_path)

    circular()
    record.write_text('orbit.planet_satellite_model="ps1d"\n')
    with pytest.raises(RuntimeError, match='ps1d.*ps0d'):
        check_ps0d_restart(orbit, tmp_path)
    table.write_text('Time\n2\n')
    orbit.planet_satellite_model = 'ps1d'
    assert check_ps0d_restart(orbit, tmp_path) is None


@pytest.mark.parametrize(
    'config', [None, '[orbit', 'orbit = 1', 'orbit.planet_satellite_model="ps0d"']
)
def test_ps0d_needs_both_records(tmp_path, config):
    """A missing file or malformed model cannot authorise the saved momentum."""
    from proteus.orbit.resume import check_ps0d_restart

    if config is not None:
        (tmp_path / 'init_coupler.toml').write_text(config)
    table = tmp_path / 'runtime_helpfile.csv'
    missing_table = config == 'orbit.planet_satellite_model="ps0d"'
    if not missing_table:
        table.write_text('Time\tps0d_law\tM_planet_ps0d\tps0d_dt_yr\n2\t1\t5e24\t0.5\n')
    cause = 'helpfile' if missing_table else 'init_coupler.toml'
    with pytest.raises(RuntimeError, match=cause) as error:
        check_ps0d_restart(SimpleNamespace(planet_satellite_model='ps0d'), tmp_path)
    assert 'Start a new run' in str(error.value)
    assert table.exists() != missing_table
    assert not (tmp_path / 'status').exists()


def test_ps0d_marked_restart_requires_same_model(tmp_path):
    """Report a change of model when the saved angular momentum law is known."""
    from proteus.orbit.resume import check_ps0d_restart

    (tmp_path / 'init_coupler.toml').write_text('orbit.planet_satellite_model="ps0d"')
    table = tmp_path / 'runtime_helpfile.csv'
    table.write_text('Time\tps0d_law\tM_planet_ps0d\tps0d_dt_yr\n2\t1\t5e24\t0.5\n')
    with pytest.raises(RuntimeError, match='different satellite model'):
        check_ps0d_restart(SimpleNamespace(planet_satellite_model=None), tmp_path)
    assert table.read_text() == 'Time\tps0d_law\tM_planet_ps0d\tps0d_dt_yr\n2\t1\t5e24\t0.5\n'


@pytest.mark.parametrize('field', ['M_planet_ps0d', 'ps0d_dt_yr'])
def test_ps0d_restart_needs_orbital_state(tmp_path, field):
    """Reject an absent or invalid mass or substep on any fallback row."""
    pytest.importorskip('hypothesis')
    from hypothesis import given, settings
    from hypothesis import strategies as st

    from proteus.orbit.resume import check_ps0d_restart

    orbit = SimpleNamespace(planet_satellite_model='ps0d')
    (tmp_path / 'init_coupler.toml').write_text('orbit.planet_satellite_model="ps0d"')
    table = tmp_path / 'runtime_helpfile.csv'
    other = 'M_planet_ps0d' if field == 'ps0d_dt_yr' else 'ps0d_dt_yr'
    header = f'Time\tps0d_law\tps0d_time_yr\teccentricity_sat\t{other}'
    table.write_text(f'{header}\n2\t1\t2\t0\t1\n')
    with pytest.raises(RuntimeError, match=f'{field}.*Start a new run'):
        check_ps0d_restart(orbit, tmp_path)

    @settings(deadline=None)
    @given(st.floats(max_value=0) | st.sampled_from(['nan', 'inf', 'true', '', 'bad']))
    def invalid(value):
        """Check malformed and nonpositive values before any restore."""
        table.write_text(f'{header}\t{field}\n2\t1\t2\t0\t1\t{value}\n3\t1\t3\t0\t1\t1\n')
        with pytest.raises(RuntimeError, match=f'{field}.*Start a new run'):
            check_ps0d_restart(orbit, tmp_path)

    invalid()


@pytest.mark.parametrize('missing', ['ps0d_time_yr', 'eccentricity_sat'])
def test_ps0d_restart_names_a_missing_column(tmp_path, missing):
    """A table without the solver time or the eccentricity cannot restart the orbit."""
    from proteus.orbit.resume import check_ps0d_restart

    orbit = SimpleNamespace(planet_satellite_model='ps0d')
    (tmp_path / 'init_coupler.toml').write_text('orbit.planet_satellite_model="ps0d"')
    row = {
        'Time': 2,
        'ps0d_law': 1,
        'M_planet_ps0d': 5e24,
        'ps0d_dt_yr': 0.5,
        'ps0d_time_yr': 0,
        'eccentricity_sat': 0,
    }
    table = tmp_path / 'runtime_helpfile.csv'
    complete = pd.DataFrame([row])
    complete.to_csv(table, sep='\t', index=False)
    assert check_ps0d_restart(orbit, tmp_path) is None
    complete.drop(columns=missing).to_csv(table, sep='\t', index=False)
    with pytest.raises(RuntimeError, match=f'{missing}.*Start a new run'):
        check_ps0d_restart(orbit, tmp_path)


def test_ps0d_restart_needs_a_solver_time_on_every_row(tmp_path):
    """Accept exactly the finite nonnegative solver times, also on an earlier row."""
    pytest.importorskip('hypothesis')
    from hypothesis import example, given, settings
    from hypothesis import strategies as st

    from proteus.orbit.resume import check_ps0d_restart

    orbit = SimpleNamespace(planet_satellite_model='ps0d')
    (tmp_path / 'init_coupler.toml').write_text('orbit.planet_satellite_model="ps0d"')
    table = tmp_path / 'runtime_helpfile.csv'
    header = 'Time\tps0d_law\tM_planet_ps0d\tps0d_dt_yr\teccentricity_sat\tps0d_time_yr\n'

    @settings(deadline=None)
    @example(0.0)
    @example(-5e-324)
    @example(float('inf'))
    @given(st.floats() | st.sampled_from(['true', '', 'bad']))
    def check(value):
        """Vary the time of the first of 2 rows."""
        table.write_text(header + f'2\t1\t5e24\t0.5\t0\t{value}\n3\t1\t5e24\t0.5\t0\t3\n')
        if isinstance(value, float) and np.isfinite(value) and value >= 0:
            assert check_ps0d_restart(orbit, tmp_path) is None
        else:
            with pytest.raises(RuntimeError, match='ps0d_time_yr'):
                check_ps0d_restart(orbit, tmp_path)

    check()


def test_ps0d_restore_rejects_an_invalid_substep():
    """A missing or invalid controller step cannot advance a restored orbit."""
    pytest.importorskip('hypothesis')
    from hypothesis import given, settings
    from hypothesis import strategies as st

    orbit, row, _, interior = _case('ps0d')
    with pytest.raises(ValueError, match='ps0d_dt_yr'):
        restore_orbit(orbit, None, row, interior)

    @settings(deadline=None)
    @given(st.floats() | st.booleans() | st.none() | st.text())
    def check(value):
        """Keep exactly the finite positive floating point steps."""
        saved = dict(row, ps0d_dt_yr=value)
        if isinstance(value, float) and np.isfinite(value) and value > 0:
            assert restore_orbit(orbit, None, saved, interior).dt_yr == value
        else:
            with pytest.raises(ValueError, match='ps0d_dt_yr'):
                restore_orbit(orbit, None, saved, interior)

    check()


@pytest.mark.parametrize('eccentricity', [0.89, 0.95, np.nextafter(0.95, 1)])
def test_resume_at_hansen_limit(tmp_path, monkeypatch, eccentricity):
    """A wide forecast can precede the high eccentricity in a saved response."""
    from proteus.orbit import hansen

    monkeypatch.setattr(hansen, '_k_range_table', None)
    hansen.init_k_range_table(np.array([0.89, 0.95]))
    orbit, row, tides, interior = _case('ps1d')
    row['eccentricity_sat'] = eccentricity
    for entry in tides.interactions:
        entry.nmk = np.array([[2, 0, 1432], [2, 2, -1062]])
    save_orbit(orbit, tmp_path, row, tides, interior)
    if eccentricity > 0.95:
        with pytest.raises(hansen.HansenEccentricityError, match='Hansen limit 0.95'):
            restore_orbit(orbit, tmp_path, row, interior)
    else:
        restored = restore_orbit(orbit, tmp_path, row, interior)
        assert not restored.needs_response
        for response in restored.interactions:
            np.testing.assert_array_equal(response.nmk, tides.interactions[0].nmk)


def test_missing_snapshot_does_not_hide_out_of_range_orbit(tmp_path):
    """Check the orbit before a missing snapshot can request a fresh response."""
    from proteus.orbit.hansen import HansenEccentricityError

    orbit, row, _, interior = _case('ps1d')
    row['eccentricity_sat'] = np.nextafter(0.95, 1)
    with pytest.raises(HansenEccentricityError, match='Hansen limit 0.95'):
        restore_orbit(orbit, tmp_path, row, interior)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('eccentricity', [0.9, 0.95], ids=['threshold', 'limit'])
def test_resume_requires_both_obliqua_orders(tmp_path, monkeypatch, eccentricity):
    """Only above 0.9 does a missing order-two mode require a fresh response."""
    from proteus.orbit import hansen

    monkeypatch.setattr(hansen, '_k_range_table', None)
    hansen.init_k_range_table(np.array([0.9, 0.95]))
    orbit, row, tides, interior = _case('ps1d')
    orbit.module = 'obliqua'
    orbit.obliqua = SimpleNamespace(m=[0, 2])
    row['eccentricity_sat'] = eccentricity
    for entry in tides.interactions:
        entry.nmk = np.array([[2, 0, 1432], [2, 2, -1062]])
    save_orbit(orbit, tmp_path, row, tides, interior)
    restored = restore_orbit(orbit, tmp_path, row, interior)
    assert restored.needs_response == (eccentricity > 0.9)
    assert len(list(tmp_path.iterdir())) == 1


@pytest.mark.parametrize('omit', [None, (0, 1), (0, 1062), (2, -592), (2, 1432), (2, -7)])
def test_resume_obliqua_harmonics_at_limit(tmp_path, monkeypatch, omit):
    """Restore both spectra only if each required harmonic is present."""
    from proteus.orbit import hansen

    monkeypatch.setattr(hansen, '_k_range_table', None)
    monkeypatch.setattr(hansen, '_hansen_table', None)
    hansen.init_k_range_table(np.array([0.9, 0.95]))
    orbit, row, tides, interior = _case('ps1d')
    orbit.module = 'obliqua'
    orbit.obliqua = SimpleNamespace(m=[0, 2])
    row['eccentricity_sat'] = 0.95
    modes = [(2, 0, k) for k in range(1063)] + [(2, 2, k) for k in range(-592, 1433)]
    if omit:
        modes.remove((2, *omit))
    for entry in tides.interactions:
        entry.nmk = np.array(modes)
        entry.sigma = np.full(len(modes), 1.0e-4)
        entry.LNk = np.full(len(modes), -1.0e-3j)
    save_orbit(orbit, tmp_path, row, tides, interior)
    restored = restore_orbit(orbit, tmp_path, row, interior)
    assert restored.needs_response == (omit is not None)
    if omit and omit[0] == 2:
        orbit.obliqua.m = [0]
        assert not restore_orbit(orbit, tmp_path, row, interior).needs_response
    if not omit:
        assert len(restored.interactions) == 2
        for response in restored.interactions:
            np.testing.assert_array_equal(response.nmk, modes)


@pytest.mark.parametrize('table', ['range', 'values'])
def test_resume_respects_custom_limit_without_snapshot(tmp_path, monkeypatch, table):
    """A fresh response cannot extend an explicit grid."""
    from proteus.orbit import hansen

    monkeypatch.setattr(hansen, '_k_range_table', None)
    monkeypatch.setattr(hansen, '_hansen_table', None)
    if table == 'range':
        hansen.init_k_range_table(np.array([0.0, 0.905]))
    else:
        hansen.init_hansen_table(np.array([0.0, 0.905]), -4, 4)
    orbit, row, _, interior = _case('ps1d')
    row['eccentricity_sat'] = 0.95
    with pytest.raises(hansen.HansenEccentricityError, match='0.905'):
        restore_orbit(orbit, tmp_path, row, interior)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('table', ['range', 'values'])
def test_resume_custom_lower_bound(tmp_path, monkeypatch, table):
    """Reject an eccentricity below the smallest node before requesting new modes."""
    from proteus.orbit import hansen

    monkeypatch.setattr(hansen, '_k_range_table', None)
    monkeypatch.setattr(hansen, '_hansen_table', None)
    if table == 'range':
        hansen.init_k_range_table(np.array([0.2, 0.3]))
    else:
        hansen.init_hansen_table(np.array([0.2, 0.3]), -4, 4)
    orbit, row, _, interior = _case('ps1d')
    row['eccentricity_sat'] = 0.1
    with pytest.raises(hansen.HansenEccentricityError, match='0.2'):
        restore_orbit(orbit, tmp_path, row, interior)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('lower, refresh', [(-1, True), (-2, False)])
def test_resume_custom_harmonic_window(tmp_path, monkeypatch, lower, refresh):
    """An explicit coefficient window can exclude the mirror of a saved mode."""
    from proteus.orbit import hansen

    monkeypatch.setattr(hansen, '_k_range_table', None)
    monkeypatch.setattr(hansen, '_hansen_table', None)
    hansen.init_k_range_table(np.array([0.0, 0.9]))
    hansen.init_hansen_table(np.array([0.0, 0.9]), lower, 4)
    orbit, row, tides, interior = _case('ps1d')
    for entry in tides.interactions:
        entry.nmk = np.array([[2, 0, 2], [2, 2, 1]])
    save_orbit(orbit, tmp_path, row, tides, interior)
    result = restore_orbit(orbit, tmp_path, row, interior)
    assert result.needs_response is refresh
    assert len(result.interactions) == (0 if refresh else 2)
