"""Tests for ``proteus.interior_energetics.rheology_paleos``.

Source under test: the reader of the PALEOS MgSiO3 solid and liquid tables with elastic
moduli (``K_T K_S mu`` after ``phase``), the (log10 P, log10 T) interpolation of rho, K_S
and mu, the clamping onto each pressure row's valid temperature range, the parse cache,
and the table-path resolution in the FWL data directory.

Small synthetic tables in the PALEOS format replace the production tables. Their fields
are bilinear in (log10 P, log10 T), so bilinear interpolation reproduces them exactly at
off-grid points while a nearest-node lookup does not.

Invariants checked:
- interpolated rho, K_S and mu equal the analytic field off the grid nodes;
- values next to a missing node stay finite and positive and lie within the corner range;
- a query hotter than a row's valid range takes the values at its upper edge;
- the solid and melt end members are those of their own table at the same (P, T);
- the P = 0 slice is dropped and a table without the moduli columns is rejected;
- mu beyond the high-pressure cutoff follows mu/K_S ~ rho^(-1/3) from the last finite node;
- the parse cache follows the table stamp and survives a corrupt or unwritable cache.

The cross-check against the PALEOS Python API, which needs the production tables, lives in
``test_rheology_paleos_tables.py`` (slow tier).

See ``docs/How-to/testing.md`` and ``docs/Validation/interior_energetics/rheology_paleos.md``.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

import numpy as np
import pytest

from proteus.interior_energetics import rheology_paleos as rpal

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

LOG_P = np.linspace(9.0, 11.0, 11)  # 1 GPa to 100 GPa
LOG_T = np.linspace(3.0, 3.6, 7)  # 1000 K to about 4000 K


def _field(name, phase, lp, lt):
    """Analytic field, bilinear in (log10 P, log10 T), with a cross term."""
    x, y = lp - 9.0, lt - 3.0
    base = {
        'solid': {'rho': 4000.0, 'K_S': 2.0e11, 'mu': 1.2e11},
        'liquid': {'rho': 3600.0, 'K_S': 1.4e11, 'mu': 4.0e10},
    }[phase][name]
    return base * (1.0 + 0.3 * x - 0.2 * y + 0.1 * x * y)


def _field_slopes(name, phase, lp, lt):
    """Fields with their own pressure slopes, so mu/K_S and rho/K_S change with pressure."""
    x, y = lp - 9.0, lt - 3.0
    base = _field(name, phase, 9.0, 3.0)
    slope = {'rho': 0.1, 'K_S': 0.5, 'mu': 0.3}[name]
    return base * (1.0 + slope * x - 0.2 * y + 0.1 * x * y)


def _write(path, phase, drop=(), mu_nan=None, columns=13, p_zero=True, field=_field):
    """Write a PALEOS-format table; ``drop`` omits nodes (i, j), ``mu_nan`` marks NaN mu."""
    rows = []
    log_p = ([None] if p_zero else []) + list(LOG_P)
    for i, lp in enumerate(log_p):
        for j, lt in enumerate(LOG_T):
            if lp is not None and (i - int(p_zero), j) in drop:
                continue
            p = 0.0 if lp is None else 10.0**lp
            lpv = 9.0 if lp is None else lp
            rho, ks, mu = (field(k, phase, lpv, lt) for k in ('rho', 'K_S', 'mu'))
            if mu_nan is not None and lp is not None and mu_nan(lp, lt):
                mu = np.nan
            label = 'liquid' if phase == 'liquid' else 'solid-brg'
            cols = [p, 10.0**lt, rho, 0, 0, 1, 1, 1e-5, 0.3]
            line = ' '.join(f'{v:.8e}' for v in cols) + f' {label}'
            if columns == 13:
                line += f' {0.9 * ks:.8e} {ks:.8e} ' + ('NaN' if np.isnan(mu) else f'{mu:.8e}')
            rows.append(line)
    path.write_text('# synthetic PALEOS-format table\n' + '\n'.join(rows) + '\n')
    return path


@pytest.fixture
def tables(tmp_path):
    """Synthetic solid and liquid tables and a clean process cache."""
    rpal.clear_mush_cache()
    solid = _write(tmp_path / 'solid.dat', 'solid')
    liquid = _write(tmp_path / 'liquid.dat', 'liquid')
    yield solid, liquid
    rpal.clear_mush_cache()


@pytest.mark.physics_invariant
def test_interpolation_reproduces_bilinear_field_off_grid(tables):
    """Off-grid (P, T) returns the analytic bilinear field; a nearest-node lookup misses it.

    The query sits 40 % into a cell in both log P and log T, where the nearest node is
    off by more than 1 % in every field, far above the 1e-9 tolerance.
    """
    grid = rpal.read_table(tables[0])
    tab = rpal.PhaseTable(grid)
    lp = LOG_P[3] + 0.4 * (LOG_P[4] - LOG_P[3])
    lt = LOG_T[2] + 0.4 * (LOG_T[3] - LOG_T[2])
    out = tab(10.0**lp, 10.0**lt)
    for key in rpal.FIELDS:
        expect = _field(key, 'solid', lp, lt)
        assert float(out[key]) == pytest.approx(expect, rel=1e-9)
        nearest = _field(key, 'solid', LOG_P[3], LOG_T[2])
        assert abs(nearest - expect) / expect > 1e-2
        assert float(out[key]) > 0.0
    # scale guard: GPa-range moduli in Pa and a rock density in kg/m3
    assert 1e10 < float(out['K_S']) < 1e12 and 3000.0 < float(out['rho']) < 6000.0


@pytest.mark.physics_invariant
def test_reader_drops_zero_pressure_and_rejects_table_without_moduli(tmp_path):
    """The P = 0 slice is dropped, the axes are recovered, and a 10-column table raises."""
    grid = rpal.read_table(_write(tmp_path / 's.dat', 'solid'))
    np.testing.assert_allclose(grid['log_p'], LOG_P, atol=1e-8)
    np.testing.assert_allclose(grid['log_t'], LOG_T, atol=1e-8)
    assert grid['rho'].shape == (LOG_P.size, LOG_T.size)
    assert np.all(np.isfinite(grid['K_S'])) and np.all(grid['K_S'] > 0.0)
    old = _write(tmp_path / 'old.dat', 'solid', columns=10)
    with pytest.raises(ValueError, match='K_T K_S mu'):
        rpal.read_table(old)


@pytest.mark.physics_invariant
def test_missing_node_is_bridged_by_the_remaining_corners(tmp_path):
    """A node absent from the table is NaN on the grid; queries next to it stay finite,
    positive, and inside the range of the remaining corners."""
    path = _write(tmp_path / 's.dat', 'solid', drop={(4, 3)}, p_zero=False)
    grid = rpal.read_table(path)
    assert np.isnan(grid['rho'][4, 3]) and np.isfinite(grid['rho'][4, 2])
    tab = rpal.PhaseTable(grid)
    lp = LOG_P[4] - 0.3 * (LOG_P[4] - LOG_P[3])
    lt = LOG_T[3] - 0.3 * (LOG_T[3] - LOG_T[2])
    out = tab(10.0**lp, 10.0**lt)
    corners = [grid['mu'][a, b] for a, b in ((3, 2), (4, 2), (3, 3))]
    assert min(corners) <= float(out['mu']) <= max(corners)
    assert np.isfinite(out['rho']) and float(out['rho']) > 0.0
    # not the analytic value: the missing corner is excluded, not extrapolated
    assert float(out['mu']) != pytest.approx(_field('mu', 'solid', lp, lt), rel=1e-6)


@pytest.mark.physics_invariant
def test_query_above_valid_range_takes_the_upper_edge(tmp_path):
    """Where mu is NaN above a temperature (a superheated solid), a hotter query is clamped
    onto the last valid node of its row; below a row's first valid node, a colder query is
    clamped onto that node.

    The upper edge is LOG_T[4] for every row; the query at LOG_T[6] would give a 1.6 %
    lower rho if it were evaluated unclamped. Rows 0 to 2 start at LOG_T[1], so a 300 K
    query there takes the LOG_T[1] value instead of that of the coldest grid node.
    """

    def _nan(lp, lt):
        return lt > LOG_T[4] + 1e-9 or (lp < LOG_P[3] - 1e-9 and lt < LOG_T[1] - 1e-9)

    path = _write(tmp_path / 's.dat', 'solid', mu_nan=_nan)
    tab = rpal.PhaseTable(rpal.read_table(path))
    lo, hi = tab.valid_log_t(10.0 ** LOG_P[5])
    assert float(lo) == pytest.approx(LOG_T[0], abs=1e-8)
    assert float(hi) == pytest.approx(LOG_T[4], abs=1e-8)
    hot = tab(10.0 ** LOG_P[5], 10.0 ** LOG_T[6])
    for key in rpal.FIELDS:
        edge = _field(key, 'solid', LOG_P[5], LOG_T[4])
        assert float(hot[key]) == pytest.approx(edge, rel=1e-9)
        assert np.isfinite(hot[key]) and float(hot[key]) > 0.0
    unclamped = _field('rho', 'solid', LOG_P[5], LOG_T[6])
    assert abs(float(hot['rho']) - unclamped) / unclamped > 0.01
    # below the table, temperatures are clamped onto the coldest node
    cold = tab(10.0 ** LOG_P[5], 300.0)
    assert float(cold['rho']) == pytest.approx(_field('rho', 'solid', LOG_P[5], LOG_T[0]))
    # rows whose valid range starts higher clamp onto their own first node
    assert float(tab.valid_log_t(10.0 ** LOG_P[1])[0]) == pytest.approx(LOG_T[1], abs=1e-8)
    cold_row = tab(10.0 ** LOG_P[1], 300.0)
    first = _field('rho', 'solid', LOG_P[1], LOG_T[1])
    assert float(cold_row['rho']) == pytest.approx(first, rel=1e-9)
    grid_edge = _field('rho', 'solid', LOG_P[1], LOG_T[0])
    assert abs(float(cold_row['rho']) - grid_edge) / grid_edge > 1e-3


@pytest.mark.physics_invariant
def test_high_pressure_shear_gap_filled_with_slowly_falling_ratio(tmp_path, caplog):
    """mu missing from a pressure up to the table edge (PALEOS' post-perovskite cutoff) is
    filled as K_S times the mu/K_S of the last finite node scaled by (rho/rho_last)^(-1/3);
    other NaN mu is left alone.

    The ratio is continuous at the cutoff, falls with compression and stays positive, while
    mu itself keeps rising. Hot-side NaN at low pressure (an unstable superheated solid) and
    an isolated mid-table gap do not reach the pressure edge and stay NaN.

    rho, K_S and mu rise with pressure at different rates here, so the plausible variants
    all land well outside the 1e-12 tolerance at the top row: a constant ratio, a frozen
    mu, a K_S ratio in place of the density ratio, and the ratio of the row below the
    cutoff.
    """
    import logging

    def _nan(lp, lt):
        high_p = lp > LOG_P[7] + 1e-9  # gap that runs to the pressure edge
        hot = lp < LOG_P[3] - 1e-9 and lt > LOG_T[5] + 1e-9  # superheated, low P
        mid = abs(lp - LOG_P[5]) < 1e-9 and abs(lt - LOG_T[0]) < 1e-9  # isolated gap
        return high_p or hot or mid

    table = _write(tmp_path / 's.dat', 'solid', mu_nan=_nan, p_zero=False, field=_field_slopes)
    grid = rpal.read_table(table)
    ext, filled = rpal.extend_shear_to_high_pressure(grid)
    # exactly the high-P run is filled, in every T column
    assert filled[8:].all() and not filled[:8].any()
    ratio = grid['mu'][7] / grid['K_S'][7]
    scale = (grid['rho'][8:] / grid['rho'][7]) ** (-1.0 / 3.0)
    expect = grid['K_S'][8:] * ratio * scale
    np.testing.assert_allclose(ext['mu'][8:], expect, rtol=1e-12)
    filled_ratio = ext['mu'][7:] / ext['K_S'][7:]
    assert np.all(np.diff(filled_ratio, axis=0) < 0.0) and np.all(filled_ratio > 0.0)
    assert np.all(np.diff(ext['mu'][7:], axis=0) > 0.0)  # still stiffening
    top = ext['mu'][10]
    variants = {
        'constant ratio': grid['K_S'][10] * ratio,
        'frozen mu': grid['mu'][7],
        'K_S ratio': grid['K_S'][10] * ratio * (grid['K_S'][10] / grid['K_S'][7]) ** (-1 / 3),
        'row below': grid['K_S'][10] * (grid['mu'][6] / grid['K_S'][6]) * scale[2],
    }
    for name, wrong in variants.items():
        assert np.all(np.abs(wrong - top) / top > 5e-3), name
    # other NaN mu untouched, and the parsed grid itself is not modified
    assert np.isnan(ext['mu'][0, 6]) and np.isnan(ext['mu'][5, 0])
    assert np.isnan(grid['mu'][9, 3])

    tab = rpal.PhaseTable(grid)
    with caplog.at_level(logging.WARNING, logger=rpal.log.name):
        mid = tab(10.0 ** LOG_P[6], 10.0 ** LOG_T[3])  # far from the filled rows
        assert not caplog.records
        top_q = tab(10.0 ** LOG_P[10], 10.0 ** LOG_T[3])
        tab(10.0 ** LOG_P[9], 10.0 ** LOG_T[3])
    assert float(top_q['mu']) == pytest.approx(expect[2, 3], rel=1e-9)
    assert float(mid['mu']) == pytest.approx(grid['mu'][6, 3], rel=1e-9)
    assert len(caplog.records) == 1 and 'rho^(-1/3)' in caplog.text  # warned once
    # continuous at the edge: just above the last finite row, mu stays within 1 %
    edge = tab(10.0 ** (LOG_P[7] + 1e-6), 10.0 ** LOG_T[3])
    assert float(edge['mu']) == pytest.approx(grid['mu'][7, 3], rel=1e-2)


@pytest.mark.physics_invariant
def test_solid_temperature_cap_moves_only_the_solid(tables):
    """``t_solid_max`` evaluates the crystals at min(T, cap) and leaves the melt at T.

    Below the cap nothing changes; above it the solid equals the solid at the cap (its
    density is 0.7 % higher than at the layer temperature here, far above the 1e-12
    tolerance). Caps that are NaN, zero or
    negative leave the layer uncapped.
    """
    mush = rpal.load_mush(*tables, directory=tables[0].parent / 'cache')
    pres = np.full(4, 3e10)
    temp = np.array([1500.0, 3800.0, 3800.0, 3800.0])
    cap = np.array([2500.0, 2500.0, np.nan, 0.0])
    capped = mush.endmembers(pres, temp, t_solid_max=cap)
    free = mush.endmembers(pres, temp)
    at_cap = mush.endmembers(pres[:1], np.array([2500.0]))
    for key in ('rho_sol', 'kappa_sol', 'mu_sol'):
        assert float(capped[key][0]) == pytest.approx(float(free[key][0]), rel=1e-12)
        assert float(capped[key][1]) == pytest.approx(float(at_cap[key][0]), rel=1e-12)
        np.testing.assert_allclose(capped[key][2:], free[key][2:], rtol=1e-12)
    for key in ('rho_liq', 'kappa_liq', 'mu_liq'):
        np.testing.assert_allclose(capped[key], free[key], rtol=1e-12)
    assert float(capped['rho_sol'][1]) > 1.005 * float(free['rho_sol'][1])


@pytest.mark.physics_invariant
def test_mush_returns_each_phase_from_its_own_table(tables):
    """Solid end members come from the solid table and melt end members from the liquid
    table at the same (P, T); the melt is lighter and softer than the crystals here."""
    mush = rpal.load_mush(*tables, directory=tables[0].parent / 'cache')
    pres, temp = np.array([2e9, 3e10, 8e10]), np.array([1200.0, 2500.0, 3800.0])
    em = mush.endmembers(pres, temp)
    lp, lt = np.log10(pres), np.log10(temp)
    for side, phase in (('sol', 'solid'), ('liq', 'liquid')):
        np.testing.assert_allclose(em[f'rho_{side}'], _field('rho', phase, lp, lt), rtol=1e-9)
        np.testing.assert_allclose(em[f'kappa_{side}'], _field('K_S', phase, lp, lt), rtol=1e-9)
        np.testing.assert_allclose(em[f'mu_{side}'], _field('mu', phase, lp, lt), rtol=1e-9)
    assert np.all(em['rho_liq'] < em['rho_sol'])
    assert np.all(em['mu_liq'] < 0.5 * em['mu_sol'])
    # the bulk modulus is K_S, not the K_T column written as 0.9 K_S
    assert np.all(em['kappa_sol'] > 0.95 * _field('K_S', 'solid', lp, lt))


def test_parse_cache_built_once_and_missing_table_raises(tables, monkeypatch):
    """The first load parses and caches the table; later loads read the cache file."""
    calls = []
    real = rpal.read_table
    monkeypatch.setattr(rpal, 'read_table', lambda p, dirs=None: calls.append(p) or real(p))
    cache = tables[0].parent / 'cache'
    first = rpal.load_table(tables[0], cache)
    assert rpal.cache_path(tables[0], cache).is_file() and len(calls) == 1
    again = rpal.load_table(tables[0], cache)
    assert len(calls) == 1
    np.testing.assert_array_equal(again['mu'], first['mu'])
    assert sorted(p.suffix for p in cache.iterdir()) == ['.npz']  # no temp file left
    with pytest.raises(FileNotFoundError, match='PALEOS MgSiO3'):
        rpal.load_table(tables[0].parent / 'absent.dat', cache)


def test_parse_cache_follows_a_replaced_table(tables):
    """A table rewritten in place (a new PALEOS release) gets a new cache file and its new
    values, not the grid cached from the old file at the same path."""
    import os

    cache = tables[0].parent / 'cache'
    old_path = rpal.cache_path(tables[0], cache)
    old = rpal.load_table(tables[0], cache)
    _write(tables[0], 'solid', field=_field_slopes)  # same path, other values
    st = os.stat(tables[0])
    os.utime(tables[0], ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))  # a later stamp
    new_path = rpal.cache_path(tables[0], cache)
    assert new_path != old_path
    new = rpal.load_table(tables[0], cache)
    # K_S rises with slope 0.5 in the new table against 0.3 in the old one
    expect = _field_slopes('K_S', 'solid', LOG_P[6], LOG_T[2])
    assert new['K_S'][6, 2] == pytest.approx(expect, rel=1e-9)
    assert abs(old['K_S'][6, 2] - expect) / expect > 0.05  # the old grid is not reused
    assert new_path.is_file()


def test_corrupt_or_incomplete_cache_is_rebuilt(tables, caplog):
    """A truncated cache file and one missing a field are both parsed again from the table
    and overwritten, with a warning, instead of stopping the run."""
    import logging

    cache = tables[0].parent / 'cache'
    good = rpal.load_table(tables[0], cache)
    cpath = rpal.cache_path(tables[0], cache)
    data = cpath.read_bytes()
    cpath.write_bytes(data[: len(data) // 2])  # truncated: not a valid zip archive
    with caplog.at_level(logging.WARNING, logger=rpal.log.name):
        rebuilt = rpal.load_table(tables[0], cache)
    np.testing.assert_array_equal(rebuilt['mu'], good['mu'])
    assert 'unreadable' in caplog.text
    caplog.clear()
    with open(cpath, 'wb') as fh:  # incomplete cache: no mu
        np.savez(fh, **{k: v for k, v in good.items() if k != 'mu'})
    with caplog.at_level(logging.WARNING, logger=rpal.log.name):
        rebuilt = rpal.load_table(tables[0], cache)
    np.testing.assert_array_equal(rebuilt['K_S'], good['K_S'])
    assert 'mu' in rebuilt and 'incomplete' in caplog.text
    with np.load(cpath) as data:
        assert rpal.CACHE_KEYS <= set(data.files)  # the cache was written again


def test_unwritable_cache_keeps_the_parsed_grid(tables, caplog, monkeypatch):
    """When the cache cannot be written (a read-only FWL_DATA) the parsed grid is still
    returned, with a warning; a failed write leaves no temporary file behind, and a
    written cache file is readable by other users under the usual umask."""
    import logging

    cache = tables[0].parent / 'cache'

    def _denied(path, arrays):
        raise PermissionError(13, 'Permission denied', str(path))

    monkeypatch.setattr(rpal, 'write_npz_atomic', _denied)
    with caplog.at_level(logging.WARNING, logger=rpal.log.name):
        grid = rpal.load_table(tables[0], cache)
    expect = _field('rho', 'solid', LOG_P[4], LOG_T[3])
    assert grid['rho'][4, 3] == pytest.approx(expect, rel=1e-12)
    assert 'Could not write' in caplog.text
    monkeypatch.undo()

    def _broken(fh, **arrays):
        fh.write(b'partial')
        raise OSError(28, 'No space left on device')

    monkeypatch.setattr(rpal.np, 'savez_compressed', _broken)
    target = cache / 'direct.npz'
    with pytest.raises(OSError, match='No space'):
        rpal.write_npz_atomic(target, grid)
    assert list(cache.iterdir()) == []  # neither the target nor a temporary file
    monkeypatch.undo()

    # the cache file gets the mode of a plain open() under the umask, here 0o644, not the
    # owner-only 0o600 of the temporary file, so other users of a shared FWL_DATA read it
    old = os.umask(0o022)
    try:
        rpal.write_npz_atomic(target, grid)
    finally:
        os.umask(old)
    assert stat.S_IMODE(target.stat().st_mode) == 0o644


def test_table_paths_and_cache_dir_follow_fwl_data(tmp_path, monkeypatch):
    """The tables are the PALEOS 2-phase MgSiO3 dataset under FWL_DATA, the one the
    structure and energetics modules read; $PROTEUS_RHEOLOGY_CACHE_DIR moves the cache,
    which otherwise lies under FWL_DATA."""
    import proteus.data

    asked = []

    def _dataset_dir(key, data_root):
        asked.append(key)
        return Path(data_root) / 'zalmoxis_eos' / 'EOS_PALEOS_MgSiO3'

    monkeypatch.setattr(proteus.data, 'dataset_dir', _dataset_dir)
    monkeypatch.setattr(rpal, 'resolve_fwl_data_dir', lambda: tmp_path / 'fwl')
    paths = rpal.table_paths()
    assert asked == [proteus.data.EOS_PALEOS_MGSIO3]  # not the unified or iron dataset
    root = tmp_path / 'fwl' / 'zalmoxis_eos' / 'EOS_PALEOS_MgSiO3'
    assert paths['solid'] == root / 'paleos_mgsio3_tables_pt_proteus_solid.dat'
    assert paths['liquid'] == root / 'paleos_mgsio3_tables_pt_proteus_liquid.dat'
    monkeypatch.setenv(rpal.CACHE_ENV, str(tmp_path / 'cache'))
    assert rpal.cache_dir() == tmp_path / 'cache'
    monkeypatch.delenv(rpal.CACHE_ENV)
    monkeypatch.setattr(rpal, 'resolve_fwl_data_dir', lambda: tmp_path / 'fwl')
    assert rpal.cache_dir() == tmp_path / 'fwl' / 'interior_lookup_tables' / 'rheology'


def test_table_names_are_the_downloaded_pair():
    """The reader opens the two files the data download fetches, picked by suffix, so a
    renamed pair in the download list moves the reader with it. A list without exactly one
    solid and one liquid table is refused instead of reading a stale name."""
    import proteus.utils.data as data

    assert set(rpal.TABLE_NAMES.values()) == set(data._PALEOS_2PHASE_FILES)
    assert rpal.TABLE_NAMES['solid'].endswith('_solid.dat')
    renamed = rpal._table_names(('mgsio3_v2_liquid.dat', 'mgsio3_v2_solid.dat'))
    assert renamed == {'solid': 'mgsio3_v2_solid.dat', 'liquid': 'mgsio3_v2_liquid.dat'}
    # the highres pair must not be matched by the plain suffix
    assert rpal._table_names(data._PALEOS_2PHASE_FILES) != rpal._table_names(
        data._PALEOS_2PHASE_HIGHRES_FILES + ('a_solid.dat', 'a_liquid.dat')
    )
    for bad in (('mgsio3_liquid.dat',), ('a_solid.dat', 'b_solid.dat', 'a_liquid.dat')):
        with pytest.raises(ValueError, match='one solid and one liquid'):
            rpal._table_names(bad)


def test_table_without_any_valid_node_raises(tmp_path):
    """A table whose mu is NaN everywhere cannot supply end members."""
    path = _write(tmp_path / 's.dat', 'solid', mu_nan=lambda lp, lt: True)
    with pytest.raises(ValueError, match='no node'):
        rpal.PhaseTable(rpal.read_table(path))
    assert np.all(np.isnan(rpal.read_table(path)['mu']))


def test_every_table_error_writes_the_interior_status(tmp_path, monkeypatch):
    """Each table error writes status 21 (interior model) to the run's status file before
    raising; without run directories (offline use) the same error is raised and no status
    file is written.
    """
    import proteus.data
    from proteus.utils.helper import STATUS_MISSING, ReadStatus

    ten = _write(tmp_path / 'ten.dat', 'solid', columns=10)
    blank = _write(tmp_path / 'blank.dat', 'solid', mu_nan=lambda lp, lt: True)

    def _unknown(key, data_root):
        raise KeyError(key)

    cases = [
        (ValueError, '10 columns', lambda d: rpal.read_table(ten, d)),
        (
            FileNotFoundError,
            'not found',
            lambda d: rpal.load_table(tmp_path / 'no.dat', None, d),
        ),
        (ValueError, 'no node', lambda d: rpal.PhaseTable(rpal.read_table(blank), d)),
        (ValueError, '10 columns', lambda d: rpal.load_mush(ten, ten, tmp_path / 'c', d)),
        (KeyError, 'paleos', lambda d: rpal.table_paths(d)),
    ]
    monkeypatch.setattr(proteus.data, 'dataset_dir', _unknown)
    rpal.clear_mush_cache()
    for k, (exc, msg, call) in enumerate(cases):
        out = tmp_path / f'run{k}'
        with pytest.raises(exc, match=msg):
            call({'output': str(out)})
        assert ReadStatus(out) == 21, msg  # interior model error, not generic (20)
        with pytest.raises(exc, match=msg):
            call(None)
    # offline calls leave no status file behind
    assert ReadStatus(tmp_path) == STATUS_MISSING
    # a failed load leaves nothing in the process cache, so a later call retries
    assert rpal._MUSH_CACHE == {}


@pytest.mark.physics_invariant
def test_pressure_beyond_the_table_takes_the_edge_value(tables):
    """Pressures above 100 GPa or below 1 GPa take the edge row (no extrapolation).

    At 1 TPa, one decade above the grid, a linear continuation in log10 P would give a
    rho 20 % higher than the edge row, so the clamp is resolved well above rtol.
    """
    tab = rpal.PhaseTable(rpal.read_table(tables[0]))
    lt = 0.5 * (LOG_T[2] + LOG_T[3])  # off-grid temperature
    hi = tab(1e12, 10.0**lt)
    lo = tab(1e8, 10.0**lt)
    for key in rpal.FIELDS:
        assert float(hi[key]) == pytest.approx(_field(key, 'solid', LOG_P[-1], lt), rel=1e-9)
        assert float(lo[key]) == pytest.approx(_field(key, 'solid', LOG_P[0], lt), rel=1e-9)
    beyond = _field('rho', 'solid', 12.0, lt)
    assert beyond / float(hi['rho']) - 1.0 > 0.15


@pytest.mark.physics_invariant
def test_an_empty_pressure_row_is_bridged_from_its_neighbours(tmp_path):
    """A pressure row without any valid node (mu NaN at every temperature, away from the
    high-pressure edge, so it is not extended) is dropped: a query on it, or between it and
    a neighbour, interpolates linearly between the rows on either side.

    The field is linear in log10 P, so the bridged value equals the analytic one. Keeping
    the row would give NaN on it and the value of row 6 alone just above it. A table with
    fewer than two valid rows is refused.
    """
    empty = LOG_P[5]
    path = _write(tmp_path / 's.dat', 'solid', mu_nan=lambda lp, lt: abs(lp - empty) < 1e-9)
    tab = rpal.PhaseTable(rpal.read_table(path))
    lt = 0.5 * (LOG_T[2] + LOG_T[3])
    for lp in (empty, empty + 0.05, empty - 0.15):
        got = tab(10.0**lp, 10.0**lt)
        for key in rpal.FIELDS:
            assert np.isfinite(got[key]), (lp, key)
            assert float(got[key]) == pytest.approx(_field(key, 'solid', lp, lt), rel=1e-9)
    # one step above the empty row, the row-6 value alone would be 0.6 % off
    row6 = _field('rho', 'solid', LOG_P[6], lt)
    assert abs(row6 / _field('rho', 'solid', empty + 0.05, lt) - 1.0) > 5e-3
    lo, hi = tab.valid_log_t(10.0**empty)
    assert float(lo) == pytest.approx(LOG_T[0]) and float(hi) == pytest.approx(LOG_T[-1])

    one = rpal.read_table(_write(tmp_path / 'one.dat', 'solid'))
    one['rho'][1:] = np.nan  # only the lowest pressure row keeps valid nodes
    with pytest.raises(ValueError, match='two'):
        rpal.PhaseTable(one)


@pytest.mark.parametrize('root', [None, '', 'explicit'])
def test_missing_table_directory(monkeypatch, tmp_path, root):
    """Only an empty default installation can skip the cross-check."""
    from tests.interior_energetics.test_rheology_paleos_tables import _installed_tables

    paths = {phase: tmp_path / phase for phase in ('solid', 'liquid')}
    monkeypatch.setattr(rpal, 'table_paths', lambda: paths)
    if root is None:
        monkeypatch.delenv('FWL_DATA', raising=False)
    else:
        monkeypatch.setenv('FWL_DATA', str(tmp_path) if root else '')

    assert _installed_tables() == (paths if root else None)
    paths['solid'].touch()
    assert _installed_tables() == paths
    paths['liquid'].touch()
    assert _installed_tables() == paths
