"""Unit tests for ``proteus.grid.manage``.

The grid manager is plumbing-heavy: file IO, subprocess dispatch, TOML
parsing, and a multiprocessing-driven worker loop. The tests below cover
the public surface (``Grid``, ``_thread_target``, ``grid_from_config``)
with all heavy callouts mocked. Each test pins at
least two discriminating post-state facts so that a regression which
silently no-ops one branch cannot pass.

Links:
- ``docs/How-to/testing.md``
- ``docs/Explanations/test_framework.md``
"""

from __future__ import annotations

import inspect
import logging
import os
import re
import sys
import traceback
from operator import attrgetter
from pathlib import Path
from unittest import mock

import attrs
import numpy as np
import pytest
import toml

from proteus.config import UnknownConfigKeyError, read_config_object
from proteus.grid import manage as gm
from proteus.grid.dimensions import dimension_values
from proteus.grid.manage import (
    Grid,
    _thread_target,
    grid_dimension_keys,
    grid_from_config,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

WRITTEN = ['aragog', 'spider', 'dummy']  # neither ascending nor descending


class Hashed(str):
    """A str whose hashes put a set of the WRITTEN values in another order."""

    def __hash__(self):
        return {'aragog': 3, 'spider': 2, 'dummy': 1}[str(self)]


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_proteus_dir(tmp_path, monkeypatch):
    """Redirect the module-level PROTEUS_DIR so Grid writes to tmp_path."""
    monkeypatch.setattr(gm, 'PROTEUS_DIR', str(tmp_path))
    # The Grid constructor also calls time.sleep(4.0) when wiping old output
    # and shutil.rmtree subdir; bypass those waits entirely.
    monkeypatch.setattr(gm.time, 'sleep', lambda *_args, **_kwargs: None)
    return tmp_path


@pytest.fixture
def base_config_path(tmp_path):
    """Minimal valid base config file (loadable by read_config_object)."""
    src = tmp_path / 'base.toml'
    src.write_text('# fake base config\n')
    return src


def _stub_case_config(monkeypatch, factory):
    """Use a file stub with no attrs fields for tests of grid dispatch and paths."""
    monkeypatch.setattr(gm, 'read_config_object', lambda path: factory())
    monkeypatch.setattr(gm, '_validate_case_field', lambda config, key: None)


@pytest.fixture
def grid_with_mocks(fake_proteus_dir, base_config_path, monkeypatch):
    """Construct a Grid with read_config_object and setup_logger patched.

    The Config constructor in PROTEUS does substantial validation that we
    do not want triggered here; we replace ``read_config_object`` with a
    lightweight stub via the call sites (write_config_files patches it
    locally). The Grid constructor calls ``setup_logger`` which writes to
    disk; we keep that call real because it is part of init's documented
    behavior, but anchor logging inside tmp_path.
    """
    g = Grid(
        name='unit_test_grid',
        base_config_path=str(base_config_path),
    )
    return g


# ---------------------------------------------------------------------------
# _thread_target
# ---------------------------------------------------------------------------


class TestThreadTarget:
    """Worker function dispatched by Grid.run for each grid point."""

    def test_real_run_dispatches_proteus_cli(self, monkeypatch):
        """``test=False`` invokes ``proteus start --offline --config
        <cfg>`` via ``subprocess.run`` with ``shell=False``.
        """
        recorded = {}

        def fake_run(cmd, **kwargs):
            recorded['cmd'] = cmd
            recorded['kwargs'] = kwargs

            class _R:
                returncode = 0

            return _R()

        monkeypatch.setattr(gm.subprocess, 'run', fake_run)
        monkeypatch.setattr(gm.time, 'sleep', lambda *_a, **_k: None)

        _thread_target('/tmp/case_x.toml', test=False, wait=0.01)
        # Discriminating: command must contain "proteus" AND end in the cfg.
        assert recorded['cmd'][0] == 'proteus'
        assert recorded['cmd'][-1] == '/tmp/case_x.toml'
        # shell=False is non-negotiable for safety.
        assert recorded['kwargs']['shell'] is False

    def test_test_run_uses_echo_stub(self, monkeypatch):
        """``test=True`` swaps the real CLI for a /bin/echo stub. The
        stub command must still embed the config path so log inspection
        is unambiguous.
        """
        recorded = {}
        monkeypatch.setattr(
            gm.subprocess,
            'run',
            lambda cmd, **kw: recorded.setdefault('cmd', cmd) or mock.MagicMock(returncode=0),
        )
        monkeypatch.setattr(gm.time, 'sleep', lambda *_a, **_k: None)

        _thread_target('/tmp/case_y.toml', test=True, wait=0.0)
        # Distinct from the real-run path: starts with /bin/echo, not proteus.
        assert recorded['cmd'][0] == '/bin/echo'
        # And the config path is embedded in the dummy text:
        joined = ' '.join(recorded['cmd'])
        assert '/tmp/case_y.toml' in joined

    def test_sleeps_for_wait_seconds(self, monkeypatch):
        """``_thread_target`` calls ``time.sleep(wait)`` after the
        subprocess returns, to swallow immediate-exit races.
        """
        slept = []
        monkeypatch.setattr(gm.subprocess, 'run', lambda *a, **k: mock.MagicMock())
        monkeypatch.setattr(gm.time, 'sleep', lambda s: slept.append(s))
        _thread_target('/tmp/c.toml', test=True, wait=2.5)
        # Discriminating: exactly the wait value was passed (not a default).
        assert slept == [2.5]
        # And was called at least once.
        assert len(slept) >= 1


# ---------------------------------------------------------------------------
# Grid.__init__
# ---------------------------------------------------------------------------


class TestGridInit:
    """Constructor: path layout, validation, ref-config copy."""

    def test_creates_outdir_cfgdir_logdir(self, fake_proteus_dir, base_config_path):
        """Default no-symlink construction creates outdir, cfgdir, logdir."""
        g = Grid(name='trial', base_config_path=str(base_config_path))
        assert os.path.isdir(g.outdir)
        assert os.path.isdir(g.cfgdir)
        assert os.path.isdir(g.logdir)
        # using_symlink should be False on the default branch
        assert g.using_symlink is False

    def test_strips_whitespace_in_name(self, fake_proteus_dir, base_config_path):
        """Whitespace around the grid name is stripped (path-safety)."""
        g = Grid(name='  padded_name  ', base_config_path=str(base_config_path))
        # The stripped name lives in outdir
        assert 'padded_name' in g.outdir
        # And the un-stripped variant does NOT appear (no leading spaces).
        assert ' padded_name ' not in g.outdir

    def test_raises_when_base_config_missing(self, fake_proteus_dir, tmp_path):
        """A non-existent base config path fails fast with a clear error.

        Verifies that the error fires AND that no output side effects ran
        (no output directory was created).
        """
        missing = tmp_path / 'nonexistent.toml'
        with pytest.raises(Exception, match='does not exist'):
            Grid(
                name='no_base',
                base_config_path=str(missing),
            )
        # Post-state: the failure aborts before any output dir is created.
        assert not (fake_proteus_dir / 'output' / 'no_base').exists()

    def test_raises_on_blank_symlink_dir(self, fake_proteus_dir, base_config_path):
        """A symlink target of '' or '.' is refused (path safety)."""
        with pytest.raises(Exception, match='blank path'):
            Grid(
                name='blank_link',
                base_config_path=str(base_config_path),
                symlink_dir='',
            )
        with pytest.raises(Exception, match='blank path'):
            Grid(
                name='dot_link',
                base_config_path=str(base_config_path),
                symlink_dir='.',
            )

    def test_writes_ref_config_copy(self, fake_proteus_dir, base_config_path):
        """The base config is copied bit-identically as ref_config.toml in
        the output directory; ensures reproducibility of the grid run.
        """
        g = Grid(name='copytest', base_config_path=str(base_config_path))
        copy_path = os.path.join(g.outdir, 'ref_config.toml')
        assert os.path.isfile(copy_path)
        # Bit-identical: same bytes as the source
        with open(copy_path, 'rb') as h:
            copy_bytes = h.read()
        with open(base_config_path, 'rb') as h:
            src_bytes = h.read()
        assert copy_bytes == src_bytes

    def test_copies_grid_config_when_given(self, fake_proteus_dir, base_config_path, tmp_path):
        """An optional ``grid_config`` argument triggers a copy.grid.toml
        sibling so the run can be reproduced from output alone.
        """
        gcfg = tmp_path / 'gridfile.toml'
        gcfg.write_text('use_slurm = false\n')
        g = Grid(
            name='with_gridcfg',
            base_config_path=str(base_config_path),
            grid_config=str(gcfg),
        )
        copy_path = os.path.join(g.outdir, 'copy.grid.toml')
        assert os.path.isfile(copy_path)
        # Bit-identical
        assert open(copy_path, 'rb').read() == open(gcfg, 'rb').read()

    def test_starts_with_empty_dimensions(self, fake_proteus_dir, base_config_path):
        """Initial state: zero dimensions, zero size, empty flat list."""
        g = Grid(name='empty_init', base_config_path=str(base_config_path))
        assert g.dim_names == []
        assert g.dim_param == []
        assert g.dim_avars == {}
        assert g.flat == []
        assert g.size == 0

    def test_existing_outdir_is_cleaned_no_git(
        self, fake_proteus_dir, base_config_path, monkeypatch
    ):
        """If outdir pre-exists without a .git subfolder, it is wiped and
        recreated. Construction must succeed and the new outdir is empty
        of the prior contents.
        """
        outdir = os.path.join(str(fake_proteus_dir), 'output', 'cleanup_target')
        os.makedirs(outdir)
        # Drop a sentinel file that must NOT survive the reconstruction.
        sentinel = os.path.join(outdir, 'old_file.dat')
        with open(sentinel, 'w') as h:
            h.write('stale')
        g = Grid(name='cleanup_target', base_config_path=str(base_config_path))
        # Sentinel file is gone:
        assert not os.path.exists(sentinel)
        # New outdir exists and contains ref_config.toml (proof of fresh init):
        assert os.path.isfile(os.path.join(g.outdir, 'ref_config.toml'))

    @pytest.mark.parametrize('git_name', ['.git', '.GIT', '.Git'])
    def test_refuses_to_clean_outdir_containing_git(
        self, fake_proteus_dir, base_config_path, git_name
    ):
        """Safety net: never wipe a directory containing a git repo, in any letter case.

        Verifies the error fires AND that the .git directory survives,
        i.e. the safety net actually short-circuits before rmtree runs.
        """
        outdir = os.path.join(str(fake_proteus_dir), 'output', 'has_git')
        git_dir = os.path.join(outdir, git_name)
        os.makedirs(git_dir)
        # Sentinel under .git: proves the partial wipe never ran.
        sentinel = os.path.join(git_dir, 'HEAD')
        with open(sentinel, 'w') as h:
            h.write('ref: refs/heads/main\n')
        with pytest.raises(Exception, match='Git'):
            Grid(name='has_git', base_config_path=str(base_config_path))
        # Safety net engaged: the .git tree (and its content) is untouched.
        assert os.path.isdir(git_dir)
        assert os.path.isfile(sentinel)

    @pytest.mark.parametrize('prepare', [True, False])
    @pytest.mark.parametrize('name', ['', '.', '..', '../elsewhere'])
    def test_a_name_outside_a_missing_output_folder_is_refused(
        self, fake_proteus_dir, base_config_path, name, prepare
    ):
        """With no output/ yet, the name checks refuse alone (the link check needs output/),
        in __init__ also when the output is prepared later."""
        assert not (fake_proteus_dir / 'output').exists()
        with pytest.raises(ValueError, match='must name a folder inside'):
            Grid(name=name, base_config_path=str(base_config_path), prepare_output=prepare)


# ---------------------------------------------------------------------------
# Grid.add_dimension, _get_idx
# ---------------------------------------------------------------------------


class TestGridDimensions:
    """Dimension registration and lookup."""

    def test_add_dimension_appends_to_lists(self, grid_with_mocks):
        """Adding a dimension extends dim_names, dim_param, and sets
        dim_avars to a None placeholder under the dimension name.
        """
        g = grid_with_mocks
        g.add_dimension('alpha', 'planet.mass_tot')
        assert g.dim_names == ['alpha']
        assert g.dim_param == ['planet.mass_tot']
        # Placeholder None for not-yet-set values:
        assert g.dim_avars == {'alpha': None}

    def test_add_dimension_rejects_duplicates(self, grid_with_mocks):
        """A duplicate name is refused; the second call raises."""
        g = grid_with_mocks
        g.add_dimension('alpha', 'planet.mass_tot')
        with pytest.raises(Exception, match='cannot be added twice'):
            g.add_dimension('alpha', 'planet.elements.H_budget')
        # State preserved: still exactly one dimension after the failure.
        assert len(g.dim_names) == 1

    def test_get_idx_returns_correct_index(self, grid_with_mocks):
        """``_get_idx`` returns the position of a registered name and
        raises when the name is unknown.
        """
        g = grid_with_mocks
        g.add_dimension('a', 'pa')
        g.add_dimension('b', 'pb')
        g.add_dimension('c', 'pc')
        # Discriminating: positions are 0, 1, 2 in registration order.
        assert g._get_idx('a') == 0
        assert g._get_idx('b') == 1
        assert g._get_idx('c') == 2
        # Unknown raises:
        with pytest.raises(Exception, match='is not initialised'):
            g._get_idx('zzz_missing')


# ---------------------------------------------------------------------------
# set_dimension_*
# ---------------------------------------------------------------------------


class TestSetDimension:
    """Dimension-value setters: linspace, logspace, arange, direct."""

    def test_linspace_matches_numpy(self, grid_with_mocks):
        """``set_dimension_linspace`` produces ``np.linspace`` values
        coerced to a list of Python floats.
        """
        g = grid_with_mocks
        g.add_dimension('m', 'planet.mass_tot')
        g.set_dimension_linspace('m', 0.5, 1.5, 5)
        expected = list(np.linspace(0.5, 1.5, 5))
        # Discriminating values (asymmetric, ratio carries information).
        np.testing.assert_allclose(g.dim_avars['m'], expected, rtol=1e-12)
        # And the stored type is Python float (not np.float64) - downstream
        # TOML write requires this.
        assert all(type(v) is float for v in g.dim_avars['m'])

    def test_logspace_matches_numpy(self, grid_with_mocks):
        """``set_dimension_logspace`` spans start->stop on a log axis."""
        g = grid_with_mocks
        g.add_dimension('h', 'planet.elements.H_budget')
        g.set_dimension_logspace('h', 1.0, 1000.0, 4)
        # Wrong-formula guard: linear interpolation would give [1, 334, 667, 1000];
        # log spacing gives [1, 10, 100, 1000]. Pin the middle point.
        np.testing.assert_allclose(g.dim_avars['h'], [1.0, 10.0, 100.0, 1000.0], rtol=1e-12)
        # Endpoints are exact:
        assert g.dim_avars['h'][0] == pytest.approx(1.0)
        assert g.dim_avars['h'][-1] == pytest.approx(1000.0)

    def test_arange_appends_endpoint_when_missing(self, grid_with_mocks):
        """``arange(1, 5, 1)`` natively returns [1, 2, 3, 4]; the setter
        appends the stop value so the user-facing contract is endpoint-inclusive.
        """
        g = grid_with_mocks
        g.add_dimension('e', 'planet.elements.H_budget')
        g.set_dimension_arange('e', 1.0, 5.0, 1.0)
        # Discriminating: must contain the stop value AND not duplicate it.
        assert g.dim_avars['e'][-1] == pytest.approx(5.0)
        assert g.dim_avars['e'] == [1.0, 2.0, 3.0, 4.0, 5.0]

    def test_arange_keeps_endpoint_when_already_present(self, grid_with_mocks):
        """When the native arange includes the endpoint (step divides
        evenly), the setter does NOT add a duplicate.
        """
        g = grid_with_mocks
        g.add_dimension('e', 'planet.elements.H_budget')
        # arange(0, 4, 2) -> [0, 2]; endpoint NOT included because exclusive.
        # The setter then appends to get [0, 2, 4].
        g.set_dimension_arange('e', 0.0, 4.0, 2.0)
        # Discriminating: 4.0 appears exactly once at the end.
        assert g.dim_avars['e'].count(4.0) == 1
        assert g.dim_avars['e'] == [0.0, 2.0, 4.0]

    def test_direct_dedups_and_sorts_numeric(self, grid_with_mocks):
        """Numeric ``direct`` input is de-duplicated and sorted ascending
        by default.
        """
        g = grid_with_mocks
        g.add_dimension('d', 'planet.mass_tot')
        g.set_dimension_direct('d', [3.0, 1.0, 2.0, 1.0])
        # Discriminating: duplicates removed AND sorted.
        assert g.dim_avars['d'] == [1.0, 2.0, 3.0]
        # Length reflects the deduplication
        assert len(g.dim_avars['d']) == 3

    def test_direct_keeps_the_written_order_whatever_the_string_hashes(self, grid_with_mocks):
        """The order of a string dimension numbers the cases, so it must not follow the string
        hashes, which change with the hash seed of the process; duplicates are removed at
        their first occurrence."""
        values = [Hashed(v) for v in ('aragog', 'spider', 'aragog', 'dummy')]
        assert list(set(values)) == ['dummy', 'spider', 'aragog']
        g = grid_with_mocks
        g.add_dimension('d', 'atmos_clim.module')
        g.set_dimension_direct('d', values)
        assert g.dim_avars['d'] == WRITTEN

    def test_direct_without_sort_keeps_the_written_numeric_order(self, grid_with_mocks):
        """With sort=False a numeric dimension keeps its written order, duplicates removed
        at their first occurrence; the default still sorts."""
        g = grid_with_mocks
        g.add_dimension('d', 'planet.mass_tot')
        g.set_dimension_direct('d', [3.0, 1.0, 2.0, 1.0], sort=False)
        assert g.dim_avars['d'] == [3.0, 1.0, 2.0]
        g.set_dimension_direct('d', [3.0, 1.0, 2.0, 1.0])
        assert g.dim_avars['d'] == [1.0, 2.0, 3.0]

    def test_direct_values_property(self):
        """Over strings, integers, floats with +-inf and bools: the result holds each distinct value once;
        it is sorted when the first value is not a string and sort is True, else each value
        sits in the order of its first occurrence."""
        from hypothesis import given, settings
        from hypothesis import strategies as st

        values = st.one_of(
            st.lists(st.text(), min_size=1),
            st.lists(st.integers(), min_size=1),
            st.lists(st.floats(allow_nan=False), min_size=1),
            st.lists(st.booleans(), min_size=1),
        )

        @settings(derandomize=True, max_examples=200)
        @given(values, st.booleans())
        def check(vals, sort):
            g = Grid.__new__(Grid)
            g.dim_avars = {}
            g.set_dimension_direct('d', vals, sort=sort)
            out = g.dim_avars['d']
            assert len(out) == len(set(vals)) and set(out) == set(vals)
            if sort and not isinstance(vals[0], str):
                assert out == sorted(out)
            else:
                first = [vals.index(v) for v in out]
                assert first == sorted(first)

        check()

    @pytest.mark.parametrize(
        ('values', 'cause'),
        [
            ([], 'no values'),
            ([1.0, float('nan'), 2.0], 'NaN'),
            ([1.0, 'aragog'], 'mixes strings with other values'),
            (['aragog', 1.0], 'mixes strings with other values'),
            ('aragog', 'is not a list'),
            (5, 'is not a list'),
            ([[1], [2]], 'not a real number, boolean or string'),
            ([{'x': 1}], 'not a real number, boolean or string'),
            ([complex(1, 1)], 'not a real number, boolean or string'),
            ((v for v in [2.0, 1.0]), 'is not a list'),
            ({'spider', 'aragog'}, 'is not a list'),
            (np.array(5.0), 'is not a list'),
            (np.array([[1.0], [2.0]]), 'is not a list'),
            (np.array([]), 'has no values'),
            ([np.float32('nan'), 1.0], 'holds NaN'),
            (np.array([1.0, np.nan]), 'holds NaN'),
            (['aragog', True], 'mixes strings with other values'),
            ([True, 'aragog'], 'mixes strings with other values'),
            (['aragog', np.True_], 'mixes strings with other values'),
        ],
        ids=[
            'empty',
            'nan',
            'number-first',
            'string-first',
            'string',
            'scalar',
            'nested',
            'table',
            'complex',
            'generator',
            'set',
            '0-d-array',
            '2-d-array',
            'empty-array',
            'float32-nan',
            'array-nan',
            'string-then-bool',
            'bool-then-string',
            'string-then-np-bool',
        ],
    )
    def test_direct_refuses_an_axis_it_cannot_order(self, grid_with_mocks, values, cause):
        """An empty axis, a NaN (never equal to itself, so never deduplicated or ordered), a
        mix of strings with other values, a value that is no list and an element that is no
        number, boolean or string are refused with the axis name."""
        g = grid_with_mocks
        g.add_dimension('d', 'planet.mass_tot')
        with pytest.raises(ValueError, match=f"direct dimension 'd'.*{cause}"):
            g.set_dimension_direct('d', values)
        assert g.dim_avars['d'] is None  # the axis keeps no values

    def test_direct_refuses_any_nan_or_mixed_axis_property(self):
        """Over number lists with a NaN or a string, and string lists with a NaN or a number,
        put in at any place: the axis is refused and nothing is stored, sort on or off."""
        from hypothesis import given, settings
        from hypothesis import strategies as st

        numbers = st.lists(st.one_of(st.integers(), st.floats(allow_nan=False)), min_size=1)
        cases = st.one_of(
            st.tuples(numbers, st.one_of(st.just(float('nan')), st.text())),
            st.tuples(
                st.lists(st.text(), min_size=1), st.one_of(st.just(float('nan')), st.integers())
            ),
        )

        @settings(derandomize=True, max_examples=200)
        @given(cases, st.integers(min_value=0), st.booleans())
        def check(case, where, sort):
            vals, extra = list(case[0]), case[1]
            vals.insert(where % (len(vals) + 1), extra)
            g = Grid.__new__(Grid)
            g.dim_avars = {}
            with pytest.raises(ValueError, match="direct dimension 'd'"):
                g.set_dimension_direct('d', vals, sort=sort)
            assert g.dim_avars == {}

        check()

    @pytest.mark.parametrize(
        ('values', 'expected'),
        [
            ([''], ['']),
            ([0.0], [0.0]),
            ([False], [False]),
            ((2.0, 1.0), [1.0, 2.0]),
            (np.array([3.0, 1.0, 3.0]), [1.0, 3.0]),
            ([np.int64(2), np.int64(1)], [1, 2]),
            ([np.True_, np.False_], [False, True]),
            ([float('inf'), 1.0], [1.0, float('inf')]),
        ],
        ids=['empty-string', 'zero', 'false', 'tuple', 'array', 'np-int', 'np-bool', 'inf'],
    )
    def test_direct_keeps_every_valid_axis(self, grid_with_mocks, values, expected):
        """Empty strings, zero, false, tuples, 1-D arrays, NumPy numbers and booleans and
        inf are values like any other; a boolean stays a boolean."""
        g = grid_with_mocks
        g.add_dimension('d', 'planet.mass_tot')
        g.set_dimension_direct('d', values)
        out = g.dim_avars['d']
        assert out == expected
        assert [isinstance(v, (bool, np.bool_)) for v in out] == [
            isinstance(v, bool) for v in expected
        ]


# ---------------------------------------------------------------------------
# generate, print, _get_tmpcfg
# ---------------------------------------------------------------------------


class TestGridGenerate:
    """Grid generation: cartesian product, size accounting, formatting."""

    def test_generate_empty_grid_raises(self, grid_with_mocks):
        """A Grid with no dimensions cannot be generated.

        Verifies the early-exit error AND that the failure leaves the
        empty-state invariants (size == 0, flat == []) intact.
        """
        with pytest.raises(Exception, match='Grid is empty'):
            grid_with_mocks.generate()
        # Post-state: no partial generation; both invariants hold.
        assert grid_with_mocks.size == 0
        assert grid_with_mocks.flat == []

    def test_generate_two_dim_grid_has_correct_size(self, grid_with_mocks):
        """A 3x2 cartesian product yields 6 grid points; each point is a
        dict mapping parameter name to value.
        """
        g = grid_with_mocks
        g.add_dimension('a', 'planet.mass_tot')
        g.add_dimension('b', 'planet.elements.H_budget')
        g.set_dimension_direct('a', [0.5, 1.0, 1.5])
        g.set_dimension_direct('b', [100.0, 200.0])
        g.generate()
        # Discriminating: 3 x 2 = 6 (not 5 or 3+2 = 5; not 3 alone).
        assert g.size == 6
        assert len(g.flat) == 6
        # Each grid point is a dict mapping the variable names:
        for gp in g.flat:
            assert set(gp.keys()) == {'planet.mass_tot', 'planet.elements.H_budget'}

    def test_generate_numbers_cases_in_the_written_order_of_a_string_dimension(
        self, grid_with_mocks
    ):
        """The case index of a grid point follows the written order of a string dimension,
        with the next dimension varying fastest."""
        g = grid_with_mocks
        g.add_dimension('a', 'atmos_clim.module')
        g.add_dimension('b', 'planet.mass_tot')
        values = [Hashed(v) for v in WRITTEN]
        assert list(set(values)) != WRITTEN
        g.set_dimension_direct('a', values)
        g.set_dimension_direct('b', [2.0, 1.0])
        g.generate()
        cases = [(gp['atmos_clim.module'], gp['planet.mass_tot']) for gp in g.flat]
        assert cases == [(a, b) for a in WRITTEN for b in (1.0, 2.0)]

    def test_generate_keys_map_correctly(self, grid_with_mocks):
        """The flattened grid contains every (a, b) combination exactly
        once. Equivalent to ``itertools.product(a_vals, b_vals)``.
        """
        g = grid_with_mocks
        g.add_dimension('a', 'pa')
        g.add_dimension('b', 'pb')
        g.set_dimension_direct('a', [1.0, 2.0])
        g.set_dimension_direct('b', [10.0, 20.0])
        g.generate()
        observed = {(gp['pa'], gp['pb']) for gp in g.flat}
        expected = {(1.0, 10.0), (1.0, 20.0), (2.0, 10.0), (2.0, 20.0)}
        assert observed == expected
        # And no duplicates:
        assert len(g.flat) == len(expected)

    def test_get_tmpcfg_format(self, grid_with_mocks):
        """``_get_tmpcfg`` yields a six-digit zero-padded basename in the
        cfgdir directory.
        """
        g = grid_with_mocks
        path0 = g._get_tmpcfg(0)
        path42 = g._get_tmpcfg(42)
        # Discriminating: zero-padded width = 6
        assert path0.endswith('/case_000000.toml')
        assert path42.endswith('/case_000042.toml')
        # And both live under the cfgdir
        assert g.cfgdir in path0
        assert g.cfgdir in path42

    def test_print_setup_logs_dimension_metadata(self, grid_with_mocks, caplog):
        """``print_setup`` logs the grid's dimension names, parameter
        keys, and value lists at INFO. Verifies the user-facing diagnostic.
        """
        g = grid_with_mocks
        g.add_dimension('alpha', 'planet.mass_tot')
        g.set_dimension_direct('alpha', [0.5, 1.0])
        # gm.log is set inside Grid.__init__; reuse it
        with caplog.at_level(logging.INFO, logger=gm.log.name):
            g.print_setup()
        text = ' '.join(rec.getMessage() for rec in caplog.records)
        assert 'alpha' in text
        assert 'planet.mass_tot' in text

    def test_print_grid_logs_flat_points(self, grid_with_mocks, caplog):
        """``print_grid`` prints each flattened grid point in order."""
        g = grid_with_mocks
        g.add_dimension('m', 'planet.mass_tot')
        g.set_dimension_direct('m', [0.5, 1.0])
        g.generate()
        with caplog.at_level(logging.INFO, logger=gm.log.name):
            g.print_grid()
        text = ' '.join(rec.getMessage() for rec in caplog.records)
        assert 'Flattened grid points' in text
        # Both values must appear in the log
        assert '0.5' in text
        assert '1.0' in text


# ---------------------------------------------------------------------------
# write_config_files
# ---------------------------------------------------------------------------


class TestWriteConfigFiles:
    """write_config_files: deepcopy base + set per-point attrs + write."""

    def test_writes_one_file_per_grid_point(self, grid_with_mocks, monkeypatch):
        """A 2-point grid produces exactly two config files at the
        expected ``cfgdir/case_NNNNNN.toml`` paths.
        """
        g = grid_with_mocks
        g.add_dimension('m', 'planet.mass_tot')
        g.set_dimension_direct('m', [0.5, 1.0])
        g.generate()

        # Mock read_config_object to return a stub Config-like object whose
        # write() drops a marker file containing the per-case mass.
        written_paths = []

        class _FakeConf:
            def __init__(self):
                self.params = mock.MagicMock()
                self.planet = mock.MagicMock()

            def write(self, path):
                written_paths.append(path)
                # Touch the file so cfg-existence check in run() would pass.
                with open(path, 'w') as h:
                    h.write('# fake conf\n')

        _stub_case_config(monkeypatch, _FakeConf)
        # recursive_setattr would walk the attrs object; we stub it because
        # our _FakeConf is not a Config schema.
        monkeypatch.setattr(gm, 'recursive_setattr', lambda obj, attr, val: None)
        # Avoid os.sync overhead (and platform-specific behavior).
        monkeypatch.setattr(gm.os, 'sync', lambda: None)

        g.write_config_files()
        # Discriminating: exactly 2 files, named 000000 and 000001.
        assert len(written_paths) == 2
        assert any(p.endswith('case_000000.toml') for p in written_paths)
        assert any(p.endswith('case_000001.toml') for p in written_paths)

    def test_recursive_setattr_called_for_each_param(self, grid_with_mocks, monkeypatch):
        """``recursive_setattr`` is invoked once per (grid point x
        parameter) combination with the parameter name and value pair.
        """
        g = grid_with_mocks
        g.add_dimension('m', 'planet.mass_tot')
        g.add_dimension('h', 'planet.elements.H_budget')
        g.set_dimension_direct('m', [0.5, 1.0])
        g.set_dimension_direct('h', [200.0])
        g.generate()

        recursive_calls = []

        class _FakeConf:
            def __init__(self):
                self.params = mock.MagicMock()

            def write(self, path):
                with open(path, 'w') as h:
                    h.write('')

        _stub_case_config(monkeypatch, _FakeConf)
        monkeypatch.setattr(
            gm,
            'recursive_setattr',
            lambda obj, attr, val: recursive_calls.append((attr, val)),
        )
        monkeypatch.setattr(gm.os, 'sync', lambda: None)

        g.write_config_files()
        # Discriminating: 2 grid points x 2 parameters = 4 calls.
        assert len(recursive_calls) == 4
        # Every recorded value came from one of the value lists:
        values = {v for _attr, v in recursive_calls}
        assert values == {0.5, 1.0, 200.0}

    def test_unknown_key_in_the_base_config_stops_the_grid(
        self, fake_proteus_dir, tmp_path, monkeypatch
    ):
        """A misspelled key in the base config halts the grid before any case is written.

        Per-case configs are serialised out of the structured object, so an
        unrecognised key in the base file never survives into them. Nothing
        downstream can notice it: every case config reads as clean while the
        whole grid runs on a default the user did not choose. Loading the base
        file is the only place the mistake is still visible.
        """
        import tomllib

        import tomlkit
        from helpers import PROTEUS_ROOT

        with open(PROTEUS_ROOT / 'tests' / 'grid' / 'base.toml', 'rb') as f:
            raw = tomllib.load(f)
        # Misspell the maximum time-step. Left unchecked this silently reverts
        # to the schema default for every case in the grid.
        raw['params']['dt']['maxium'] = raw['params']['dt'].pop('maximum')
        dirty = tmp_path / 'dirty_base.toml'
        with open(dirty, 'w') as f:
            tomlkit.dump(raw, f)

        monkeypatch.setattr(gm.os, 'sync', lambda: None)
        g = Grid(name='typo_base_grid', base_config_path=str(dirty))
        g.add_dimension('m', 'planet.mass_tot')
        g.set_dimension_direct('m', [0.5, 1.0])
        g.generate()

        with pytest.raises(ValueError, match='params.dt.maxium'):
            g.write_config_files()

        # No case config was written, so the grid cannot proceed on the
        # silently defaulted value.
        assert not [p for p in os.listdir(g.cfgdir) if p.startswith('case_')]

        # Edge case and discriminator: the unmodified base file writes both
        # cases, so the refusal above is caused by the misspelling and not by
        # this base config being unloadable in the first place.
        clean = tmp_path / 'clean_base.toml'
        with open(PROTEUS_ROOT / 'tests' / 'grid' / 'base.toml', 'rb') as f:
            with open(clean, 'w') as out:
                tomlkit.dump(tomllib.load(f), out)
        g2 = Grid(name='clean_base_grid', base_config_path=str(clean))
        g2.add_dimension('m', 'planet.mass_tot')
        g2.set_dimension_direct('m', [0.5, 1.0])
        g2.generate()
        g2.write_config_files()
        assert sorted(p for p in os.listdir(g2.cfgdir) if p.startswith('case_')) == [
            'case_000000.toml',
            'case_000001.toml',
        ]

    def test_a_second_held_grid_is_refused_while_one_holds_the_log(self, fake_proteus_dir):
        """Only one grid may hold the log lines at a time; after its release the loggers
        are as before and another grid may hold them."""
        from helpers import PROTEUS_ROOT

        base = str(PROTEUS_ROOT / 'tests/grid/base.toml')
        before = _log_state()
        first = Grid(name='held_a', base_config_path=base, prepare_output=False)
        try:
            with pytest.raises(RuntimeError, match='holds the log'):
                Grid(name='held_b', base_config_path=base, prepare_output=False)
        finally:
            first.release_log()
        assert _log_state() == before
        Grid(name='held_c', base_config_path=base, prepare_output=False).release_log()
        assert _log_state() == before

    @pytest.mark.parametrize(
        ('key', 'values', 'expected', 'line'),
        [
            (
                'params.out.remove_sf',
                np.array([True, False]),
                [False, True],
                'remove_sf = false',
            ),
            ('params.out.write_mod', np.array([3, 5]), [3, 5], 'write_mod = 3'),
        ],
        ids=['bool', 'int'],
    )
    def test_a_numpy_axis_is_written_as_toml_values(
        self, fake_proteus_dir, monkeypatch, key, values, expected, line
    ):
        """Axis values given as numpy scalars reach each case config as plain TOML values;
        tomlkit cannot write numpy.bool_ or numpy.int64 itself."""
        from helpers import PROTEUS_ROOT

        monkeypatch.setattr(gm.os, 'sync', lambda: None)
        g = Grid(name='np_grid', base_config_path=str(PROTEUS_ROOT / 'tests/grid/base.toml'))
        g.add_dimension('r', key)
        g.set_dimension_direct('r', values)
        g.generate()
        try:
            g.write_config_files()
        except Exception as exc:  # noqa: BLE001 -- the failure under test, made an assertion
            raise AssertionError(f'numpy axis not written: {exc!r}') from exc
        name = key.rsplit('.', 1)[1]
        cases = [getattr(read_config_object(g._get_tmpcfg(i)).params.out, name) for i in (0, 1)]
        assert cases == expected
        with open(g._get_tmpcfg(0)) as f:
            text = f.read()
        assert line in text

    def test_invalid_mass_names_the_case_and_the_key_before_write(
        self, fake_proteus_dir, monkeypatch
    ):
        """The mass check names the case and key before the grid writes the file."""
        from helpers import PROTEUS_ROOT

        monkeypatch.setattr(gm.os, 'sync', lambda: None)
        g = Grid(name='range_grid', base_config_path=str(PROTEUS_ROOT / 'tests/grid/base.toml'))
        g.add_dimension('m', 'planet.mass_tot')
        g.set_dimension_direct('m', [-1.0])
        g.generate()
        with pytest.raises(
            ValueError, match=re.escape('Grid case 0 (planet.mass_tot = -1.0): ')
        ) as err:
            g.write_config_files()
        assert not os.path.exists(g._get_tmpcfg(0))
        assert err.value.__cause__ is None and err.value.__suppress_context__

    def test_a_quoted_false_for_a_bool_field_stops_the_grid(
        self, fake_proteus_dir, monkeypatch
    ):
        """A grid axis that sets a bool field to the string ``"false"`` stops at the
        read-back of the case config, naming the field, instead of running as true; the
        same axis with ``false`` writes the case."""
        from helpers import PROTEUS_ROOT

        monkeypatch.setattr(gm.os, 'sync', lambda: None)
        base = str(PROTEUS_ROOT / 'tests' / 'grid' / 'base.toml')
        g = Grid(name='quoted_bool_grid', base_config_path=base)
        g.add_dimension('r', 'params.out.remove_sf')
        g.set_dimension_direct('r', ['false'])
        g.generate()
        with pytest.raises(ValueError, match='Grid case 0') as err:
            g.write_config_files()
        assert "params.out.remove_sf: must be true or false, got 'false'" in str(err.value)

        g2 = Grid(name='bool_grid', base_config_path=base)
        g2.add_dimension('r', 'params.out.remove_sf')
        g2.set_dimension_direct('r', [False])
        g2.generate()
        g2.write_config_files()
        case = read_config_object(os.path.join(g2.cfgdir, 'case_000000.toml'))
        assert case.params.out.remove_sf is False


# ---------------------------------------------------------------------------
# Grid.slurm_config
# ---------------------------------------------------------------------------


class TestSlurmConfig:
    """slurm_config: writes a sbatch script with the right knobs."""

    @pytest.fixture(autouse=True)
    def _no_scontrol(self, monkeypatch):
        """Give the array limit of a cluster without calling scontrol."""
        monkeypatch.setattr(gm, 'max_array_size', lambda: 1001)

    def test_packed_jobs_get_their_cores_and_the_memory_per_case(
        self, grid_with_mocks, monkeypatch
    ):
        """Five cases at two cores per job make three jobs of two cores, each core with
        the memory of one case, and max_jobs = 5 cases at a time allows two jobs."""
        g = grid_with_mocks
        g.add_dimension('m', 'planet.mass_tot')
        g.set_dimension_direct('m', [0.5, 1.0, 2.0, 3.0, 4.0])
        g.generate()
        monkeypatch.setattr(g, 'write_config_files', lambda: None)

        g.slurm_config(max_jobs=5, test_run=True, max_days=1, max_mem=3, cores_per_job=2)
        contents = Path(g.outdir, 'slurm_dispatch.sh').read_text()
        # ceil(5 / 2) = 3 jobs; 5 // 2 = 2 at a time (5 would exceed max_jobs cases)
        assert '--array=0-2%2' in contents
        assert '--cpus-per-task=2' in contents
        assert '#SBATCH --mem=6144M\n' in contents  # 2 cores x 3072 MiB for the job
        assert '--cpus-per-task=1 --mem-per-cpu=3072M' in contents  # per case step
        assert 'seq $SLURM_ARRAY_TASK_ID 3 4' in contents

    def test_array_limit_stretches_the_wall_time_by_the_waves(
        self, grid_with_mocks, monkeypatch
    ):
        """With room for only two jobs, five single-core cases need three cases per core
        in turn, so the wall time is three times max_days."""
        g = grid_with_mocks
        g.add_dimension('m', 'planet.mass_tot')
        g.set_dimension_direct('m', [0.5, 1.0, 2.0, 3.0, 4.0])
        g.generate()
        monkeypatch.setattr(g, 'write_config_files', lambda: None)
        monkeypatch.setattr(gm, 'max_array_size', lambda: 2)

        g.slurm_config(max_jobs=5, test_run=True, max_days=0.5, max_mem=3)
        contents = Path(g.outdir, 'slurm_dispatch.sh').read_text()
        assert '--array=0-1%2' in contents
        assert '--time=2160\n' in contents  # 3 waves of half a day, in minutes
        assert '--time=720\n' not in contents  # one wave

    def test_fewer_cases_at_once_than_one_job_still_allows_one_job(
        self, grid_with_mocks, monkeypatch
    ):
        """max_jobs = 4 cases at a time with 16 cores per job rounds down to no job at
        all; the throttle is raised to one job, not left at zero."""
        g = grid_with_mocks
        g.add_dimension('m', 'planet.mass_tot')
        g.set_dimension_linspace('m', 0.5, 4.0, 20)  # 20 cases make 2 jobs of 16 cores
        g.generate()
        monkeypatch.setattr(g, 'write_config_files', lambda: None)

        g.slurm_config(max_jobs=4, test_run=True, max_days=1, max_mem=1.5, cores_per_job=16)
        contents = Path(g.outdir, 'slurm_dispatch.sh').read_text()
        assert '--array=0-1%1\n' in contents
        assert '--array=0-1%0' not in contents  # max_jobs // cores_per_job

    def test_idle_cores_are_reported_and_the_layout_kept(
        self, grid_with_mocks, monkeypatch, caplog
    ):
        """20 cases on 16 cores per job leave 37.5 % of the cores idle: slurm_config logs
        a warning and still writes the same 2 jobs of 16 cores."""
        g = grid_with_mocks
        g.add_dimension('m', 'planet.mass_tot')
        g.set_dimension_linspace('m', 0.5, 4.0, 20)
        g.generate()
        monkeypatch.setattr(g, 'write_config_files', lambda: None)

        with caplog.at_level(logging.WARNING, logger='fwl.proteus.grid.slurm'):
            g.slurm_config(
                max_jobs=32, test_run=True, max_days=1, max_mem=1.5, cores_per_job=16
            )
        contents = Path(g.outdir, 'slurm_dispatch.sh').read_text()
        assert '--array=0-1%2\n' in contents
        assert '--cpus-per-task=16\n' in contents
        idle = [r.getMessage() for r in caplog.records if r.name == 'fwl.proteus.grid.slurm']
        assert len(idle) == 1
        assert '37.5% of their cores and memory idle' in idle[0]

    def test_slurm_script_contents_test_run(self, grid_with_mocks, monkeypatch, tmp_path):
        """``slurm_config(..., test_run=True)`` writes a slurm_dispatch.sh
        with the echo-stub command. The SBATCH array bound matches size.
        """
        g = grid_with_mocks
        g.add_dimension('m', 'planet.mass_tot')
        g.set_dimension_direct('m', [0.5, 1.0])
        g.generate()

        # write_config_files is called inside slurm_config; stub its
        # internals like the test above.
        class _FakeConf:
            def __init__(self):
                self.params = mock.MagicMock()

            def write(self, path):
                with open(path, 'w') as h:
                    h.write('')

        _stub_case_config(monkeypatch, _FakeConf)
        monkeypatch.setattr(gm, 'recursive_setattr', lambda *a, **k: None)
        monkeypatch.setattr(gm.os, 'sync', lambda: None)

        g.slurm_config(max_jobs=4, test_run=True, max_days=2, max_mem=8)
        slurm_path = os.path.join(g.outdir, 'slurm_dispatch.sh')
        assert os.path.isfile(slurm_path)
        contents = Path(slurm_path).read_text()
        # Discriminating: test_run picks the echo stub, not the real CLI.
        assert '/bin/echo' in contents
        assert 'proteus start' not in contents
        # SBATCH array goes 0 to size-1; with size=2 that is 0-1.
        assert '--array=0-1' in contents
        # max_days propagated:
        assert '--time=2880\n' in contents  # 2 days in minutes
        # max_mem propagated, converted from GB to MB: 8 GB is 8192 MB
        assert '#SBATCH --mem=8192M\n' in contents

    def test_slurm_script_converts_non_integer_days_and_memory(
        self, grid_with_mocks, monkeypatch
    ):
        """A non-integer allocation of 1.5 days and 2.5 GB is written as the Slurm time
        2160 minutes and the memory 2560M, not truncated to whole days or whole GB."""
        g = grid_with_mocks
        g.add_dimension('m', 'planet.mass_tot')
        g.set_dimension_direct('m', [0.5, 1.0])
        g.generate()

        class _FakeConf:
            def __init__(self):
                self.params = mock.MagicMock()

            def write(self, path):
                with open(path, 'w') as h:
                    h.write('')

        _stub_case_config(monkeypatch, _FakeConf)
        monkeypatch.setattr(gm, 'recursive_setattr', lambda *a, **k: None)
        monkeypatch.setattr(gm.os, 'sync', lambda: None)

        g.slurm_config(max_jobs=4, test_run=True, max_days=1.5, max_mem=2.5)
        contents = Path(g.outdir, 'slurm_dispatch.sh').read_text()
        # 1.5 days is 2160 minutes; 2.5 GB is 2.5 * 1024 = 2560 MB
        assert '--time=2160\n' in contents
        assert '#SBATCH --mem=2560M\n' in contents
        # Truncating to whole days or whole GB would give these instead
        assert '--time=1440\n' not in contents
        assert '#SBATCH --mem=2048M\n' not in contents

    def test_slurm_script_real_run_uses_proteus(self, grid_with_mocks, monkeypatch):
        """When ``test_run=False`` the dispatch command is the real CLI."""
        g = grid_with_mocks
        g.add_dimension('m', 'planet.mass_tot')
        g.set_dimension_direct('m', [0.5])
        g.generate()

        class _FakeConf:
            def __init__(self):
                self.params = mock.MagicMock()

            def write(self, path):
                with open(path, 'w') as h:
                    h.write('')

        _stub_case_config(monkeypatch, _FakeConf)
        monkeypatch.setattr(gm, 'recursive_setattr', lambda *a, **k: None)
        monkeypatch.setattr(gm.os, 'sync', lambda: None)

        g.slurm_config(max_jobs=1, test_run=False, max_days=1, max_mem=4)
        slurm_path = os.path.join(g.outdir, 'slurm_dispatch.sh')
        contents = Path(slurm_path).read_text()
        # Discriminating against the test_run branch:
        assert 'proteus start --offline --config' in contents
        assert '/bin/echo' not in contents

    def test_max_jobs_capped_at_grid_size(self, grid_with_mocks, monkeypatch):
        """``max_jobs`` cannot exceed the number of grid points; the
        array bound reflects the capped value implicitly via size-1.
        """
        g = grid_with_mocks
        g.add_dimension('m', 'planet.mass_tot')
        g.set_dimension_direct('m', [0.5, 1.0])  # size = 2
        g.generate()

        class _FakeConf:
            def __init__(self):
                self.params = mock.MagicMock()

            def write(self, path):
                with open(path, 'w') as h:
                    h.write('')

        _stub_case_config(monkeypatch, _FakeConf)
        monkeypatch.setattr(gm, 'recursive_setattr', lambda *a, **k: None)
        monkeypatch.setattr(gm.os, 'sync', lambda: None)

        # Caller asks for 99 jobs but only 2 points exist.
        g.slurm_config(max_jobs=99, test_run=True, max_days=1, max_mem=4)
        slurm_path = os.path.join(g.outdir, 'slurm_dispatch.sh')
        contents = Path(slurm_path).read_text()
        # Discriminating: throttle is 2 (the size), not 99.
        assert '%2' in contents
        assert '%99' not in contents

    def test_slurm_script_omits_jax_cache_by_default(self, grid_with_mocks, monkeypatch):
        """Without the opt-in the script writes no JAX cache environment, so the
        default behaviour is unchanged and no cache is created on disk.
        """
        g = grid_with_mocks
        g.add_dimension('m', 'planet.mass_tot')
        g.set_dimension_direct('m', [0.5, 1.0])
        g.generate()

        class _FakeConf:
            def __init__(self):
                self.params = mock.MagicMock()

            def write(self, path):
                with open(path, 'w') as h:
                    h.write('')

        _stub_case_config(monkeypatch, _FakeConf)
        monkeypatch.setattr(gm, 'recursive_setattr', lambda *a, **k: None)
        monkeypatch.setattr(gm.os, 'sync', lambda: None)

        g.slurm_config(max_jobs=2, test_run=True, max_days=1, max_mem=4)
        contents = Path(g.outdir, 'slurm_dispatch.sh').read_text()
        # No cache env vars at all on the default path.
        assert 'JAX_COMPILATION_CACHE_DIR' not in contents
        assert 'JAX_COMPILATION_CACHE_MAX_SIZE' not in contents
        # The dispatch body is still emitted, so this is a real script.
        assert 'seq $SLURM_ARRAY_TASK_ID' in contents

    def test_slurm_script_includes_bounded_jax_cache_when_enabled(
        self, grid_with_mocks, monkeypatch
    ):
        """With the opt-in enabled the script turns on the persistent cache
        under the grid output directory AND pins the LRU size bound. A
        regression that enabled the cache without the bound, the failure mode
        that filled the filesystem, would fail this test.
        """
        g = grid_with_mocks
        g.add_dimension('m', 'planet.mass_tot')
        g.set_dimension_direct('m', [0.5, 1.0])
        g.generate()

        class _FakeConf:
            def __init__(self):
                self.params = mock.MagicMock()

            def write(self, path):
                with open(path, 'w') as h:
                    h.write('')

        _stub_case_config(monkeypatch, _FakeConf)
        monkeypatch.setattr(gm, 'recursive_setattr', lambda *a, **k: None)
        monkeypatch.setattr(gm.os, 'sync', lambda: None)

        g.slurm_config(max_jobs=2, test_run=True, max_days=1, max_mem=4, jax_cache=True)
        contents = Path(g.outdir, 'slurm_dispatch.sh').read_text()
        expected_dir = os.path.join(g.outdir, 'jax_cache')
        # Cache directory lives under the grid outdir (self-contained).
        assert f'export JAX_COMPILATION_CACHE_DIR={expected_dir}' in contents
        # The LRU size bound MUST be present: an unbounded cache (no max-size)
        # is exactly the regression that filled scratch. 80 GiB in bytes.
        assert 'export JAX_COMPILATION_CACHE_MAX_SIZE=85899345920' in contents
        # Trivial compiles are kept out so the cache holds only what is costly.
        assert 'export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1' in contents
        assert 'export JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=4096' in contents
        # The work loop still follows the env block.
        assert 'seq $SLURM_ARRAY_TASK_ID' in contents


# ---------------------------------------------------------------------------
# Grid.run
# ---------------------------------------------------------------------------


class _ImmediateDoneProcess:
    """Stand-in for multiprocessing.Process that completes instantly.

    The Grid.run loop polls ``is_alive``; the first poll returns True (so
    the process is counted in run_count and then transitions to "exited"),
    the next returns False so the case is marked done.
    """

    def __init__(self, *_args, target=None, args=(), **_kwargs):
        self._target = target
        self._args = args
        self._calls = 0
        self.started = False
        self.joined = False
        self.closed = False

    def start(self):
        self.started = True
        # Actually invoke the target (no fork, immediate).
        if self._target is not None:
            self._target(*self._args)

    def is_alive(self):
        # Treat as dead immediately after start
        return False

    def join(self):
        self.joined = True

    def close(self):
        self.closed = True


class TestGridRun:
    """Grid.run end-to-end with subprocess and multiprocessing mocked."""

    def test_run_with_test_run_dispatches_each_point(self, grid_with_mocks, monkeypatch):
        """``run(test_run=True)`` writes configs, starts a Process per
        point, and joins each one. Sleep waits are stubbed.
        """
        g = grid_with_mocks
        g.add_dimension('m', 'planet.mass_tot')
        g.set_dimension_direct('m', [0.5, 1.0])
        g.generate()

        # write_config_files: stub out heavy bits, but leave the file
        # touches so the cfgexists check passes.
        class _FakeConf:
            def __init__(self):
                self.params = mock.MagicMock()

            def write(self, path):
                with open(path, 'w') as h:
                    h.write('# fake\n')

        _stub_case_config(monkeypatch, _FakeConf)
        monkeypatch.setattr(gm, 'recursive_setattr', lambda *a, **k: None)
        monkeypatch.setattr(gm.os, 'sync', lambda: None)

        # Replace multiprocessing.Process with our instant stand-in.
        instances = []

        def _factory(*args, **kwargs):
            inst = _ImmediateDoneProcess(*args, **kwargs)
            instances.append(inst)
            return inst

        monkeypatch.setattr(gm.multiprocessing, 'Process', _factory)
        # Subprocess invoked by _thread_target via the test echo stub
        monkeypatch.setattr(gm.subprocess, 'run', lambda *a, **k: mock.MagicMock())
        monkeypatch.setattr(gm.time, 'sleep', lambda *a, **k: None)

        g.run(num_threads=2, test_run=True, check_interval=0.01)
        # Discriminating: one Process instance per grid point and each
        # was started.
        assert len(instances) == 2
        assert all(inst.started for inst in instances)

    def test_run_threads_capped_at_grid_size(self, grid_with_mocks, monkeypatch):
        """A caller asking for 64 threads on a 2-point grid uses at most
        2 worker slots; behavior is documented and protects against
        oversubscription.
        """
        g = grid_with_mocks
        g.add_dimension('m', 'planet.mass_tot')
        g.set_dimension_direct('m', [0.5, 1.0])  # 2 points
        g.generate()

        class _FakeConf:
            def __init__(self):
                self.params = mock.MagicMock()

            def write(self, path):
                with open(path, 'w') as h:
                    h.write('')

        _stub_case_config(monkeypatch, _FakeConf)
        monkeypatch.setattr(gm, 'recursive_setattr', lambda *a, **k: None)
        monkeypatch.setattr(gm.os, 'sync', lambda: None)
        monkeypatch.setattr(gm.subprocess, 'run', lambda *a, **k: mock.MagicMock())
        monkeypatch.setattr(gm.time, 'sleep', lambda *a, **k: None)

        instances = []
        monkeypatch.setattr(
            gm.multiprocessing,
            'Process',
            lambda *a, **k: instances.append(_ImmediateDoneProcess(*a, **k)) or instances[-1],
        )

        # Asking for 64 threads but only 2 points exist
        g.run(num_threads=64, test_run=True, check_interval=0.01)
        # Process count still == size (grid points). Threading cap is
        # internal to scheduling, but each point still gets exactly one
        # process instance.
        assert len(instances) == 2
        # All eventually started:
        assert all(i.started for i in instances)

    def test_run_raises_when_cfg_file_missing(self, grid_with_mocks, monkeypatch):
        """If write_config_files is bypassed (so no per-case file
        exists), the run loop's existence check fires within a few
        seconds and raises with a clear message.
        """
        g = grid_with_mocks
        g.add_dimension('m', 'planet.mass_tot')
        g.set_dimension_direct('m', [0.5])
        g.generate()

        # Stub write_config_files to do nothing so cfgexists fails.
        monkeypatch.setattr(g, 'write_config_files', lambda: None)
        monkeypatch.setattr(gm.time, 'sleep', lambda *a, **k: None)
        # Avoid mp.Process creation
        monkeypatch.setattr(gm.multiprocessing, 'Process', _ImmediateDoneProcess)

        with pytest.raises(Exception, match='Config file could not be found'):
            g.run(num_threads=1, test_run=True, check_interval=0.01)
        # Post-state: the expected cfg path never materialised (proof that
        # the run failed for the documented reason, not some other path).
        assert not os.path.exists(g._get_tmpcfg(0))

    def test_run_marks_cases_without_a_final_status_as_died(self, grid_with_mocks, monkeypatch):
        """After all children exit, a case whose status still reads running, whose status
        file is empty, or that never wrote one (it stopped before `Proteus.start`, #778)
        gets status 25; a completed case keeps its code, and a missing file in the first
        case does not stop the check of the cases after it."""
        g = grid_with_mocks
        g.add_dimension('m', 'planet.mass_tot')
        g.set_dimension_direct('m', [0.5, 1.0, 2.0, 3.0])
        g.generate()
        monkeypatch.setattr(g, 'write_config_files', lambda: None)
        for i in range(g.size):
            with open(g._get_tmpcfg(i), 'w') as h:
                h.write('# fake\n')

        # Case 0 leaves nothing, case 1 a running status, case 2 an empty file, case 3 done.
        written = {1: '1\nRunning\n', 2: '', 3: '13\nCompleted (target time)\n'}

        def _child(command, **_kwargs):
            i = int(os.path.basename(command[-1]).removesuffix('.toml').split('_')[1])
            if i in written:
                case_dir = os.path.join(g.outdir, g.CONFIG_BASENAME % i)
                os.makedirs(case_dir, exist_ok=True)
                with open(os.path.join(case_dir, 'status'), 'w') as h:
                    h.write(written[i])
            return mock.MagicMock(returncode=1)

        monkeypatch.setattr(gm.subprocess, 'run', _child)
        monkeypatch.setattr(gm.time, 'sleep', lambda *a, **k: None)
        monkeypatch.setattr(gm.multiprocessing, 'Process', _ImmediateDoneProcess)

        g.run(num_threads=2, test_run=False, check_interval=0.01)

        def _status(i):
            path = os.path.join(g.outdir, g.CONFIG_BASENAME % i, 'status')
            with open(path) as h:
                return h.read().splitlines()

        assert [_status(i)[0] for i in range(4)] == ['25', '25', '25', '13']
        assert _status(0)[1] == 'Error (died, or exit requested by user)'
        assert _status(3)[1] == 'Completed (target time)'


# ---------------------------------------------------------------------------
# grid_from_config
# ---------------------------------------------------------------------------


def _log_state():
    """Handlers, level and propagation of the fwl logger and the grid manager's logger."""
    return [
        (lg.handlers[:], lg.level, lg.propagate) for lg in (logging.getLogger('fwl'), gm.log)
    ]


def _valid_grid(proteus_dir, monkeypatch, **dimensions):
    """A grid file over tests/grid/base.toml whose run only writes the case configs."""
    from helpers import PROTEUS_ROOT

    (proteus_dir / 'base.toml').write_text(
        (PROTEUS_ROOT / 'tests' / 'grid' / 'base.toml').read_text()
    )
    monkeypatch.setattr(Grid, 'run', lambda self, *a, **k: self.write_config_files())
    monkeypatch.setattr(gm.os, 'sync', lambda: None)
    dims = dimensions or {'planet.mass_tot': {'method': 'direct', 'values': [1.0, 0.5]}}
    return _write_grid_toml(proteus_dir / 'g.toml', dimensions=dims)


def _write_grid_toml(path, **overrides):
    """Helper: write a minimal valid .grid.toml at ``path``."""
    body = {
        'output': overrides.get('output', 'unit_grid'),
        'symlink': overrides.get('symlink', ''),
        'use_slurm': overrides.get('use_slurm', False),
        'max_jobs': overrides.get('max_jobs', 2),
        'max_days': overrides.get('max_days', 1),
        'max_mem': overrides.get('max_mem', 3),
        'ref_config': overrides.get('ref_config', 'base.toml'),
    }
    body.update(overrides.get('dimensions', {}))
    path.write_text(toml.dumps(body))
    return path


class TestGridFromConfig:
    """grid_from_config: TOML parse + Grid build + dispatch wiring."""

    @pytest.mark.parametrize(
        ('table', 'reason'),
        [
            ({'method': 'BOGUS_METHOD', 'values': [0.5]}, 'whose method is not one of'),
            ({'method': 'linspace', 'start': 1.0, 'stop': 2.0}, 'without a key its method'),
            ({'method': 'direct'}, 'without a key its method reads'),
        ],
    )
    def test_bad_dimension_table_keeps_the_old_output(self, fake_proteus_dir, table, reason):
        """A bad method or a missing method key stops the grid before the old output
        directory is removed."""
        (fake_proteus_dir / 'base.toml').write_text('# base\n')
        old = fake_proteus_dir / 'output' / 'unit_grid' / 'case_000000' / 'runtime_helpfile.csv'
        old.parent.mkdir(parents=True)
        old.write_text('kept\n')
        grid_path = _write_grid_toml(
            fake_proteus_dir / 'g.toml', dimensions={'planet.mass_tot': table}
        )
        with pytest.raises(UnknownConfigKeyError, match=reason) as exc:
            grid_from_config(str(grid_path), test_run=True, check_interval=0.0)
        assert '"planet.mass_tot"' in str(exc.value)
        assert old.read_text() == 'kept\n'

    @pytest.mark.parametrize('mode_first', [True, False])
    def test_a_grid_lists_the_core_temperature_law_in_any_order(
        self, fake_proteus_dir, monkeypatch, mode_first
    ):
        """The mode of the core temperature law can come before or after its exponent and
        pressure shift [Pa]; a grid that leaves the mode at 'exact' stops."""
        section = 'interior_energetics.aragog.core_module.'
        mode = {section + 'adiabat_mode': {'method': 'direct', 'values': ['power_law']}}
        numbers = {
            section + 'adiabat_pressure_shift': {'method': 'direct', 'values': [0.0, 7e9]},
            section + 'adiabat_exponent': {'method': 'direct', 'values': [0.3]},
        }
        dimensions = {**mode, **numbers} if mode_first else {**numbers, **mode}
        path = _valid_grid(fake_proteus_dir, monkeypatch, **dimensions)
        grid_from_config(str(path), test_run=True, check_interval=0.0)
        cores = [
            read_config_object(file).interior_energetics.aragog.core_module
            for file in (fake_proteus_dir / 'output/unit_grid/cfgs').glob('*.toml')
        ]
        assert {c.adiabat_pressure_shift for c in cores} == {0.0, 7e9}
        assert all((c.adiabat_mode, c.adiabat_exponent) == ('power_law', 0.3) for c in cores)

        path = _valid_grid(fake_proteus_dir, monkeypatch, **numbers)
        with pytest.raises(ValueError, match="needs adiabat_mode = 'power_law'"):
            grid_from_config(str(path), test_run=True, check_interval=0.0)

    @pytest.mark.parametrize(
        ('table', 'match'),
        [
            ({'plot_ecfd': True}, 'Unknown key'),
            ({'style': 'midnight'}, 'style'),
            ({'colormap': 'batlowK_rr'}, 'colour map'),
        ],
        ids=['misspelt_key', 'unknown_style', 'misspelt_colour_map'],
    )
    def test_bad_post_processing_table_stops_the_grid_at_launch(
        self, fake_proteus_dir, monkeypatch, table, match
    ):
        """A misspelt [post_processing] key or value stops `proteus grid` before the
        grid is built (no Grid, no output folder), not only `grid-analyse` after the
        grid has run; a valid table lets the grid start.
        """
        (fake_proteus_dir / 'base.toml').write_text('# base\n')
        grid_path = _write_grid_toml(
            fake_proteus_dir / 'g.toml',
            dimensions={'post_processing': table, 'planet.mass_tot': _DIM},
        )
        built = mock.MagicMock(return_value=mock.MagicMock(size=1))
        monkeypatch.setattr(gm, 'Grid', built)
        with pytest.raises(ValueError, match=match):
            grid_from_config(str(grid_path), test_run=True, check_interval=0.0)
        assert built.call_count == 0
        assert not (fake_proteus_dir / 'output' / 'unit_grid').exists()
        _write_grid_toml(
            grid_path,
            dimensions={'post_processing': {'style': 'dark'}, 'planet.mass_tot': _DIM},
        )
        grid_from_config(str(grid_path), test_run=True, check_interval=0.0)
        assert built.call_count == 1

    @pytest.mark.parametrize(
        ('values', 'reason'),
        [
            ([], 'has no values'),
            ([1.0, float('nan')], 'holds NaN'),
            ('aragog', 'is not a list'),
            (5, 'is not a list'),
            ([[1], [2]], 'not a real number, boolean or string'),
            ({'x': 1.0}, 'is not a list'),
        ],
        ids=['empty', 'nan', 'string', 'scalar', 'nested', 'inline-table'],
    )
    def test_bad_direct_values_keep_the_old_output(self, fake_proteus_dir, values, reason):
        """A direct axis the grid cannot build stops the grid at load, named by its key and
        the grid file, before the old output directory is removed."""
        (fake_proteus_dir / 'base.toml').write_text('# base\n')
        old = fake_proteus_dir / 'output' / 'unit_grid' / 'case_000000' / 'runtime_helpfile.csv'
        old.parent.mkdir(parents=True)
        old.write_text('kept\n')
        grid_path = _write_grid_toml(
            fake_proteus_dir / 'g.toml',
            dimensions={'planet.mass_tot': {'method': 'direct', 'values': values}},
        )
        with pytest.raises(ValueError, match=reason) as exc:
            grid_from_config(str(grid_path), test_run=True, check_interval=0.0)
        assert '"planet.mass_tot"' in str(exc.value) and str(grid_path) in str(exc.value)
        assert old.read_text() == 'kept\n'

    def test_bad_second_direct_axis_keeps_the_old_output(self, fake_proteus_dir):
        """A bad direct axis after a valid one stops the grid at load, named by its own key,
        before the old output directory is removed."""
        (fake_proteus_dir / 'base.toml').write_text('# base\n')
        old = fake_proteus_dir / 'output' / 'unit_grid' / 'case_000000' / 'runtime_helpfile.csv'
        old.parent.mkdir(parents=True)
        old.write_text('kept\n')
        grid_path = _write_grid_toml(
            fake_proteus_dir / 'g.toml',
            dimensions={
                'planet.mass_tot': {'method': 'direct', 'values': [1.0, 2.0]},
                'orbit.semimajoraxis': {'method': 'direct', 'values': [0.1, float('nan')]},
            },
        )
        with pytest.raises(ValueError, match='holds NaN, which') as exc:
            grid_from_config(str(grid_path), test_run=True, check_interval=0.0)
        assert '"orbit.semimajoraxis"' in str(exc.value) and str(grid_path) in str(exc.value)
        assert '"planet.mass_tot"' not in str(exc.value)
        assert old.read_text() == 'kept\n'

    def test_relative_symlink_rejected(self, fake_proteus_dir):
        """Non-absolute ``symlink`` path is refused with RuntimeError.

        Verifies the early-exit AND that no output dir was created on
        the bogus relative path.
        """
        base_path = fake_proteus_dir / 'base.toml'
        base_path.write_text('# base\n')
        grid_path = fake_proteus_dir / 'g.toml'
        _write_grid_toml(
            grid_path,
            symlink='relative/path',  # not absolute
        )
        with pytest.raises(RuntimeError, match='absolute'):
            grid_from_config(str(grid_path), test_run=True, check_interval=0.0)
        # Post-state: the relative path was never created (no side effects).
        assert not (fake_proteus_dir / 'relative' / 'path').exists()

    def test_auto_folder_name_is_grid_prefixed(self, fake_proteus_dir, monkeypatch):
        """When ``output = "auto"``, the generated folder name starts
        with the ``grid_`` prefix and embeds a timestamp + hex suffix.
        """
        base_path = fake_proteus_dir / 'base.toml'
        base_path.write_text('# base\n')
        grid_path = fake_proteus_dir / 'g.toml'
        _write_grid_toml(
            grid_path,
            output='auto',
            dimensions={
                'planet.mass_tot': {
                    'method': 'direct',
                    'values': [0.5],
                },
            },
        )

        # Capture the Grid construction to inspect its name.
        captured = {}
        orig_init = Grid.__init__

        def _capture_init(self, name, base_config_path, **kw):
            captured['name'] = name
            return orig_init(self, name, base_config_path, **kw)

        monkeypatch.setattr(Grid, '__init__', _capture_init)
        # Stub dispatch so the test does not actually try to run a grid.
        monkeypatch.setattr(Grid, 'run', lambda self, *a, **k: None)
        monkeypatch.setattr(Grid, 'slurm_config', lambda self, *a, **k: None)
        _stub_case_config(monkeypatch, mock.MagicMock)
        monkeypatch.setattr(gm, 'recursive_setattr', lambda *a, **k: None)
        monkeypatch.setattr(gm.os, 'sync', lambda: None)

        grid_from_config(str(grid_path), test_run=True, check_interval=0.0)
        # Discriminating: name starts with 'grid_' and is more than 8 chars
        # long (prefix + timestamp + hex token).
        assert captured['name'].startswith('grid_')
        assert len(captured['name']) > 8

    def test_use_slurm_branch_calls_slurm_config(self, fake_proteus_dir, monkeypatch):
        """``use_slurm = true`` routes through ``Grid.slurm_config`` and
        does NOT call ``Grid.run``.
        """
        base_path = fake_proteus_dir / 'base.toml'
        base_path.write_text('# base\n')
        grid_path = fake_proteus_dir / 'g.toml'
        _write_grid_toml(
            grid_path,
            use_slurm=True,
            dimensions={
                'planet.mass_tot': {
                    'method': 'direct',
                    'values': [0.5],
                },
            },
        )

        call_record = {'run': 0, 'slurm': 0}
        monkeypatch.setattr(
            Grid,
            'run',
            lambda self, *a, **k: call_record.__setitem__('run', call_record['run'] + 1),
        )
        monkeypatch.setattr(
            Grid,
            'slurm_config',
            lambda self, *a, **k: call_record.__setitem__('slurm', call_record['slurm'] + 1),
        )
        _stub_case_config(monkeypatch, mock.MagicMock)
        monkeypatch.setattr(gm, 'recursive_setattr', lambda *a, **k: None)
        monkeypatch.setattr(gm.os, 'sync', lambda: None)

        grid_from_config(str(grid_path), test_run=True, check_interval=0.0)
        # Discriminating: slurm path taken, run path NOT taken.
        assert call_record['slurm'] == 1
        assert call_record['run'] == 0

    @pytest.mark.parametrize('key', ['use_slurm', 'jax_cache'])
    @pytest.mark.parametrize('value', ['false', 1, 0.0], ids=['string', 'int', 'float'])
    def test_a_grid_setting_that_is_not_a_bool_is_refused(
        self, fake_proteus_dir, monkeypatch, key, value
    ):
        """A quoted ``"false"``, a ``1`` or a ``0.0`` for use_slurm or jax_cache stops the
        grid with the key and the grid file named, before the old output directory is
        removed, instead of reading ``"false"`` as true."""
        (fake_proteus_dir / 'base.toml').write_text('# base\n')
        old = fake_proteus_dir / 'output' / 'unit_grid' / 'case_000000' / 'runtime_helpfile.csv'
        old.parent.mkdir(parents=True)
        old.write_text('kept\n')
        grid_path = _write_grid_toml(
            fake_proteus_dir / 'g.toml',
            dimensions={key: value, 'planet.mass_tot': {'method': 'direct', 'values': [0.5]}},
        )
        calls = []
        monkeypatch.setattr(Grid, 'run', lambda self, *a, **k: calls.append('run'))
        monkeypatch.setattr(Grid, 'slurm_config', lambda self, *a, **k: calls.append('slurm'))
        with pytest.raises(
            ValueError, match=f'{key} must be true or false, got {value!r}'
        ) as exc:
            grid_from_config(str(grid_path), test_run=True, check_interval=0.0)
        assert str(grid_path) in str(exc.value)
        assert calls == []
        assert old.is_file() and old.read_text() == 'kept\n'

    @pytest.mark.parametrize(
        ('extra', 'expected'),
        [({}, False), ({'jax_cache': True}, True), ({'jax_cache': False}, False)],
        ids=['absent', 'true', 'false'],
    )
    def test_jax_cache_reaches_the_slurm_script_as_written(
        self, fake_proteus_dir, monkeypatch, extra, expected
    ):
        """jax_cache = true or false reaches slurm_config as written; an absent key is false."""
        (fake_proteus_dir / 'base.toml').write_text('# base\n')
        grid_path = _write_grid_toml(
            fake_proteus_dir / 'g.toml',
            use_slurm=True,
            dimensions={**extra, 'planet.mass_tot': {'method': 'direct', 'values': [0.5]}},
        )
        calls = []
        monkeypatch.setattr(Grid, 'slurm_config', lambda self, *a, **k: calls.append(k))
        _stub_case_config(monkeypatch, mock.MagicMock)
        monkeypatch.setattr(gm, 'recursive_setattr', lambda *a, **k: None)
        monkeypatch.setattr(gm.os, 'sync', lambda: None)
        grid_from_config(str(grid_path), test_run=True, check_interval=0.0)
        assert len(calls) == 1
        assert calls[0]['jax_cache'] is expected

    @pytest.mark.parametrize(
        ('extra', 'expected'),
        [({}, 1), ({'cores_per_job': 16}, 16)],
        ids=['absent', 'one-eighth-rome-node'],
    )
    def test_cores_per_job_reaches_the_slurm_script(
        self, fake_proteus_dir, monkeypatch, extra, expected
    ):
        """cores_per_job reaches slurm_config as written; an absent key is one core."""
        (fake_proteus_dir / 'base.toml').write_text('# base\n')
        grid_path = _write_grid_toml(
            fake_proteus_dir / 'g.toml',
            use_slurm=True,
            dimensions={**extra, 'planet.mass_tot': {'method': 'direct', 'values': [0.5]}},
        )
        calls = []
        monkeypatch.setattr(Grid, 'slurm_config', lambda self, *a, **k: calls.append(k))
        _stub_case_config(monkeypatch, mock.MagicMock)
        monkeypatch.setattr(gm, 'recursive_setattr', lambda *a, **k: None)
        monkeypatch.setattr(gm.os, 'sync', lambda: None)
        grid_from_config(str(grid_path), test_run=True, check_interval=0.0)
        assert len(calls) == 1
        assert calls[0]['cores_per_job'] == expected

    @pytest.mark.parametrize(
        'value', [0, -16, 1.5, True, '16'], ids=['zero', 'negative', 'float', 'bool', 'string']
    )
    def test_a_cores_per_job_that_is_not_a_positive_integer_is_refused(
        self, fake_proteus_dir, monkeypatch, value
    ):
        """A cores_per_job below 1 or not an integer stops the grid with the key and the
        grid file named, before the old output is removed and before any dispatch."""
        (fake_proteus_dir / 'base.toml').write_text('# base\n')
        old = fake_proteus_dir / 'output' / 'unit_grid' / 'case_000000' / 'runtime_helpfile.csv'
        old.parent.mkdir(parents=True)
        old.write_text('kept\n')
        grid_path = _write_grid_toml(
            fake_proteus_dir / 'g.toml',
            use_slurm=True,
            dimensions={
                'cores_per_job': value,
                'planet.mass_tot': {'method': 'direct', 'values': [0.5]},
            },
        )
        calls = []
        monkeypatch.setattr(Grid, 'run', lambda self, *a, **k: calls.append('run'))
        monkeypatch.setattr(Grid, 'slurm_config', lambda self, *a, **k: calls.append('slurm'))
        with pytest.raises(ValueError, match='cores_per_job must be an integer of at least 1'):
            grid_from_config(str(grid_path), test_run=True, check_interval=0.0)
        assert calls == []
        assert old.read_text() == 'kept\n'

    @pytest.mark.parametrize(
        ('key', 'value', 'reason'),
        [
            ('params.out.remove_sf', 'false', "must be true or false, got 'false'"),
            ('interior_energetics.module', 'aragogg', "'module' must be in ("),
            ('planet.mass_tot', -1.0, "'mass_tot' must be > 0: -1.0"),
        ],
        ids=['quoted-bool', 'enum', 'out-of-range'],
    )
    def test_a_refused_axis_value_keeps_the_old_output(
        self, fake_proteus_dir, monkeypatch, key, value, reason
    ):
        """A grid axis value the config refuses stops the grid before the old output is
        removed, names the case and the key, and leaves no cfgs/, logs/ or check folder."""
        from helpers import PROTEUS_ROOT

        (fake_proteus_dir / 'base.toml').write_text(
            (PROTEUS_ROOT / 'tests' / 'grid' / 'base.toml').read_text()
        )
        old = fake_proteus_dir / 'output' / 'unit_grid' / 'case_000000' / 'runtime_helpfile.csv'
        old.parent.mkdir(parents=True)
        old.write_text('kept\n')
        grid_path = _write_grid_toml(
            fake_proteus_dir / 'g.toml',
            dimensions={key: {'method': 'direct', 'values': [value]}},
        )
        calls = []
        monkeypatch.setattr(Grid, 'run', lambda self, *a, **k: calls.append('run'))
        monkeypatch.setattr(Grid, 'slurm_config', lambda self, *a, **k: calls.append('slurm'))
        monkeypatch.setattr(gm.os, 'sync', lambda: None)
        before = _log_state()
        with pytest.raises(ValueError, match='Grid case 0') as exc:
            grid_from_config(str(grid_path), test_run=True, check_interval=0.0)
        assert f'Grid case 0 ({key} = {value!r}): ' in str(exc.value)
        assert reason in str(exc.value) and 'Attribute(' not in str(exc.value)
        assert _log_state() == before
        assert old.is_file() and old.read_text() == 'kept\n'
        assert sorted(os.listdir(old.parents[1])) == ['case_000000']
        assert os.listdir(fake_proteus_dir / 'output') == ['unit_grid']
        assert calls == []

    @pytest.mark.parametrize(
        'axis, sources, warn',
        [
            ('outgas.fO2_shift_IW', None, True),
            ('outgas.fO2_shift_IW', ['user_constant'], False),
            ('outgas.fO2_shift_IW', ['user_constant', 'from_O_budget'], True),
            ('planet.mass_tot', None, False),
        ],
    )
    def test_grid_warns_once_for_starting_offset(
        self, fake_proteus_dir, monkeypatch, caplog, axis, sources, warn
    ):
        """Report a sweep of the starting offset once, even in a mixed grid."""
        dims = {axis: {'method': 'direct', 'values': [1.0, 2.0]}}
        if sources:
            dims['planet.fO2_source'] = {'method': 'direct', 'values': sources}
        grid_path = _valid_grid(fake_proteus_dir, monkeypatch, **dims)
        grid_from_config(str(grid_path), test_run=True)
        output = fake_proteus_dir / 'output' / 'unit_grid'
        assert len(list((output / 'cfgs').glob('case_*.toml'))) == 2 * len(sources or [None])
        messages = [
            line
            for line in (output / 'manager.log').read_text().splitlines()
            if 'outgas.fO2_shift_IW' in line and 'starting offset' in line
        ]
        assert len(messages) == int(warn)
        if warn:
            assert 'from_O_budget' in messages[0]
            assert any(
                r.levelno == logging.WARNING and r.getMessage() in messages[0]
                for r in caplog.records
                if r.name == gm.log.name
            )

    def test_a_valid_grid_builds_each_case_once_and_logs_its_setup(
        self, fake_proteus_dir, monkeypatch
    ):
        """A valid grid writes each case config once, numbered in axis order, leaves no
        check folder, and manager.log holds the setup lines it held before the check."""
        from helpers import PROTEUS_ROOT

        (fake_proteus_dir / 'base.toml').write_text(
            (PROTEUS_ROOT / 'tests' / 'grid' / 'base.toml').read_text()
        )
        grid_path = _write_grid_toml(
            fake_proteus_dir / 'g.toml',
            dimensions={'planet.mass_tot': {'method': 'direct', 'values': [1.0, 0.5]}},
        )
        sets = []
        real_setattr = gm.recursive_setattr
        monkeypatch.setattr(
            gm, 'recursive_setattr', lambda o, k, v: sets.append(v) or real_setattr(o, k, v)
        )
        monkeypatch.setattr(Grid, 'run', lambda self, *a, **k: self.write_config_files())
        monkeypatch.setattr(gm.os, 'sync', lambda: None)
        grid_from_config(str(grid_path), test_run=True, check_interval=0.0)
        outdir = fake_proteus_dir / 'output' / 'unit_grid'
        assert sets == [0.5, 1.0]
        assert sorted(os.listdir(outdir / 'cfgs')) == ['case_000000.toml', 'case_000001.toml']
        masses = [read_config_object(outdir / 'cfgs' / f'case_00000{i}.toml') for i in (0, 1)]
        assert [c.planet.mass_tot for c in masses] == [0.5, 1.0]
        assert os.listdir(fake_proteus_dir / 'output') == ['unit_grid']
        logged = (outdir / 'manager.log').read_text()
        lines = (
            "Grid 'unit_grid' initialised empty",
            "Added new dimension 'param_000'",
            'Grid configuration',
            'Generating parameter grid',
            'Flattened grid points',
            'Writing config files',
        )
        assert all(line in logged for line in lines), logged
        assert [logged.index(line) for line in lines] == sorted(logged.index(x) for x in lines)

    @pytest.mark.parametrize('name', ['sub/grid', 'grid/'])
    def test_a_grid_name_with_a_slash_runs_and_leaves_no_check_folder(
        self, fake_proteus_dir, monkeypatch, name
    ):
        """An output name with a slash builds its cases as it did before the check, and no
        check folder stays behind anywhere under output/."""
        body = toml.load(_valid_grid(fake_proteus_dir, monkeypatch))
        body['output'] = name
        grid_path = fake_proteus_dir / 'g.toml'
        grid_path.write_text(toml.dumps(body))
        try:
            grid_from_config(str(grid_path), test_run=True, check_interval=0.0)
        except OSError as exc:  # the failure under test, made an assertion
            raise AssertionError(f'grid {name!r} did not run: {exc!r}') from exc
        cfgs = fake_proteus_dir / 'output' / name.rstrip('/') / 'cfgs'
        assert sorted(os.listdir(cfgs)) == ['case_000000.toml', 'case_000001.toml']
        left = [d for d, _, _ in os.walk(fake_proteus_dir / 'output') if '-check-' in d]
        assert left == []

    def test_config_loader_lines_reach_manager_log_in_order(
        self, fake_proteus_dir, monkeypatch
    ):
        """A line the config loader logs while a case is read back reaches manager.log after
        'Writing config files', as it did when the cases were written after the log existed."""
        grid_path = _valid_grid(fake_proteus_dir, monkeypatch)
        real = gm.read_config_object
        loader_log = logging.getLogger('fwl.proteus.config._config')

        def read(path):
            loader_log.warning('LOADERNOTE %s', os.path.basename(str(path)))
            return real(path)

        monkeypatch.setattr(gm, 'read_config_object', read)
        grid_from_config(str(grid_path), test_run=True, check_interval=0.0)
        logged = (fake_proteus_dir / 'output' / 'unit_grid' / 'manager.log').read_text()
        assert 'LOADERNOTE case_000001.toml' in logged
        assert logged.index('Writing config files') < logged.index('LOADERNOTE case_000000')

    def test_the_setup_lines_reach_manager_log_after_an_earlier_quiet_logger(
        self, fake_proteus_dir, monkeypatch
    ):
        """The held setup lines reach manager.log even when the grid logger answered INFO as
        disabled earlier in the process (the logging module caches that answer)."""
        grid_path = _valid_grid(fake_proteus_dir, monkeypatch)
        fwl = logging.getLogger('fwl')
        level = fwl.level
        fwl.setLevel(logging.WARNING)
        try:
            gm.log.info('dropped while fwl is at WARNING')
            grid_from_config(str(grid_path), test_run=True, check_interval=0.0)
        finally:
            fwl.setLevel(level)
        logged = (fake_proteus_dir / 'output' / 'unit_grid' / 'manager.log').read_text()
        assert "Added new dimension 'param_000'" in logged
        assert 'Flattened grid points' in logged

    def test_a_refused_case_after_valid_ones_is_named_by_its_index(
        self, fake_proteus_dir, monkeypatch
    ):
        """A refused value on the third case is reported as case 2 with its key and value."""
        grid_path = _valid_grid(
            fake_proteus_dir,
            monkeypatch,
            **{
                'interior_energetics.module': {
                    'method': 'direct',
                    'values': ['aragog', 'spider', 'aragogg'],
                }
            },
        )
        with pytest.raises(ValueError) as exc:
            grid_from_config(str(grid_path), test_run=True, check_interval=0.0)
        assert "Grid case 2 (interior_energetics.module = 'aragogg'): " in str(exc.value)
        assert not (fake_proteus_dir / 'output' / 'unit_grid').exists()

    def test_a_git_folder_in_the_old_output_stops_after_the_check_and_cleans_up(
        self, fake_proteus_dir, monkeypatch
    ):
        """An old output holding a Git repository is refused after the check; the check
        folder is removed, the old output stays and the loggers are as before."""
        grid_path = _valid_grid(fake_proteus_dir, monkeypatch)
        git = fake_proteus_dir / 'output' / 'unit_grid' / '.git'
        git.mkdir(parents=True)
        before = _log_state()
        with pytest.raises(Exception, match='contains a Git repository'):
            grid_from_config(str(grid_path), test_run=True, check_interval=0.0)
        assert git.is_dir()
        assert os.listdir(fake_proteus_dir / 'output') == ['unit_grid']
        assert _log_state() == before

    def test_a_case_refused_at_read_back_names_the_case_not_a_missing_file(
        self, fake_proteus_dir, monkeypatch
    ):
        """A case that is refused only when it is read back names its index, its values
        and the loader's reason, and points at no cfgs/ or check-folder path, since the
        refused grid keeps the old output."""
        (fake_proteus_dir / 'base.toml').write_text(
            'config_version = "3.4"\n[interior_energetics]\nmodule = "aragog"\n'
        )
        old = fake_proteus_dir / 'output' / 'unit_grid' / 'cfgs' / 'kept'
        old.parent.mkdir(parents=True)
        old.write_text('kept\n')
        key = 'interior_energetics.aragog.top_cell_dt_rel_dT_solid'
        grid_path = _write_grid_toml(
            fake_proteus_dir / 'g.toml', dimensions={key: {'method': 'direct', 'values': [0.1]}}
        )
        monkeypatch.setattr(gm.os, 'sync', lambda: None)
        with pytest.raises(ValueError) as exc:
            grid_from_config(str(grid_path), test_run=True, check_interval=0.0)
        message = str(exc.value)
        assert f'Grid case 0 ({key} = 0.1): ' in message
        assert 'must be <= top_cell_dt_rel_dT' in message and 'case_000000.toml' in message
        assert '.grid-check-' not in message and str(old.parent) not in message
        assert '.grid-check-' not in ''.join(traceback.format_exception(exc.value))
        assert old.read_text() == 'kept\n'

    @pytest.mark.parametrize(
        ('fwl_level', 'handler_level'),
        [(logging.WARNING, logging.NOTSET), (logging.INFO, logging.WARNING)],
        ids=['logger-at-warning', 'handler-at-warning'],
    )
    def test_a_refused_grid_passes_on_only_the_lines_the_old_log_would_take(
        self, fake_proteus_dir, monkeypatch, fwl_level, handler_level
    ):
        """After a refusal the held lines go to the restored handlers only where the
        restored logger level and the handler level let them through, as they would have
        without the hold: the INFO setup lines stay out, a loader WARNING gets in."""
        grid_path = _valid_grid(
            fake_proteus_dir,
            monkeypatch,
            **{'planet.mass_tot': {'method': 'direct', 'values': [0.5, -1.0]}},
        )
        real = gm.read_config_object
        loader_log = logging.getLogger('fwl.proteus.config._config')
        monkeypatch.setattr(
            gm, 'read_config_object', lambda p: loader_log.warning('LOADERNOTE') or real(p)
        )

        class Catch(logging.Handler):
            def emit(self, record):
                caught.append(record)

        caught, fwl = [], logging.getLogger('fwl')
        saved = (fwl.handlers[:], fwl.level)
        fwl.handlers, handler = [], Catch(level=handler_level)
        fwl.addHandler(handler)
        fwl.setLevel(fwl_level)
        try:
            with pytest.raises(ValueError, match='Grid case 0'):
                grid_from_config(str(grid_path), test_run=True, check_interval=0.0)
        finally:
            fwl.handlers = saved[0]
            fwl.setLevel(saved[1])
        assert [r.levelno for r in caught if r.levelno < logging.WARNING] == []
        assert 'LOADERNOTE' in [r.getMessage() for r in caught]

    @pytest.mark.parametrize('name', ['', '.', '..', '../elsewhere'])
    def test_a_grid_name_outside_the_output_folder_is_refused_before_removal(
        self, fake_proteus_dir, monkeypatch, name
    ):
        """A grid name that is output/ itself or reaches above it is refused before anything
        is removed, so other grids' output stays."""
        body = toml.load(_valid_grid(fake_proteus_dir, monkeypatch))
        body['output'] = name
        grid_path = fake_proteus_dir / 'g.toml'
        grid_path.write_text(toml.dumps(body))
        keep = fake_proteus_dir / 'output' / 'other_grid' / 'keep'
        keep.parent.mkdir(parents=True)
        keep.write_text('kept\n')
        before = _log_state()
        with pytest.raises(Exception) as exc:  # another type fails the assert below
            grid_from_config(str(grid_path), test_run=True, check_interval=0.0)
        assert exc.type is ValueError and 'must name a folder inside' in str(exc.value), exc
        assert keep.read_text() == 'kept\n'
        assert _log_state() == before

    @pytest.mark.parametrize(
        'target',
        [
            'output',
            'output/elsewhere',
            'proteus',
            'proteus-input',
            'proteus-src',
            'home',
            'home-parent',
            'link-to-output',
        ],
    )
    def test_a_symlink_folder_that_would_remove_other_data_is_refused(
        self, fake_proteus_dir, tmp_path_factory, monkeypatch, target
    ):
        """A symlink folder inside the PROTEUS folder (output/, input/, src/), or that is
        PROTEUS_DIR, HOME or above either, is refused before anything is removed, also when
        it is reached through a link; files in output/, a sibling grid and input/ stay."""
        outside = tmp_path_factory.mktemp('outside')  # not inside the fake PROTEUS folder
        home = outside / 'home'
        home.mkdir()
        monkeypatch.setenv('HOME', str(home))
        out = fake_proteus_dir / 'output'
        (out / 'other_grid').mkdir(parents=True)
        (fake_proteus_dir / 'input').mkdir()
        kept = [out / 'keep', out / 'other_grid' / 'keep', fake_proteus_dir / 'input' / 'keep']
        for path in kept:
            path.write_text('kept\n')
        link = outside / 'link'
        link.symlink_to(out)
        folder = {
            'output': out,
            'output/elsewhere': out / 'elsewhere',
            'proteus': fake_proteus_dir,
            'proteus-input': fake_proteus_dir / 'input',
            'proteus-src': fake_proteus_dir / 'src',
            'home': home,
            'home-parent': outside,
            'link-to-output': link,
        }[target]
        body = toml.load(_valid_grid(fake_proteus_dir, monkeypatch))
        body['symlink'] = str(folder)
        grid_path = fake_proteus_dir / 'g.toml'
        grid_path.write_text(toml.dumps(body))
        with pytest.raises(Exception) as exc:  # another type fails the assert below
            grid_from_config(str(grid_path), test_run=True, check_interval=0.0)
        assert exc.type is ValueError and 'symlink folder' in str(exc.value), exc
        assert [path.read_text() for path in kept] == ['kept\n'] * 3

    def test_a_relative_symlink_folder_is_judged_by_where_it_resolves(
        self, fake_proteus_dir, monkeypatch
    ):
        """Grid resolves a relative symlink folder before judging it, so a relative path to
        PROTEUS/output is refused and a file in output/ stays."""
        from helpers import PROTEUS_ROOT

        keep = fake_proteus_dir / 'output' / 'keep'
        keep.parent.mkdir(parents=True)
        keep.write_text('kept\n')
        monkeypatch.chdir(fake_proteus_dir)
        with pytest.raises(Exception) as exc:  # another type fails the assert below
            Grid(
                name='rel_grid',
                base_config_path=str(PROTEUS_ROOT / 'tests/grid/base.toml'),
                symlink_dir='output',
            )
        assert exc.type is ValueError and 'symlink folder' in str(exc.value), exc
        assert keep.read_text() == 'kept\n'

    @pytest.mark.parametrize(
        'target', ['output-target', 'grid-in-target', 'above-target', 'grid-via-output']
    )
    def test_a_symlink_folder_in_a_linked_output_folder_is_refused(
        self, fake_proteus_dir, tmp_path_factory, monkeypatch, target
    ):
        """With output/ a link to scratch storage (the cluster setup), a symlink folder that
        is that storage, a grid in it, a folder above it or a grid reached through output/
        is refused, so the other grids there stay."""
        outside = tmp_path_factory.mktemp('outside')
        (outside / 'home').mkdir()
        monkeypatch.setenv('HOME', str(outside / 'home'))
        storage = outside / 'scratch' / 'proteus_output'
        keep = storage / 'other_grid' / 'keep'
        keep.parent.mkdir(parents=True)
        keep.write_text('kept\n')
        body = toml.load(_valid_grid(fake_proteus_dir, monkeypatch))
        (fake_proteus_dir / 'output').symlink_to(storage)
        body['symlink'] = str(
            {
                'output-target': storage,
                'grid-in-target': storage / 'other_grid',
                'above-target': storage.parent,
                'grid-via-output': fake_proteus_dir / 'output' / 'other_grid',
            }[target]
        )
        grid_path = fake_proteus_dir / 'g.toml'
        grid_path.write_text(toml.dumps(body))
        with pytest.raises(Exception) as exc:  # another type fails the assert below
            grid_from_config(str(grid_path), test_run=True, check_interval=0.0)
        assert exc.type is ValueError and 'symlink folder' in str(exc.value), exc
        assert keep.read_text() == 'kept\n'

    @pytest.mark.parametrize('target', ['home', 'proteus-output'])
    def test_a_case_variant_of_a_protected_folder_is_refused(
        self, fake_proteus_dir, base_config_path, tmp_path_factory, monkeypatch, target
    ):
        """On a case-insensitive file system (macOS) a folder spelt in another case is the
        same folder, so HOME or PROTEUS/output in upper case is refused and its files stay."""
        outside = tmp_path_factory.mktemp('outside')
        home = outside / 'home'
        home.mkdir()
        if not os.path.exists(str(home).upper()):
            pytest.skip(f'case-sensitive file system: {str(home).upper()} is another folder')
        monkeypatch.setenv('HOME', str(home))
        folder = {'home': home, 'proteus-output': fake_proteus_dir / 'output'}[target]
        folder.mkdir(exist_ok=True)
        (folder / 'keep').write_text('kept\n')
        with pytest.raises(Exception) as exc:  # another type fails the assert below
            Grid('g', str(base_config_path), symlink_dir=str(folder).upper())
        assert exc.type is ValueError and 'symlink folder' in str(exc.value), exc
        assert (folder / 'keep').read_text() == 'kept\n'

    @pytest.mark.parametrize('target', ['home-scratch', 'home-scratch-upper', 'output-sibling'])
    def test_a_symlink_folder_beside_the_protected_ones_is_accepted(
        self, fake_proteus_dir, base_config_path, tmp_path_factory, monkeypatch, target
    ):
        """A scratch folder in HOME, in any case, and a sibling of the storage output/ links
        to (/scratch/$USER/mygrid beside /scratch/$USER/proteus_output) stay usable."""
        outside = tmp_path_factory.mktemp('outside')
        home = outside / 'home'
        home.mkdir()
        monkeypatch.setenv('HOME', str(home))
        storage = outside / 'scratch' / 'proteus_output'
        storage.mkdir(parents=True)
        (fake_proteus_dir / 'output').symlink_to(storage)
        folder = {
            'home-scratch': str(home / 'scratch_grid'),
            'home-scratch-upper': str(home / 'SCRATCH_GRID'),
            'output-sibling': str(storage.parent / 'mygrid'),
        }[target]
        g = Grid('g', str(base_config_path), symlink_dir=folder, prepare_output=False)
        g.release_log()
        assert g.symlink_dir == folder
        guarded = str(storage if target == 'output-sibling' else home)
        with pytest.raises(Exception) as exc:  # another type fails the assert below
            Grid('g', str(base_config_path), symlink_dir=guarded, prepare_output=False)
        assert exc.type is ValueError and 'symlink folder' in str(exc.value), exc

    @pytest.mark.parametrize('state', ['live', 'dangling'])
    def test_an_old_output_link_is_unlinked_and_its_target_kept(
        self, fake_proteus_dir, base_config_path, tmp_path_factory, monkeypatch, state
    ):
        """An old output folder that is a link (left by a grid with a symlink folder) is
        unlinked, not followed: the folder it points to keeps its files."""
        monkeypatch.setattr(gm, 'setup_logger', lambda **_k: None)
        target = tmp_path_factory.mktemp('old_storage')
        (target / 'keep').write_text('kept\n')
        (fake_proteus_dir / 'output').mkdir()
        link = fake_proteus_dir / 'output' / 'g'
        link.symlink_to(target if state == 'live' else target / 'gone')
        try:
            g = Grid('g', str(base_config_path))
        except Exception as exc:  # noqa: BLE001 -- a raise here is a test failure
            pytest.fail(f'old output link not replaced: {exc!r}')
        assert not os.path.islink(g.outdir.rstrip('/')) and os.path.isdir(g.outdir)
        assert sorted(os.listdir(target)) == ['keep']

    def test_a_grid_name_through_a_link_in_output_is_refused(
        self, fake_proteus_dir, base_config_path, tmp_path_factory
    ):
        """A grid name whose parent is a link out of output/ would remove a folder outside
        it, so it is refused and that folder keeps its files."""
        elsewhere = tmp_path_factory.mktemp('elsewhere')
        keep = elsewhere / 'sub' / 'keep'
        keep.parent.mkdir()
        keep.write_text('kept\n')
        (fake_proteus_dir / 'output').mkdir()
        (fake_proteus_dir / 'output' / 'lnk').symlink_to(elsewhere)
        with pytest.raises(Exception) as exc:  # another type fails the assert below
            Grid('lnk/sub', str(base_config_path))
        assert exc.type is ValueError and 'must name a folder inside' in str(exc.value), exc
        assert keep.read_text() == 'kept\n'

    def test_the_symlink_folder_is_checked_again_before_removal(
        self, fake_proteus_dir, base_config_path, tmp_path_factory, monkeypatch
    ):
        """prepare_output checks the symlink folder again, so a folder that became HOME's
        parent after the grid was set up is refused there and keeps its files."""
        outside = tmp_path_factory.mktemp('outside')
        folder = outside / 'store'
        folder.mkdir()
        (folder / 'keep').write_text('kept\n')
        monkeypatch.setenv('HOME', str(outside / 'home'))
        g = Grid('g', str(base_config_path), symlink_dir=str(folder), prepare_output=False)
        (folder / 'home').mkdir()
        monkeypatch.setenv('HOME', str(folder / 'home'))
        try:
            with pytest.raises(Exception) as exc:  # another type fails the assert below
                g.prepare_output()
        finally:
            g.release_log()
        assert exc.type is ValueError and 'symlink folder' in str(exc.value), exc
        assert (folder / 'keep').read_text() == 'kept\n'

    @pytest.mark.parametrize('held', ['grid-file', 'base-config'])
    def test_a_symlink_folder_holding_the_grid_inputs_is_refused(
        self, fake_proteus_dir, tmp_path_factory, monkeypatch, held
    ):
        """A symlink folder that holds the grid file or the base config is refused, since
        emptying it would remove the inputs of the grid itself."""
        from helpers import PROTEUS_ROOT

        outside = tmp_path_factory.mktemp('outside')
        monkeypatch.setenv('HOME', str(tmp_path_factory.mktemp('home')))
        inputs = outside / 'inputs'
        inputs.mkdir()
        base = inputs / 'base.toml'
        base.write_text((PROTEUS_ROOT / 'tests' / 'grid' / 'base.toml').read_text())
        grid_file = inputs / 'g.toml'
        grid_file.write_text('')
        folder = inputs if held == 'grid-file' else outside
        if held == 'base-config':
            grid_file = outside.parent / f'{outside.name}-g.toml'
            grid_file.write_text('')
        with pytest.raises(Exception) as exc:  # another type fails the assert below
            Grid('g', str(base), symlink_dir=str(folder), grid_config=str(grid_file))
        assert exc.type is ValueError and 'symlink folder' in str(exc.value), exc
        assert base.is_file() and grid_file.is_file()

    @pytest.mark.parametrize('under', ['home', 'proteus'])
    def test_a_dot_dot_after_a_link_is_judged_as_the_folder_it_removes(
        self, fake_proteus_dir, base_config_path, tmp_path_factory, monkeypatch, under
    ):
        """A symlink folder L/.. with L linking elsewhere names the folder that holds L, the
        one the grid would empty, so under HOME or PROTEUS_DIR it is refused."""
        outside = tmp_path_factory.mktemp('outside')
        home = outside / 'home'
        home.mkdir()
        monkeypatch.setenv('HOME', str(home))
        (outside / 'else' / 'deep').mkdir(parents=True)
        parent = {'home': home, 'proteus': fake_proteus_dir}[under]
        (parent / 'keep').write_text('kept\n')
        (parent / 'L').symlink_to(outside / 'else' / 'deep')
        with pytest.raises(Exception) as exc:  # another type fails the assert below
            Grid('g', str(base_config_path), symlink_dir=str(parent / 'L' / '..'))
        assert exc.type is ValueError and 'symlink folder' in str(exc.value), exc
        assert (parent / 'keep').read_text() == 'kept\n'

    @pytest.mark.parametrize('state', ['new', 'old'])
    def test_symlink_mode_links_the_output_to_the_symlink_folder(
        self, fake_proteus_dir, base_config_path, tmp_path_factory, monkeypatch, state
    ):
        """With a symlink folder, new or holding old files, the grid output is a link to it
        and the grid writes its files there."""
        outside = tmp_path_factory.mktemp('outside')
        home = outside / 'home'
        home.mkdir()
        monkeypatch.setenv('HOME', str(home))
        folder = home / 'scratch_grid'
        if state == 'old':
            folder.mkdir()
            (folder / 'old').write_text('old\n')
        try:
            Grid('g', str(base_config_path), symlink_dir=str(folder))
        except Exception as exc:  # noqa: BLE001 -- a raise here is a test failure
            pytest.fail(f'symlink mode failed: {exc!r}')
        out = fake_proteus_dir / 'output' / 'g'
        assert out.is_symlink() and os.path.samefile(out, folder)
        assert (folder / 'ref_config.toml').is_file() and not (folder / 'old').exists()

    @pytest.mark.parametrize('target', ['root', 'in-root', 'above-root'])
    def test_the_run_output_root_is_protected(
        self, fake_proteus_dir, base_config_path, tmp_path_factory, monkeypatch, target
    ):
        """With PROTEUS_OUTPUT_PATH set, where every run writes, a symlink folder that is that
        root, lies in it or holds it is refused and the runs there keep their files."""
        outside = tmp_path_factory.mktemp('outside')
        (outside / 'home').mkdir()
        monkeypatch.setenv('HOME', str(outside / 'home'))
        root = outside / 'scratch' / 'proteus_output'
        keep = root / 'run1' / 'keep'
        keep.parent.mkdir(parents=True)
        keep.write_text('kept\n')
        monkeypatch.setenv('PROTEUS_OUTPUT_PATH', str(root))
        folder = {'root': root, 'in-root': root / 'run1', 'above-root': root.parent}[target]
        with pytest.raises(Exception) as exc:  # another type fails the assert below
            Grid('g', str(base_config_path), symlink_dir=str(folder))
        assert exc.type is ValueError and 'symlink folder' in str(exc.value), exc
        assert keep.read_text() == 'kept\n'

    def test_a_sibling_of_the_run_output_root_is_accepted(
        self, fake_proteus_dir, base_config_path, tmp_path_factory, monkeypatch
    ):
        """A folder beside the PROTEUS_OUTPUT_PATH root stays usable as a symlink folder."""
        outside = tmp_path_factory.mktemp('outside')
        (outside / 'home').mkdir()
        monkeypatch.setenv('HOME', str(outside / 'home'))
        root = outside / 'scratch' / 'proteus_output'
        root.mkdir(parents=True)
        monkeypatch.setenv('PROTEUS_OUTPUT_PATH', str(root))
        folder = str(root.parent / 'mygrid')
        g = Grid('g', str(base_config_path), symlink_dir=folder, prepare_output=False)
        g.release_log()
        assert g.symlink_dir == folder
        with pytest.raises(Exception) as exc:  # another type fails the assert below
            Grid('g', str(base_config_path), symlink_dir=str(root), prepare_output=False)
        assert exc.type is ValueError and 'symlink folder' in str(exc.value), exc

    @pytest.mark.parametrize('old', [True, False])
    def test_the_grid_name_is_checked_again_before_removal(
        self, fake_proteus_dir, base_config_path, tmp_path_factory, old
    ):
        """prepare_output checks the grid name again, so a link made in output/ after the
        grid was set up takes neither the removal nor the new output out of output/."""
        victim = tmp_path_factory.mktemp('victim')
        if old:
            (victim / 'b').mkdir()
            (victim / 'b' / 'keep').write_text('kept\n')
        before = sorted(str(f.relative_to(victim)) for f in victim.rglob('*'))
        (fake_proteus_dir / 'output').mkdir()
        g = Grid('a/b', str(base_config_path), prepare_output=False)
        (fake_proteus_dir / 'output' / 'a').symlink_to(victim)
        try:
            with pytest.raises(Exception) as exc:  # another type fails the assert below
                g.prepare_output()
        finally:
            g.release_log()
        assert exc.type is ValueError and 'must name a folder inside' in str(exc.value), exc
        assert sorted(str(f.relative_to(victim)) for f in victim.rglob('*')) == before

    def test_refuses_to_clean_outdir_holding_a_git_file(
        self, fake_proteus_dir, base_config_path
    ):
        """A .git file (a worktree or a submodule) marks a repository too, so the folder stays."""
        outdir = fake_proteus_dir / 'output' / 'has_git'
        outdir.mkdir(parents=True)
        (outdir / '.git').write_text('gitdir: /elsewhere\n')
        with pytest.raises(Exception, match='Git repository'):
            Grid(name='has_git', base_config_path=str(base_config_path))
        assert (outdir / '.git').is_file()

    def test_the_symlink_folder_is_checked_after_the_wait(
        self, fake_proteus_dir, base_config_path, tmp_path_factory, monkeypatch
    ):
        """The guard runs after the wait before a removal, so a folder that comes to hold
        HOME during the wait is refused and keeps its files."""
        outside = tmp_path_factory.mktemp('outside')
        folder = outside / 'store'
        folder.mkdir()
        (folder / 'keep').write_text('kept\n')
        monkeypatch.setenv('HOME', str(outside / 'home'))

        def _home_moves_in(*_args, **_kwargs):
            (folder / 'home').mkdir(exist_ok=True)
            monkeypatch.setenv('HOME', str(folder / 'home'))

        monkeypatch.setattr(gm.time, 'sleep', _home_moves_in)
        with pytest.raises(Exception) as exc:  # another type fails the assert below
            Grid('g', str(base_config_path), symlink_dir=str(folder))
        assert exc.type is ValueError and 'symlink folder' in str(exc.value), exc
        assert (folder / 'keep').read_text() == 'kept\n'

    def test_a_symlink_folder_that_is_a_link_is_refused(
        self, fake_proteus_dir, base_config_path, tmp_path_factory, monkeypatch
    ):
        """A symlink folder that is itself a link is refused with a clear message, and the
        folder it points to keeps its files."""
        outside = tmp_path_factory.mktemp('outside')
        (outside / 'home').mkdir()
        monkeypatch.setenv('HOME', str(outside / 'home'))
        real = outside / 'real'
        real.mkdir()
        (real / 'keep').write_text('kept\n')
        (outside / 'lnk').symlink_to(real)
        with pytest.raises(Exception) as exc:  # another type fails the assert below
            Grid('g', str(base_config_path), symlink_dir=str(outside / 'lnk'))
        assert exc.type is ValueError and 'is a link' in str(exc.value), exc
        assert (real / 'keep').read_text() == 'kept\n'

    def test_the_grid_name_is_checked_after_the_wait(
        self, fake_proteus_dir, base_config_path, tmp_path_factory, monkeypatch
    ):
        """A link put in output/ during the wait before the old output is removed is refused,
        so the folder it points to keeps its files."""
        victim = tmp_path_factory.mktemp('victim')
        (victim / 'b').mkdir()
        (victim / 'b' / 'keep').write_text('kept\n')
        out = fake_proteus_dir / 'output'
        (out / 'a' / 'b').mkdir(parents=True)
        g = Grid('a/b', str(base_config_path), prepare_output=False)

        def _link_during_wait(*_args, **_kwargs):
            (out / 'a').rename(fake_proteus_dir / 'moved_a')
            (out / 'a').symlink_to(victim)

        monkeypatch.setattr(gm.time, 'sleep', _link_during_wait)
        try:
            with pytest.raises(Exception) as exc:  # another type fails the assert below
                g.prepare_output()
        finally:
            g.release_log()
        assert exc.type is ValueError and 'must name a folder inside' in str(exc.value), exc
        assert (victim / 'b' / 'keep').read_text() == 'kept\n'

    @pytest.mark.parametrize('which', ['grid_file', 'base_config'])
    def test_a_grid_output_holding_a_grid_input_is_refused(
        self, fake_proteus_dir, base_config_path, which
    ):
        """A grid run again from the copies in its own output is refused before the old
        output, with the input in it, is removed."""
        old = fake_proteus_dir / 'output' / 'g'
        old.mkdir(parents=True)
        (old / 'case_000000').mkdir()
        (old / 'case_000000' / 'keep').write_text('kept\n')
        grid_file = old / 'copy.grid.toml'
        ref = old / 'ref_config.toml'
        grid_file.write_text('# grid\n')
        ref.write_text('# fake base config\n')
        conf, grid = {
            'grid_file': (str(base_config_path), str(grid_file)),
            'base_config': (str(ref), ''),
        }[which]
        with pytest.raises(Exception) as exc:  # another type fails the assert below
            Grid('g', conf, grid_config=grid)
        assert exc.type is ValueError and 'holds the grid file' in str(exc.value), exc
        assert grid_file.is_file() and ref.is_file()
        assert (old / 'case_000000' / 'keep').read_text() == 'kept\n'

    @pytest.mark.parametrize('named', ['through_the_link', 'by_its_target'])
    def test_a_linked_old_output_refuses_a_grid_file_named_through_it(
        self, fake_proteus_dir, base_config_path, tmp_path_factory, named
    ):
        """A linked old output is only unlinked, so a grid file in its target named by the
        target's path is copied, while one named through the link is refused first."""
        target = tmp_path_factory.mktemp('target')
        (target / 'grid.toml').write_text('# grid\n')
        out = fake_proteus_dir / 'output'
        out.mkdir()
        (out / 'g').symlink_to(target)
        grid_file = (out / 'g' if named == 'through_the_link' else target) / 'grid.toml'
        if named == 'through_the_link':
            with pytest.raises(Exception) as exc:  # another type fails the assert below
                Grid('g', str(base_config_path), grid_config=str(grid_file))
            assert exc.type is ValueError and 'holds the grid file' in str(exc.value), exc
            assert (out / 'g').is_symlink()
        else:
            try:
                g = Grid('g', str(base_config_path), grid_config=str(grid_file))
            except Exception as e:
                pytest.fail(f'a grid file named by the link target was refused: {e!r}')
            g.release_log()
            assert (out / 'g' / 'copy.grid.toml').read_text() == '# grid\n'
            assert not (out / 'g').is_symlink()
        assert (target / 'grid.toml').read_text() == '# grid\n'

    def test_a_symlink_folder_holding_a_link_to_the_grid_file_is_refused(
        self, fake_proteus_dir, base_config_path, tmp_path_factory, monkeypatch
    ):
        """A grid file reached through a link in the symlink folder would lose its link
        before it is copied, so that folder is refused and keeps its files."""
        outside = tmp_path_factory.mktemp('outside')
        (outside / 'home').mkdir()
        monkeypatch.setenv('HOME', str(outside / 'home'))
        (outside / 'configs').mkdir()
        (outside / 'configs' / 'real.toml').write_text('# grid\n')
        folder = outside / 'store'
        folder.mkdir()
        (folder / 'grid.toml').symlink_to(outside / 'configs' / 'real.toml')
        with pytest.raises(Exception) as exc:  # another type fails the assert below
            Grid(
                'g',
                str(base_config_path),
                symlink_dir=str(folder),
                grid_config=str(folder / 'grid.toml'),
            )
        assert exc.type is ValueError and 'symlink folder' in str(exc.value), exc
        assert (folder / 'grid.toml').is_symlink()

    def test_a_symlink_folder_that_is_a_file_is_refused(
        self, fake_proteus_dir, base_config_path, tmp_path_factory, monkeypatch
    ):
        """A symlink folder that names a file is refused before anything is removed."""
        outside = tmp_path_factory.mktemp('outside')
        (outside / 'home').mkdir()
        monkeypatch.setenv('HOME', str(outside / 'home'))
        (outside / 'file').write_text('kept\n')
        old = fake_proteus_dir / 'output' / 'g'
        old.mkdir(parents=True)
        (old / 'keep').write_text('kept\n')
        with pytest.raises(Exception) as exc:  # another type fails the assert below
            Grid('g', str(base_config_path), symlink_dir=str(outside / 'file'))
        assert exc.type is ValueError and 'is not a folder' in str(exc.value), exc
        assert (outside / 'file').read_text() == 'kept\n'
        assert (old / 'keep').read_text() == 'kept\n'

    @pytest.mark.parametrize('folder', ['output', 'symlink'])
    def test_an_input_named_through_an_outside_link_into_the_folder_is_refused(
        self, fake_proteus_dir, base_config_path, tmp_path_factory, monkeypatch, folder
    ):
        """A grid file named through a link outside the folder that leads into it is found
        by its resolved file, so the folder that holds it is refused and keeps it."""
        outside = tmp_path_factory.mktemp('outside')
        (outside / 'home').mkdir()
        monkeypatch.setenv('HOME', str(outside / 'home'))
        held = fake_proteus_dir / 'output' / 'g' if folder == 'output' else outside / 'store'
        held.mkdir(parents=True)
        (held / 'grid.toml').write_text('# grid\n')
        (outside / 'lnk').symlink_to(held)
        kwargs = {'symlink_dir': str(held)} if folder == 'symlink' else {}
        with pytest.raises(Exception) as exc:  # another type fails the assert below
            Grid(
                'g',
                str(base_config_path),
                grid_config=str(outside / 'lnk' / 'grid.toml'),
                **kwargs,
            )
        message = 'holds the grid file' if folder == 'output' else 'symlink folder'
        assert exc.type is ValueError and message in str(exc.value), exc
        assert (held / 'grid.toml').read_text() == '# grid\n'

    @pytest.mark.parametrize('folder', ['./', '..', 'store', './store/..'])
    def test_a_relative_symlink_folder_is_refused(
        self, fake_proteus_dir, base_config_path, tmp_path_factory, monkeypatch, folder
    ):
        """Grid takes only an absolute symlink folder, as grid_from_config does, so a
        relative one never empties the working folder or a folder above it."""
        work = tmp_path_factory.mktemp('outside') / 'work'
        (work / 'store').mkdir(parents=True)
        (work / 'keep').write_text('kept\n')
        (work / 'store' / 'keep').write_text('kept\n')
        monkeypatch.chdir(work)
        with pytest.raises(Exception) as exc:  # another type fails the assert below
            Grid('g', str(base_config_path), symlink_dir=folder)
        assert exc.type is ValueError and 'must be an absolute path' in str(exc.value), exc
        assert (work / 'keep').read_text() == 'kept\n'
        assert (work / 'store' / 'keep').read_text() == 'kept\n'

    @pytest.mark.parametrize(
        ('start', 'step'), [(float('nan'), 0.1), (0.5, float('nan')), (0.5, 0.0)]
    )
    def test_an_arange_axis_without_points_names_the_key(
        self, fake_proteus_dir, monkeypatch, start, step
    ):
        """An arange axis with a NaN or a zero step stops the grid with an error that names
        the dotted key, before the old output is removed."""
        dims = {
            'planet.mass_tot': {'method': 'arange', 'start': start, 'stop': 1.0, 'step': step}
        }
        grid_path = _valid_grid(fake_proteus_dir, monkeypatch, **dims)
        keep = fake_proteus_dir / 'output' / 'unit_grid' / 'keep'
        keep.parent.mkdir(parents=True)
        keep.write_text('kept\n')
        with pytest.raises(Exception) as exc:  # another type fails the assert below
            grid_from_config(str(grid_path), test_run=True, check_interval=0.0)
        assert exc.type is ValueError and 'planet.mass_tot (arange)' in str(exc.value), exc
        assert keep.read_text() == 'kept\n'

    def test_the_cases_are_checked_in_a_folder_under_output(
        self, fake_proteus_dir, monkeypatch
    ):
        """The case configs are checked in a folder of their own under PROTEUS/output, the
        file system of the output, before they move into cfgs/."""
        grid_path = _valid_grid(fake_proteus_dir, monkeypatch)
        folders, real = [], Grid.write_cases
        monkeypatch.setattr(
            Grid,
            'write_cases',
            lambda self, folder: folders.append(folder) or real(self, folder),
        )
        grid_from_config(str(grid_path), test_run=True, check_interval=0.0)
        assert len(folders) == 1
        assert os.path.dirname(folders[0]) == str(fake_proteus_dir / 'output')
        assert os.path.basename(folders[0]).startswith('.grid-check-')

    def test_a_missing_use_slurm_names_the_key_and_the_grid_file(self, fake_proteus_dir):
        """A grid file without use_slurm stops with a KeyError that names the key and
        the file."""
        grid_path = _write_grid_toml(fake_proteus_dir / 'g.toml')
        body = toml.load(grid_path)
        del body['use_slurm']
        grid_path.write_text(toml.dumps(body))
        with pytest.raises(KeyError, match='use_slurm') as exc:
            grid_from_config(str(grid_path), test_run=True, check_interval=0.0)
        assert str(grid_path) in str(exc.value)

    def test_run_branch_calls_run(self, fake_proteus_dir, monkeypatch):
        """``use_slurm = false`` dispatches to ``Grid.run`` instead of
        ``Grid.slurm_config``.
        """
        base_path = fake_proteus_dir / 'base.toml'
        base_path.write_text('# base\n')
        grid_path = fake_proteus_dir / 'g.toml'
        _write_grid_toml(
            grid_path,
            use_slurm=False,
            dimensions={
                'planet.mass_tot': {
                    'method': 'direct',
                    'values': [0.5],
                },
            },
        )

        call_record = {'run': 0, 'slurm': 0}
        monkeypatch.setattr(
            Grid,
            'run',
            lambda self, *a, **k: call_record.__setitem__('run', call_record['run'] + 1),
        )
        monkeypatch.setattr(
            Grid,
            'slurm_config',
            lambda self, *a, **k: call_record.__setitem__('slurm', call_record['slurm'] + 1),
        )
        _stub_case_config(monkeypatch, mock.MagicMock)
        monkeypatch.setattr(gm, 'recursive_setattr', lambda *a, **k: None)
        monkeypatch.setattr(gm.os, 'sync', lambda: None)

        grid_from_config(str(grid_path), test_run=True, check_interval=0.0)
        # Discriminating: run path taken, slurm NOT taken.
        assert call_record['run'] == 1
        assert call_record['slurm'] == 0

    def test_all_four_methods_set_correctly(self, fake_proteus_dir, monkeypatch):
        """The four dimension methods (direct/linspace/logspace/arange)
        all route to the matching setter and yield non-trivial values.
        """
        base_path = fake_proteus_dir / 'base.toml'
        base_path.write_text('# base\n')
        grid_path = fake_proteus_dir / 'g.toml'
        _write_grid_toml(
            grid_path,
            dimensions={
                'planet.mass_tot': {
                    'method': 'direct',
                    'values': [0.5, 1.0],
                },
                'planet.elements.H_budget': {
                    'method': 'linspace',
                    'start': 100,
                    'stop': 200,
                    'count': 3,
                },
                'planet.elements.C_budget': {
                    'method': 'logspace',
                    'start': 1.0,
                    'stop': 1000.0,
                    'count': 4,
                },
                'interior_struct.core_frac': {
                    'method': 'arange',
                    'start': 0.3,
                    'stop': 0.5,
                    'step': 0.1,
                },
            },
        )

        captured_grid = {}

        def _capture_run(self, *a, **k):
            captured_grid['grid'] = self
            return None

        monkeypatch.setattr(Grid, 'run', _capture_run)
        _stub_case_config(monkeypatch, mock.MagicMock)
        monkeypatch.setattr(gm, 'recursive_setattr', lambda *a, **k: None)
        monkeypatch.setattr(gm.os, 'sync', lambda: None)

        grid_from_config(str(grid_path), test_run=True, check_interval=0.0)
        g = captured_grid['grid']
        # Discriminating: 2 x 3 x 4 x 3 (arange 0.3, 0.4, 0.5) = 72 points
        # (arange appends 0.5 explicitly since np.arange may stop before).
        # The four methods all produced non-empty value lists.
        assert g.dim_avars['param_000'] == [0.5, 1.0]
        np.testing.assert_allclose(g.dim_avars['param_001'], [100.0, 150.0, 200.0])
        np.testing.assert_allclose(g.dim_avars['param_002'], [1.0, 10.0, 100.0, 1000.0])
        np.testing.assert_allclose(g.dim_avars['param_003'], [0.3, 0.4, 0.5])
        # And the dimension count is exactly four:
        assert len(g.dim_names) == 4
        # Size is the product of the lengths
        expected_size = 1
        for vs in g.dim_avars.values():
            expected_size *= len(vs)
        assert g.size == expected_size

    def test_grid_size_cap_enforced(self, fake_proteus_dir, monkeypatch):
        """Grids larger than 999999 points are refused (file-naming limit)."""
        base_path = fake_proteus_dir / 'base.toml'
        base_path.write_text('# base\n')
        grid_path = fake_proteus_dir / 'g.toml'
        _write_grid_toml(
            grid_path,
            dimensions={
                'planet.mass_tot': {
                    'method': 'arange',
                    'start': 0.0,
                    'stop': 1000001.0,
                    'step': 1.0,
                },
            },
        )

        _stub_case_config(monkeypatch, mock.MagicMock)
        # Block dispatch in case it slips past the size check.
        run_called = {'n': 0}
        slurm_called = {'n': 0}
        monkeypatch.setattr(
            Grid,
            'run',
            lambda self, *a, **k: run_called.__setitem__('n', run_called['n'] + 1),
        )
        monkeypatch.setattr(
            Grid,
            'slurm_config',
            lambda self, *a, **k: slurm_called.__setitem__('n', slurm_called['n'] + 1),
        )
        monkeypatch.setattr(gm, 'recursive_setattr', lambda *a, **k: None)
        monkeypatch.setattr(gm.os, 'sync', lambda: None)

        with pytest.raises(ValueError, match='too large'):
            grid_from_config(str(grid_path), test_run=True, check_interval=0.0)
        # Post-state: dispatch was blocked before reaching run or slurm.
        assert run_called['n'] == 0
        assert slurm_called['n'] == 0


_UNSET = (1e-8, 1e-10)


@pytest.mark.parametrize(
    ('base', 'dims', 'expected'),
    [
        ('', {}, _UNSET),
        ('rtol = -1.0', {}, _UNSET),
        ('num_tolerance = -1.0', {}, _UNSET),
        ('[interior_energetics.spider]\ntolerance_rel = -1.0', {}, _UNSET),
        ('rtol = 3e-9', {}, (3e-9, 3e-9)),
        ('num_tolerance = 3e-9', {}, (3e-9, 3e-9)),
        ('[interior_energetics.spider]\ntolerance_rel = 3e-9', {}, (3e-9, 3e-9)),
        ('', {'interior_energetics.rtol': [1e-6]}, (1e-6, 1e-6)),
        (
            '[interior_energetics.spider]\ntolerance_rel = 3e-9',
            {'interior_energetics.rtol': [1e-6]},
            (1e-6, 1e-6),
        ),
        ('num_tolerance = 3e-9', {'interior_energetics.rtol': [1e-6]}, (1e-6, 1e-6)),
        ('[interior_energetics.spider]\ntolerance_rel = 0.0', {}, _UNSET),
    ],
)
def test_write_config_files_gives_each_module_its_default_rtol(
    fake_proteus_dir, tmp_path, monkeypatch, base, dims, expected
):
    """A grid over the interior module writes each case the rtol default of its own
    module unless the base config or the grid sets rtol or an alias; cases reload."""
    cfg = tmp_path / 'base_ie.toml'
    cfg.write_text(f'config_version = "3.4"\n[interior_energetics]\n{base}\n')
    g = Grid(name='rtol_grid', base_config_path=str(cfg))
    dims = {'interior_energetics.module': ['aragog', 'spider'], **dims}
    for i, (key, values) in enumerate(dims.items()):
        g.add_dimension(f'd{i}', key)
        g.set_dimension_direct(f'd{i}', values)
    g.generate()
    monkeypatch.setattr(gm.os, 'sync', lambda: None)
    g.write_config_files()
    paths = {
        toml.load(p)['interior_energetics']['module']: p for p in map(g._get_tmpcfg, range(2))
    }
    got = [toml.load(paths[m])['interior_energetics']['rtol'] for m in ('aragog', 'spider')]
    loaded = [
        read_config_object(paths[m]).interior_energetics.rtol for m in ('aragog', 'spider')
    ]
    assert got == pytest.approx(expected, rel=1e-12)
    assert loaded == pytest.approx(expected, rel=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize(
    ('base', 'dims', 'error'),
    [
        ('', {'top_cell_dt_rel_dT': 0.05, 'top_cell_dt_rel_dT_solid': 0.05}, None),
        ('', {'top_cell_dt_rel_dT_solid': 0.05, 'top_cell_dt_rel_dT': 0.05}, None),
        ('', {'top_cell_dt_rel_dT': 0.12, 'top_cell_dt_rel_dT_solid': 0.12}, None),
        ('', {'top_cell_dt_rel_dT_solid': 0.12, 'top_cell_dt_rel_dT': 0.12}, None),
        ('', {'top_cell_dt_rel_dT': 0.05}, 'must be <= top_cell_dt_rel_dT'),
        ('limit', {'surface_bc_mode': 'grey_body', 'top_cell_dt_limit': False}, None),
        ('limit', {'top_cell_dt_limit': False, 'surface_bc_mode': 'grey_body'}, None),
        ('limit', {'surface_bc_mode': 'grey_body'}, 'top_cell_dt_limit = true cannot be used'),
        ('limit', {'module': 'spider', 'surface_bc_mode': 'grey_body'}, None),
        ('limit', {'surface_bc_mode': 'grey_body', 'module': 'spider'}, None),
    ],
)
def test_write_config_files_cross_field_rules_checked_when_a_case_is_read(
    fake_proteus_dir, tmp_path, monkeypatch, base, dims, error
):
    """A grid sets the fields of each case one at a time; the Aragog cross-field rules do not
    depend on that order, and the grid reads each case back so an invalid one stops it."""
    cfg = tmp_path / 'base_ie.toml'
    limit = '[interior_energetics.aragog]\ntop_cell_dt_limit = true\n' if base else ''
    cfg.write_text(f'config_version = "3.4"\n[interior_energetics]\nmodule = "aragog"\n{limit}')
    g = Grid(name='pair_grid', base_config_path=str(cfg))
    ie_keys = ('surface_bc_mode', 'module')
    for i, (key, value) in enumerate(dims.items()):
        section = 'interior_energetics' if key in ie_keys else 'interior_energetics.aragog'
        g.add_dimension(f'd{i}', f'{section}.{key}')
        g.set_dimension_direct(f'd{i}', [value])
    g.generate()
    monkeypatch.setattr(gm.os, 'sync', lambda: None)
    case = g._get_tmpcfg(0)
    if error:
        where = ', '.join(f'{k} = {v!r}' for k, v in g.flat[0].items())
        with pytest.raises(ValueError, match=re.escape(f'Grid case 0 ({where}): ')):
            g.write_config_files()
        # The load error names only the class; the case's own table gives the cause.
        from proteus.config._interior import Aragog, Interior

        table = toml.load(case)['interior_energetics']
        with pytest.raises(ValueError, match=error):
            Interior(
                **{k: v for k, v in table.items() if not isinstance(v, dict)},
                aragog=Aragog(**table['aragog']),
            )
        return
    try:
        g.write_config_files()
        ie = read_config_object(case).interior_energetics
    except ValueError as exc:
        pytest.fail(f'valid grid case {dims} was refused: {exc}')
    for key, value in dims.items():
        got = getattr(ie if key in ie_keys else ie.aragog, key)
        assert got == (pytest.approx(value, rel=1e-12) if isinstance(value, float) else value)


# Each row starts and ends with a valid config. A field check can reject a partial update.
_GRID_PAIRS = {
    'max_bigger_than_min:time': (
        {'params.stop.time.minimum': 1e6, 'params.stop.time.maximum': 1e7},
        {'params.stop.time.minimum': 1000.0, 'params.stop.time.maximum': 10000.0},
    ),
    'max_bigger_than_min:iters': (
        {'params.stop.iters.minimum': 100, 'params.stop.iters.maximum': 1000},
        {'params.stop.iters.minimum': 10, 'params.stop.iters.maximum': 50},
    ),
    'valid_bol_scale_start': (
        {
            'star.bol_scale': 2.0,
            'star.bol_scale_start': 1e6,
            'star.bol_scale_duration': 1e6,
        },
        {'star.bol_scale': 1.0, 'star.bol_scale_start': 'none'},
    ),
    '_validate_ini_dsdr': (
        {'planet.temperature_mode': 'liquidus_super'},
        {'planet.temperature_mode': 'adiabatic', 'planet.ini_dsdr': 1e-09},
    ),
    'valid_uranium_abund': (
        {
            'interior_energetics.radio_U235_abund': 0.6,
            'interior_energetics.radio_U238_abund': 0.4,
        },
        {
            'interior_energetics.radio_U235_abund': 0.4,
            'interior_energetics.radio_U238_abund': 0.6,
        },
    ),
    '_delta_open': (
        {},
        {'outgas.lid_seal.delta_close': 100000.0, 'outgas.lid_seal.delta_open': 50000.0},
    ),
    '_phi_open': (
        {'outgas.lid_seal.phi_open': 0.4},
        {'outgas.lid_seal.phi_close': 0.1, 'outgas.lid_seal.phi_open': 0.2},
    ),
    '_phi_solid': ({}, {'outgas.lid_seal.phi_close': 0.5, 'outgas.lid_seal.phi_solid': 0.4}),
    'valid_p_obs': (
        {'atmos_clim.module': 'janus'},
        {'atmos_clim.module': 'agni', 'atmos_clim.p_obs': 'none'},
    ),
    'valid_surface_skin': (
        {'atmos_clim.surf_state': 'skin'},
        {'atmos_clim.surface_d': 'saturation', 'atmos_clim.surface_k': 'saturation'},
    ),
    'valid_aerosols_enabled': (
        {'atmos_clim.module': 'dummy', 'atmos_clim.rayleigh': False},
        {'atmos_clim.module': 'agni', 'atmos_clim.aerosols_enabled': True},
    ),
    'valid_rayleigh': (
        {'atmos_clim.module': 'dummy', 'atmos_clim.rayleigh': False},
        {'atmos_clim.module': 'agni', 'atmos_clim.rayleigh': True},
    ),
    'warn_if_dummy': (
        {'atmos_clim.module': 'dummy', 'atmos_clim.rayleigh': False},
        {'atmos_clim.module': 'agni', 'atmos_clim.cloud_enabled': True},
    ),
    'valid_continua': (
        {'atmos_clim.module': 'janus'},
        {'atmos_clim.module': 'agni', 'atmos_clim.continua': False},
    ),
    'valid_ini_mix': (
        {'atmos_chem.vulcan.fix_surf': False},
        {'atmos_chem.vulcan.fix_surf': True, 'atmos_chem.vulcan.ini_mix': 'previous'},
    ),
    'valid_escape_bc': (
        {'atmos_chem.vulcan.fix_surf': False},
        {'atmos_chem.vulcan.fix_surf': True, 'atmos_chem.vulcan.escape_bc': True},
    ),
    'valid_mode': (
        {'atmos_chem.module': 'none', 'atmos_chem.mode': 'none'},
        {'atmos_chem.module': 'dummy', 'atmos_chem.mode': 'offline'},
    ),
    'valid_photo_on': (
        {'atmos_chem.module': 'vulcan', 'atmos_chem.vulcan.network': 'SNCHO'},
        {'atmos_chem.vulcan.network': 'CHO', 'atmos_chem.photo_on': False},
    ),
    'valid_reservoir': (
        {'escape.module': 'zephyrus', 'escape.zephyrus.scheme': 'dispatcher'},
        {'escape.zephyrus.scheme': 'el', 'escape.reservoir': 'bulk'},
    ),
    'valid_impactor_volatiles': (
        {'accretion.impactor_volatiles': 'ppmw', 'accretion.impactor_O_ppmw': 10000.0},
        {'accretion.impactor_volatiles': 'dry', 'accretion.impactor_O_ppmw': 0.0},
    ),
    'valid_impactor_budget_total': (
        {
            'accretion.impactor_volatiles': 'ppmw',
            'accretion.impactor_H_ppmw': 600000.0,
            'accretion.impactor_O_ppmw': 300000.0,
        },
        {'accretion.impactor_H_ppmw': 800000.0, 'accretion.impactor_O_ppmw': 100000.0},
    ),
    '_noise_needs_spectra': (
        {'observe.module': 'none', 'observe.pandexo.star_mag': 8.0},
        {'observe.module': 'petitRADTRANS', 'observe.noise': 'pandexo'},
    ),
}


def _instance_rules(rule):
    """Unwrap combined and optional validators that read a second field."""
    from proteus.config import _reads_instance

    if hasattr(rule, '_validators'):
        for child in rule._validators:
            yield from _instance_rules(child)
    elif hasattr(rule, 'validator'):
        yield from _instance_rules(rule.validator)
    elif inspect.isfunction(rule) and _reads_instance(rule.__code__):
        yield rule.__name__


def _leaf_rules(section, prefix=''):
    """Yield the rule and path for each grid field that reads its section."""
    for field in attrs.fields(type(section)):
        path = prefix + field.name
        value = getattr(section, field.name)
        if attrs.has(type(value)):
            yield from _leaf_rules(value, path + '.')
        elif not isinstance(section, gm.Config):
            for name in _instance_rules(field.validator):
                yield name, path


def test_grid_detects_a_rule_inside_an_optional_validator():
    """A rule on a second field needs its own case even if another field uses it."""
    from proteus.config._params import max_bigger_than_min

    @attrs.define
    class Limits:
        """Two upper bounds that share one lower bound."""

        minimum: int = 0
        high: int = attrs.field(default=1, validator=max_bigger_than_min)
        cap: int | None = attrs.field(
            default=None,
            validator=attrs.validators.optional(
                attrs.validators.and_(attrs.validators.gt(0), max_bigger_than_min)
            ),
        )

    rules = set(_leaf_rules(Limits()))
    assert ('max_bigger_than_min', 'high') in rules
    assert ('max_bigger_than_min', 'cap') in rules


def test_grid_pairs_cover_cross_field_validators():
    """A new leaf validator that reads its section needs a pair in both orders."""
    rules = set(_leaf_rules(gm.Config()))
    # _gt0_or_unset passes the instance to a number check that reads no fields.
    rules = {(name, path) for name, path in rules if name != '_gt0_or_unset'}
    covered = {
        (label.partition(':')[0], key)
        for label, (_, case) in _GRID_PAIRS.items()
        for key in case
    }
    assert ('valid_surface_skin', 'atmos_clim.surface_d') in rules
    assert not rules - covered


@pytest.mark.parametrize('name', _GRID_PAIRS)
@pytest.mark.parametrize('reverse', [False, True], ids=['forward', 'reverse'])
def test_grid_pair_matches_complete_config(fake_proteus_dir, monkeypatch, name, reverse):
    """Both key orders give the values of the same case loaded as one TOML file."""
    monkeypatch.setitem(sys.modules, 'vulcan', object())
    monkeypatch.setattr(gm.os, 'sync', lambda: None)
    base, case = _GRID_PAIRS[name]
    cfg = fake_proteus_dir / 'base.toml'
    target = fake_proteus_dir / 'target.toml'
    gm.Config().write(cfg, overrides=base)
    gm.Config().write(target, overrides=base | case)
    expected = read_config_object(target)
    grid = Grid(name='pair', base_config_path=str(cfg))
    keys = list(reversed(case)) if reverse else list(case)
    for key in keys:
        grid.add_dimension(key, key)
        grid.set_dimension_direct(key, [case[key]])
    grid.generate()
    assert list(grid.flat[0]) == keys
    try:
        grid.write_config_files()
    except ValueError as exc:
        pytest.fail(f'Valid grid case {keys} was refused: {exc}')
    actual = read_config_object(grid._get_tmpcfg(0))
    for key in keys:
        assert attrgetter(key)(actual) == attrgetter(key)(expected)


@pytest.mark.parametrize('bad_first', [True, False])
@pytest.mark.parametrize(
    'key, value',
    [
        ('planet.mass_tot', -1.0),
        ('params.out.write_mod', -1),
        ('params.out.write_mod', -0.1),
        ('params.out.write_mod', '2'),
        ('params.out.logging', 'bad'),
        ('params.out.remove_sf', 'false'),
        ('atmos_clim.agni.ini_profile', False),
        ('atmos_clim.surface_d', 'saturation'),
    ],
)
def test_invalid_grid_value_names_case_and_restores_validation(
    fake_proteus_dir, monkeypatch, key, value, bad_first
):
    """A bad value in either position stops case 1 and leaves ordinary assignments checked."""
    monkeypatch.setattr(gm.os, 'sync', lambda: None)
    cfg = fake_proteus_dir / 'base.toml'
    cfg.write_text('config_version = "3.4"\n')
    grid = Grid(name='invalid', base_config_path=str(cfg))
    good = {'params.out.plot_fmt': 'pdf'}
    bad = {key: value}
    grid.flat = [good, bad | good if bad_first else good | bad]
    with pytest.raises((ValueError, TypeError, AttributeError)) as error:
        grid.write_config_files()
    assert isinstance(error.value, ValueError)
    assert 'Grid case 1' in str(error.value)
    assert key in str(error.value).partition('): ')[2]
    assert f'{key} = {value!r}' in str(error.value)
    assert 'params.out.plot_fmt' in str(error.value)
    assert not attrs.validators.get_disabled()
    with pytest.raises(ValueError, match='mass_tot'):
        gm.Config().planet.mass_tot = -1.0


@pytest.mark.parametrize('first', ['moldiff_on', 'vulcan.use_condense'])
@pytest.mark.parametrize('condense', [False, True], ids=['valid', 'refused'])
def test_write_config_files_checks_condensation_after_all_keys_are_set(
    fake_proteus_dir, tmp_path, monkeypatch, first, condense
):
    """A case without molecular diffusion passes with condensation off and is refused with it on,
    for either order of its two keys. In the valid case, setting moldiff_on first gives a
    refused combination part-way; in the refused case, the error names both keys."""
    monkeypatch.setitem(sys.modules, 'vulcan', object())  # the package can be absent
    cfg = tmp_path / 'base_chem.toml'
    cfg.write_text(
        'config_version = "3.4"\n[atmos_chem]\nmodule = "vulcan"\nmoldiff_on = true\n'
        f'[atmos_chem.vulcan]\nuse_condense = {str(not condense).lower()}\n'
    )
    dims = {'moldiff_on': False, 'vulcan.use_condense': condense}
    g = Grid(name='chem_grid', base_config_path=str(cfg))
    for key in sorted(dims, key=lambda k: k != first):
        g.add_dimension(key, f'atmos_chem.{key}')
        g.set_dimension_direct(key, [dims[key]])
    g.generate()
    assert next(iter(g.flat[0])) == f'atmos_chem.{first}'
    monkeypatch.setattr(gm.os, 'sync', lambda: None)
    if condense:
        where = ', '.join(f'{k} = {v!r}' for k, v in g.flat[0].items())
        with pytest.raises(ValueError, match='use_condense = true needs') as refusal:
            g.write_config_files()
        assert str(refusal.value).startswith(f'Grid case 0 ({where}): ')
        return
    try:
        g.write_config_files()
        chem = read_config_object(g._get_tmpcfg(0)).atmos_chem
    except ValueError as exc:
        pytest.fail(f'valid grid case was refused: {exc}')
    assert (chem.moldiff_on, chem.vulcan.use_condense) == (False, False)


@pytest.mark.unit
def test_write_config_files_stops_at_the_first_invalid_case(
    fake_proteus_dir, tmp_path, monkeypatch
):
    """A grid with one invalid case among valid ones raises at generation and names that case;
    every written case is read back once with the config loader."""
    cfg = tmp_path / 'base_ie.toml'
    cfg.write_text('config_version = "3.4"\n[interior_energetics]\nmodule = "aragog"\n')
    g = Grid(name='mixed_grid', base_config_path=str(cfg))
    key = 'interior_energetics.aragog.top_cell_dt_rel_dT_solid'
    g.add_dimension('d0', key)
    g.set_dimension_direct('d0', [0.05, 0.10])  # rel_dT keeps its default 0.08
    g.add_dimension('d1', 'interior_energetics.aragog.top_cell_dt_limit')
    g.set_dimension_direct('d1', [False, True])
    g.generate()
    bad = [i for i, gp in enumerate(g.flat) if gp[key] > 0.08]
    assert len(bad) == 2 and 0 < bad[0] < g.size - 1, (g.flat, bad)
    k = bad[0]
    monkeypatch.setattr(gm.os, 'sync', lambda: None)
    read_back = []
    real = gm.read_config_object
    monkeypatch.setattr(gm, 'read_config_object', lambda p: read_back.append(str(p)) or real(p))
    where = ', '.join(f'{name} = {v!r}' for name, v in g.flat[k].items())
    with pytest.raises(ValueError, match=re.escape(f'Grid case {k} ({where}): ')):
        g.write_config_files()
    assert read_back[1:] == [g._get_tmpcfg(i) for i in range(k + 1)]
    for i in range(k):
        solid = read_config_object(g._get_tmpcfg(i)).interior_energetics.aragog
        assert solid.top_cell_dt_rel_dT_solid == pytest.approx(g.flat[i][key], rel=1e-12)
    for i in range(k + 1, g.size):
        assert not os.path.exists(g._get_tmpcfg(i))


def test_all_options_grid_over_the_module_gives_each_its_default_rtol(
    fake_proteus_dir, monkeypatch
):
    """input/all_options.toml leaves rtol unset, so a grid over the interior module writes
    1e-8 for Aragog and 1e-10 for SPIDER."""
    from helpers import PROTEUS_ROOT

    g = Grid(
        name='opts_grid', base_config_path=str(PROTEUS_ROOT / 'input' / 'all_options.toml')
    )
    g.add_dimension('d0', 'interior_energetics.module')
    g.set_dimension_direct('d0', ['aragog', 'spider'])
    g.generate()
    monkeypatch.setattr(gm.os, 'sync', lambda: None)
    g.write_config_files()
    got = {
        c['interior_energetics']['module']: c['interior_energetics']['rtol']
        for c in (toml.load(g._get_tmpcfg(i)) for i in range(2))
    }
    assert got == pytest.approx({'aragog': 1e-8, 'spider': 1e-10}, rel=1e-12)


@pytest.mark.parametrize(
    'alias', ['interior_energetics.num_tolerance', 'interior_energetics.spider.tolerance_rel']
)
def test_add_dimension_rejects_a_deprecated_tolerance_alias(fake_proteus_dir, tmp_path, alias):
    """A grid over a deprecated rtol alias is refused at setup, naming the key to use."""
    cfg = tmp_path / 'base_ie.toml'
    cfg.write_text('')
    g = Grid(name='alias_grid', base_config_path=str(cfg))
    with pytest.raises(ValueError, match='interior_energetics.rtol'):
        g.add_dimension('tol', alias)
    assert g.dim_names == []


_DIM = {'method': 'direct', 'values': [1.0]}
_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ('key', 'value', 'reason'),
    [
        ('struct_mass_tot', _DIM, 'not a grid setting or a configuration field'),
        ('jax_cahce', True, 'not a grid setting or a configuration field'),
        ('planet.mass_totl', _DIM, 'not a grid setting or a configuration field'),
        ('planet.mass_tot.x', _DIM, 'not a grid setting or a configuration field'),
        ('planet', _DIM, 'a configuration section, not a single field'),
        ('orbit.semimajoraxis', 1.0, 'without a dimension table holding a method'),
        (
            'orbit.semimajoraxis',
            {'values': [1.0]},
            'without a dimension table holding a method',
        ),
        ('orbit.semimajoraxis', [_DIM], 'without a dimension table holding a method'),
        ('orbit.semimajoraxis', {'method': 'lnspace'}, 'whose method is not one of'),
        ('orbit.semimajoraxis', {'method': ['direct'], 'values': [1.0]}, 'whose method is not'),
        (
            'orbit.semimajoraxis',
            {'method': 'arange', 'start': 0, 'stop': 1},
            'its method reads',
        ),
    ],
)
def test_unaccounted_grid_key_is_refused_before_any_case(fake_proteus_dir, key, value, reason):
    """A key that is no grid setting and no single schema field stops the grid at load,
    named together with the grid file, before any output is created."""
    (fake_proteus_dir / 'base.toml').write_text('# base\n')
    grid_path = _write_grid_toml(
        fake_proteus_dir / 'g.toml', dimensions={'planet.mass_tot': _DIM, key: value}
    )
    with pytest.raises(UnknownConfigKeyError, match=re.escape(f'"{key}"')) as exc:
        grid_from_config(str(grid_path), test_run=True, check_interval=0.0)
    assert str(grid_path) in str(exc.value) and reason in str(exc.value)
    assert not (fake_proteus_dir / 'output').exists()


def test_grid_dimension_keys_skips_settings_and_keeps_file_order():
    """Grid settings are not dimensions; every schema field path is, in file order."""
    config = {
        'planet.mass_tot': _DIM,
        'output': 'g',
        'interior_struct.core_frac': _DIM,
        'config_version': '3.4',
        'orbit.semimajoraxis': _DIM,
        'jax_cache': True,
    }
    expected = ['planet.mass_tot', 'interior_struct.core_frac', 'orbit.semimajoraxis']
    assert grid_dimension_keys(config, 'g.toml') == expected
    assert grid_dimension_keys({'output': 'g'}, 'g.toml') == []


def test_grid_dimension_keys_names_every_refused_key_with_its_reason():
    """Several bad keys are refused together, each named under its reason."""
    config = {
        'output': 'g',
        'jax_cahce': True,
        'planet.mass_totl': _DIM,
        'planet': _DIM,
        'orbit.semimajoraxis': 1.0,
    }
    with pytest.raises(UnknownConfigKeyError) as exc:
        grid_dimension_keys(config, 'g.toml')
    msg = str(exc.value)
    assert 'not a grid setting or a configuration field: "jax_cahce", "planet.mass_totl"' in msg
    assert 'a configuration section, not a single field' in msg and '"planet"' in msg
    assert 'without a dimension table holding a method: "orbit.semimajoraxis"' in msg


def test_grid_from_config_numbers_dimensions_in_file_order(fake_proteus_dir, monkeypatch):
    """Only dimensions take a number: param_000 onwards, in the order of the grid file."""
    (fake_proteus_dir / 'base.toml').write_text('# base\n')
    grid_path = fake_proteus_dir / 'g.toml'
    grid_path.write_text(
        toml.dumps(
            {
                'output': 'unit_grid',
                'planet.mass_tot': _DIM,
                'symlink': '',
                'use_slurm': False,
                'interior_struct.core_frac': _DIM,
                'max_jobs': 2,
                'max_days': 1,
                'max_mem': 3,
                'ref_config': 'base.toml',
            }
        )
    )
    captured = {}
    monkeypatch.setattr(Grid, 'run', lambda self, *a, **k: captured.setdefault('g', self))
    _stub_case_config(monkeypatch, mock.MagicMock)
    monkeypatch.setattr(gm, 'recursive_setattr', lambda *a, **k: None)
    monkeypatch.setattr(gm.os, 'sync', lambda: None)
    grid_from_config(str(grid_path), test_run=True, check_interval=0.0)
    assert captured['g'].dim_names == ['param_000', 'param_001']
    assert captured['g'].dim_param == ['planet.mass_tot', 'interior_struct.core_frac']


_SHIPPED_GRIDS = sorted(
    str(p.relative_to(_ROOT))
    for p in [*(_ROOT / 'input').rglob('*grid*.toml'), _ROOT / 'tests/grid/dummy.grid.toml']
)


@pytest.mark.parametrize('rel_path', _SHIPPED_GRIDS)
def test_shipped_grid_files_pass_the_key_check(rel_path):
    """Every grid file in the repository has only settings and complete dimension tables."""
    config = toml.load(_ROOT / rel_path)
    dims = grid_dimension_keys(config, rel_path)
    assert dims
    assert set(dims).isdisjoint(gm.GRID_SETTINGS)


def test_grid_settings_match_the_keys_grid_from_config_reads(fake_proteus_dir, monkeypatch):
    """GRID_SETTINGS holds the settings grid_from_config reads plus config_version,
    which it only accepts; the post_processing table is read to check it at launch."""

    class Recorder(dict):
        def __getitem__(self, key):
            read.add(key)
            return super().__getitem__(key)

        def get(self, key, default=None):
            read.add(key)
            return super().get(key, default)

    read = set()
    config = toml.load(_write_grid_toml(fake_proteus_dir / 'g.toml', dimensions={}))
    config.update({'jax_cache': False, 'planet.mass_tot': _DIM})
    monkeypatch.setattr(gm.toml, 'load', lambda f: Recorder(config))
    monkeypatch.setattr(gm, 'Grid', mock.MagicMock(return_value=mock.MagicMock(size=1)))
    grid_from_config(str(fake_proteus_dir / 'g.toml'), test_run=True, check_interval=0.0)
    assert 'planet.mass_tot' in read
    assert read - {'planet.mass_tot'} == gm.GRID_SETTINGS - {'config_version'}


# ---------------------------------------------------------------------------
# Grid setters and the shared axis builders (proteus.grid.dimensions)
# ---------------------------------------------------------------------------


class TestDimensionValues:
    """Grid setters use the axis builders shared with the grid analysis."""

    def test_grid_setter_and_dimension_values_agree(self, grid_with_mocks):
        """A Grid axis and dimension_values build identical values for one table,
        so the grid run and its analysis see the same swept values.
        """
        g = grid_with_mocks
        g.add_dimension('e', 'orbit.eccentricity')
        g.set_dimension_logspace('e', 1e-3, 1e-1, 3)
        expected = dimension_values(
            {'method': 'logspace', 'start': 1e-3, 'stop': 1e-1, 'count': 3}
        )
        assert g.dim_avars['e'] == expected
        assert expected == pytest.approx([1e-3, 1e-2, 1e-1])  # correct endpoints/spacing
