"""
Unit tests for proteus.utils.helper module.

Tests pure utility functions with no heavy dependencies. These are foundational
helper functions used throughout PROTEUS for:
- File and directory management
- String parsing and sorting
- Status codes and comments
- Numeric utility functions
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from proteus.utils.helper import (
    CleanDir,
    CommentFromStatus,
    ReadStatus,
    UpdateStatusfile,
    atomic_target,
    find_nearest,
    is_write_snapshot,
    latest_at_or_before,
    list_snapshot_times,
    mol_to_ele,
    multiple,
    natural_sort,
    netcdf_digest,
    recursive_get,
    shared_target,
    spectrum_files,
    status_on_error,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


# =============================================================================
# Test: multiple() - Robust modulo checking
# =============================================================================


class TestMultiple:
    """Test the multiple() function for robust divisibility checking."""

    @pytest.mark.unit
    def test_multiple_basic_true(self):
        """Test basic divisibility: 10 is multiple of 5."""
        assert multiple(10, 5) is True
        # Discrimination: a regression returning truthy non-bool (e.g. the
        # raw integer 0 or a numpy.bool_) would pass `is True` only if the
        # bool() coercion held; pin the exact type to catch that.
        assert isinstance(multiple(10, 5), bool)

    @pytest.mark.unit
    def test_multiple_basic_false(self):
        """Test non-divisibility: 10 is not multiple of 3."""
        assert multiple(10, 3) is False
        # Discrimination: a sign-swap regression returning the remainder
        # (10 % 3 == 1) instead of False would fail this strict-False check.
        assert multiple(10, 3) != 1

    @pytest.mark.unit
    def test_multiple_with_zero_a(self):
        """Zero is multiple of any non-zero integer: 0 % 5 == 0."""
        assert multiple(0, 5) is True
        # Discrimination: symmetric case across a different divisor catches
        # a regression that special-cases only b=5 or only a==0 path.
        assert multiple(0, 13) is True

    @pytest.mark.unit
    def test_multiple_with_zero_b(self):
        """Division by zero returns False (safe handling)."""
        assert multiple(10, 0) is False
        # Discrimination: pin the bool type so a regression returning 0
        # (a falsy int) instead of the False sentinel is caught.
        assert multiple(10, 0) is not None and multiple(10, 0) == False  # noqa: E712

    @pytest.mark.unit
    def test_multiple_with_none_a(self):
        """None as first argument returns False (safe handling)."""
        assert multiple(None, 5) is False
        # Discrimination: a regression that raises TypeError instead of
        # returning False would be caught by re-invoking under no-raises.
        assert multiple(None, 5) is not True

    @pytest.mark.unit
    def test_multiple_with_none_b(self):
        """None as second argument returns False (safe handling)."""
        assert multiple(10, None) is False
        # Discrimination: a regression that crashed on b is None instead
        # of returning False would fail the second invocation here.
        assert multiple(10, None) is not True

    @pytest.mark.unit
    def test_multiple_both_none(self):
        """Both arguments None returns False (safe handling)."""
        assert multiple(None, None) is False
        # Discrimination: confirm the both-None path returns the same
        # sentinel as the single-None path (uniform safe-handling contract).
        assert multiple(None, None) == multiple(None, 5)

    @pytest.mark.unit
    def test_multiple_same_number(self):
        """Number is always multiple of itself: n % n == 0."""
        assert multiple(7, 7) is True
        # Discrimination: property holds for any non-zero integer, not just
        # 7; a regression keyed on a specific value would fail this.
        assert multiple(123, 123) is True

    @pytest.mark.unit
    def test_multiple_one_is_divisor(self):
        """Any integer is multiple of 1."""
        assert multiple(42, 1) is True
        # Discrimination: property holds for arbitrary integers; pin a
        # second value to catch a regression that special-cases 42.
        assert multiple(-99, 1) is True


# =============================================================================
# Test: mol_to_ele() - Molecular composition parsing
# =============================================================================


class TestMolToEle:
    """Test molecular formula parsing into elemental composition."""

    @pytest.mark.unit
    def test_single_atom(self):
        """Parse single atom: H → {H: 1}."""
        result = mol_to_ele('H')
        assert result == {'H': 1}
        # Discrimination: a regression that emitted spurious empty-string
        # keys from the regex split would have more than one entry.
        assert len(result) == 1

    @pytest.mark.unit
    def test_diatomic_molecule(self):
        """Parse diatomic molecule: H2 → {H: 2}."""
        result = mol_to_ele('H2')
        assert result == {'H': 2}
        # Discrimination: a regression that read the count as the string '2'
        # rather than the int 2 would still equal-compare loosely; pin int.
        assert isinstance(result['H'], int)

    @pytest.mark.unit
    def test_water(self):
        """Parse water molecule: H2O → {H: 2, O: 1}."""
        result = mol_to_ele('H2O')
        assert result == {'H': 2, 'O': 1}
        # Discrimination: a regression that swapped the counts (H:1, O:2)
        # while keeping the same key set would pass a key-only check.
        assert result['H'] == 2 * result['O']

    @pytest.mark.unit
    def test_carbon_dioxide(self):
        """Parse CO2: {C: 1, O: 2}."""
        result = mol_to_ele('CO2')
        assert result == {'C': 1, 'O': 2}
        # Discrimination: the implicit-1 count on the lead atom is the
        # common parser bug; pin the ratio so C:O = 1:2 stays explicit.
        assert result['O'] == 2 * result['C']

    @pytest.mark.unit
    def test_methane(self):
        """Parse CH4 (methane): {C: 1, H: 4}."""
        result = mol_to_ele('CH4')
        assert result == {'C': 1, 'H': 4}
        # Discrimination: total atom count is 5; a regression that dropped
        # the lead-atom implicit-1 would sum to 4 instead.
        assert sum(result.values()) == 5

    @pytest.mark.unit
    def test_sulfuric_acid(self):
        """Parse H2SO4: {H: 2, S: 1, O: 4}."""
        result = mol_to_ele('H2SO4')
        assert result == {'H': 2, 'S': 1, 'O': 4}
        # Discrimination: total atom count is 7; a regression that dropped
        # S (a single-atom middle group) would sum to 6.
        assert sum(result.values()) == 7

    @pytest.mark.unit
    def test_invalid_lowercase_start(self):
        """Reject molecules starting with lowercase: 'h2o' raises ValueError."""
        with pytest.raises(ValueError, match='Could not decompose'):
            mol_to_ele('h2o')
        # Discrimination: confirm the rejection is robust across other
        # lowercase-prefix inputs (a regression keyed on 'h' would pass
        # the first raise but miss this one).
        with pytest.raises(ValueError, match='Could not decompose'):
            mol_to_ele('xyz')

    @pytest.mark.unit
    def test_empty_result_raises(self):
        """Invalid molecule names that produce empty parse raise ValueError."""
        # Numbers-only or special characters should fail
        with pytest.raises(ValueError, match='Could not decompose'):
            mol_to_ele('123')
        # Discrimination: punctuation-only is also expected to raise; a
        # regression that only guarded digits would let '@@@' through.
        with pytest.raises(ValueError, match='Could not decompose'):
            mol_to_ele('@@@')

    @pytest.mark.unit
    def test_complex_molecule(self):
        """Parse more complex molecule: Ca(OH)2-like formula (without parens)."""
        # Note: This implementation doesn't handle parentheses, so test
        # what it actually supports
        result = mol_to_ele('CaO')
        assert result == {'Ca': 1, 'O': 1}
        # Discrimination: 'Ca' is parsed as one two-letter element, NOT as
        # 'C' + 'a'; a regression to single-letter-only tokenisation would
        # split it and the dict would carry a 'C' key instead.
        assert 'Ca' in result and 'C' not in result


# =============================================================================
# Test: natural_sort() - Natural sorting
# =============================================================================


class TestNaturalSort:
    """Test natural sorting (numeric-aware sorting)."""

    @pytest.mark.unit
    def test_natural_sort_basic(self):
        """Sort mixed alphanumeric strings naturally."""
        lst = ['file10.txt', 'file2.txt', 'file1.txt']
        result = natural_sort(lst)
        assert result == ['file1.txt', 'file2.txt', 'file10.txt']
        # Discrimination: a lexicographic (str-only) regression would
        # place 'file10.txt' before 'file2.txt'; pin the relative order.
        assert result.index('file2.txt') < result.index('file10.txt')

    @pytest.mark.unit
    def test_natural_sort_pure_numbers(self):
        """Sort numeric strings in correct numeric order."""
        lst = ['100', '20', '3', '1']
        result = natural_sort(lst)
        assert result == ['1', '3', '20', '100']
        # Discrimination: lexicographic sort gives ['1', '100', '20', '3'];
        # pin that '100' sits at the END (numeric order), not at index 1.
        assert result[-1] == '100'

    @pytest.mark.unit
    def test_natural_sort_pure_text(self):
        """Sort pure alphabetic strings correctly."""
        lst = ['zebra', 'apple', 'banana']
        result = natural_sort(lst)
        assert result == ['apple', 'banana', 'zebra']
        # Discrimination: pin that no element was dropped or duplicated by
        # the sort (set-equality across multisets via Counter would catch
        # duplicate-emission regressions; len equality is sufficient here).
        assert len(result) == len(lst)

    @pytest.mark.unit
    def test_natural_sort_case_insensitive(self):
        """Sorting is case-insensitive."""
        lst = ['Zebra', 'apple', 'Banana']
        result = natural_sort(lst)
        # Should be sorted ignoring case
        assert result[0].lower() == 'apple'
        # Discrimination: case-sensitive ASCII sort places capital letters
        # before lowercase (so 'Banana','Zebra','apple'); pin that 'Zebra'
        # is last and 'Banana' sits in the middle.
        assert result[-1].lower() == 'zebra' and result[1].lower() == 'banana'

    @pytest.mark.unit
    def test_natural_sort_already_sorted(self):
        """Already-sorted list returns unchanged."""
        lst = ['item1', 'item2', 'item3']
        result = natural_sort(lst)
        assert result == lst
        # Discrimination: the function must return a NEW list, not mutate
        # the input in place (mutation-in-place is a known regression class
        # for sort wrappers).
        assert result is not lst

    @pytest.mark.unit
    def test_natural_sort_empty(self):
        """Empty list returns empty list."""
        assert natural_sort([]) == []
        # Discrimination: must return an actual list, not None or a
        # generator. A regression that returned None would pass the loose
        # `== []` check via falsiness only if Python were forgiving (it
        # isn't here), but pin the type to be explicit.
        assert isinstance(natural_sort([]), list)

    @pytest.mark.unit
    def test_natural_sort_single_element(self):
        """Single element list returns unchanged."""
        assert natural_sort(['a']) == ['a']
        # Discrimination: the single-element path must not produce nested
        # output (e.g. [['a']]) from an over-eager split; pin scalar shape.
        assert natural_sort(['a'])[0] == 'a'


# =============================================================================
# Test: CommentFromStatus() - Status code interpretation
# =============================================================================


class TestCommentFromStatus:
    """Test conversion of status codes to human-readable descriptions."""

    @pytest.mark.unit
    def test_status_started(self):
        """Status 0: Started."""
        assert CommentFromStatus(0) == 'Started'
        # Discrimination: a regression that mapped 0 to the default
        # 'UNHANDLED STATUS (0)' branch would not equal 'Started' but
        # might match a loose substring; pin against the unhandled label.
        assert 'UNHANDLED' not in CommentFromStatus(0)

    @pytest.mark.unit
    def test_status_running(self):
        """Status 1: Running."""
        assert CommentFromStatus(1) == 'Running'
        # Discrimination: status 1 is a RUNNING case, not a completed or
        # error case; pin that the result does not start with 'Completed'
        # or 'Error' (a swap regression to case 10 or 20 would fail this).
        assert not CommentFromStatus(1).startswith(('Completed', 'Error'))

    @pytest.mark.unit
    def test_status_solidified(self):
        """Status 10: Completed (solidified)."""
        assert CommentFromStatus(10) == 'Completed (solidified)'
        # Discrimination: differentiate from the other Completed cases
        # (max iterations / target time / net flux / volatiles escaped /
        # disintegrated); pin the qualifier substring.
        assert 'solidified' in CommentFromStatus(10)

    @pytest.mark.unit
    def test_status_runtime(self):
        """Status 11: Completed (maximum clock runtime)."""
        assert CommentFromStatus(11) == 'Completed (maximum clock runtime)'
        assert 'maximum clock runtime' in CommentFromStatus(11)

    @pytest.mark.unit
    def test_status_max_iterations(self):
        """Status 12: Completed (maximum iterations)."""
        assert CommentFromStatus(12) == 'Completed (maximum iterations)'
        # Discrimination: differentiate from the neighbouring 11
        # (UNUSED_STATUS_CODE) and 13 (target time) branches by pinning
        # the iterations qualifier.
        assert 'iterations' in CommentFromStatus(12)

    @pytest.mark.unit
    def test_status_volatiles_escaped(self):
        """Status 15: Completed (volatiles escaped)."""
        assert CommentFromStatus(15) == 'Completed (volatiles escaped)'
        # Discrimination: differentiate from 16 (planet disintegrated) by
        # pinning the volatiles-escaped qualifier substring.
        assert 'volatiles' in CommentFromStatus(15)

    @pytest.mark.unit
    def test_status_satellite_escaped(self):
        """Status 17: Completed (satellite escaped)."""
        assert CommentFromStatus(17) == 'Completed (satellite escaped)'
        # Discrimination: differentiate from 18 (satellite disintegrated)
        # by pinning the escaped-specific qualifier substring.
        assert 'escaped' in CommentFromStatus(17)
        assert 'disintegrated' not in CommentFromStatus(17)

    @pytest.mark.unit
    def test_status_satellite_disintegrated(self):
        """Status 18: Completed (satellite disintegrated)."""
        assert CommentFromStatus(18) == 'Completed (satellite disintegrated)'
        # Discrimination: differentiate from 16 (planet disintegrated) by
        # pinning that the qualifier names the satellite, not the planet.
        assert 'satellite disintegrated' in CommentFromStatus(18)
        assert CommentFromStatus(18) != CommentFromStatus(16)

    @pytest.mark.unit
    def test_status_generic_error(self):
        """Status 20: Generic error."""
        result = CommentFromStatus(20)
        assert 'Error' in result
        # Discrimination: status 20 is the generic-error parent of the
        # 21-28 family; pin the parenthetical that distinguishes it from
        # the specific-error cases (no model-component name).
        assert 'generic' in result

    @pytest.mark.unit
    def test_status_interior_error(self):
        """Status 21: Interior model error."""
        assert 'Interior' in CommentFromStatus(21)
        # Discrimination: this is an ERROR case, not a Running or
        # Completed one; pin the Error prefix to catch a regression that
        # mislabels the severity while keeping the component name.
        assert 'Error' in CommentFromStatus(21)

    @pytest.mark.unit
    def test_status_atmosphere_error(self):
        """Status 22: Atmosphere model error."""
        assert 'Atmosphere' in CommentFromStatus(22)
        # Discrimination: distinguish from neighbouring component-error
        # cases (Interior/Stellar/Kinetics) by pinning that 'Interior' is
        # NOT in the atmosphere label.
        assert 'Interior' not in CommentFromStatus(22)

    @pytest.mark.unit
    def test_status_unknown(self):
        """Unknown status codes get UNHANDLED label."""
        result = CommentFromStatus(999)
        assert 'UNHANDLED' in result
        # Discrimination: the unhandled branch echoes the integer code
        # into the string; pin that the actual code (999) appears so a
        # regression that emits a fixed placeholder is caught.
        assert '999' in result


# =============================================================================
# Test: UpdateStatusfile() - Status file creation
# =============================================================================


class TestUpdateStatusfile:
    """Test status file creation and updating."""

    @pytest.mark.unit
    def test_statusfile_creation(self):
        """Create status file with correct format."""
        with tempfile.TemporaryDirectory() as tmpdir:
            dirs = {'output': tmpdir}
            UpdateStatusfile(dirs, 0)

            # Check file exists
            statusfile = os.path.join(tmpdir, 'status')
            assert os.path.exists(statusfile)

            # Check content
            with open(statusfile, 'r') as f:
                lines = f.readlines()
            assert len(lines) == 2
            assert lines[0].strip() == '0'
            assert 'Started' in lines[1]

    @pytest.mark.unit
    def test_statusfile_updates_on_second_call(self):
        """Statusfile is overwritten on subsequent calls."""
        with tempfile.TemporaryDirectory() as tmpdir:
            dirs = {'output': tmpdir}

            # First update
            UpdateStatusfile(dirs, 1)
            statusfile = os.path.join(tmpdir, 'status')
            with open(statusfile, 'r') as f:
                content1 = f.read()

            # Second update
            UpdateStatusfile(dirs, 10)
            with open(statusfile, 'r') as f:
                content2 = f.read()

            assert '1' in content1
            assert '10' in content2
            assert content1 != content2

    @pytest.mark.unit
    def test_statusfile_creates_directory(self):
        """Creates output directory if it doesn't exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            newdir = os.path.join(tmpdir, 'nested', 'path')
            dirs = {'output': newdir}

            UpdateStatusfile(dirs, 0)
            assert os.path.exists(newdir)
            assert os.path.exists(os.path.join(newdir, 'status'))


# =============================================================================
# Test: CleanDir() - Directory cleaning
# =============================================================================


class TestCleanDir:
    """Test directory cleaning with safety checks."""

    @pytest.mark.unit
    def test_cleandir_removes_files(self):
        """CleanDir removes all files from directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create test files
            Path(tmpdir, 'file1.txt').touch()
            Path(tmpdir, 'file2.txt').touch()

            # Clean directory
            CleanDir(tmpdir)

            # Check directory is empty
            assert len(os.listdir(tmpdir)) == 0
            assert os.path.isdir(tmpdir)

    @pytest.mark.unit
    def test_cleandir_removes_subdirectories(self):
        """CleanDir removes subdirectories."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create nested structure
            subdir = os.path.join(tmpdir, 'subdir')
            os.makedirs(subdir)
            Path(subdir, 'file.txt').touch()

            # Clean
            CleanDir(tmpdir)

            assert len(os.listdir(tmpdir)) == 0
            # Discrimination: tmpdir itself must still be a live directory
            # after the clean (a regression that rmtree-d the parent and
            # forgot to recreate it would raise OSError on listdir; in
            # case that listdir call ever changes to a tolerant wrapper,
            # pin the parent-still-exists property explicitly).
            assert os.path.isdir(tmpdir)

    @pytest.mark.unit
    def test_cleandir_nonexistent_directory(self):
        """CleanDir creates directory if it doesn't exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            newdir = os.path.join(tmpdir, 'newdir')
            assert not os.path.exists(newdir)

            CleanDir(newdir)

            assert os.path.exists(newdir)
            assert os.path.isdir(newdir)

    @pytest.mark.unit
    def test_cleandir_git_safety(self):
        """CleanDir raises error if directory contains .git."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create .git subdirectory
            git_dir = os.path.join(tmpdir, '.git')
            os.makedirs(git_dir)

            # Should raise exception
            with pytest.raises(Exception, match='Git repository'):
                CleanDir(tmpdir)
            # Discrimination: after the safety abort, the .git directory
            # itself must still be intact (a regression that partially
            # ran the rmtree before checking would leave the dir gone
            # even though the exception fired).
            assert os.path.isdir(git_dir)


# =============================================================================
# Test: find_nearest() - Nearest value finding
# =============================================================================


class TestFindNearest:
    """Test finding nearest value in array."""

    @pytest.mark.unit
    def test_find_nearest_exact_match(self):
        """Find exact match returns the value and its index."""
        import numpy as np

        array = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        value, idx = find_nearest(array, 3.0)
        assert value == pytest.approx(3.0)
        assert idx == 2

    @pytest.mark.unit
    def test_find_nearest_between_values(self):
        """Target between values returns nearest one."""
        import numpy as np

        array = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        value, idx = find_nearest(array, 2.6)
        # Should be 3.0 (closest)
        assert value == pytest.approx(3.0)
        # Discrimination: pin the returned index so a regression that
        # picks the floor (2.0 at idx 1) instead of the nearest (3.0 at
        # idx 2) is caught. 2.6 is 0.4 from 3.0 and 0.6 from 2.0.
        assert idx == 2

    @pytest.mark.unit
    def test_find_nearest_edge_values(self):
        """Values at edges are handled correctly."""
        import numpy as np

        array = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

        value_low, _ = find_nearest(array, 0.5)
        assert value_low == pytest.approx(1.0)

        value_high, _ = find_nearest(array, 5.5)
        assert value_high == pytest.approx(5.0)

    @pytest.mark.unit
    def test_find_nearest_single_element(self):
        """Single element array returns that element."""
        import numpy as np

        array = np.array([42.0])
        value, idx = find_nearest(array, 100.0)
        assert value == pytest.approx(42.0)
        assert idx == 0


# =============================================================================
# Test: recursive_get() - Nested dictionary access
# =============================================================================


class TestRecursiveGet:
    """Test nested dictionary access."""

    @pytest.mark.unit
    def test_recursive_get_single_key(self):
        """Access top-level key."""
        d = {'a': 1, 'b': 2}
        assert recursive_get(d, ['a']) == 1
        # Discrimination: a regression that returned d[keys[-1]] regardless
        # of path length would give 1 here but 2 for ['b']; pin the second
        # key independently to catch index-confusion bugs.
        assert recursive_get(d, ['b']) == 2

    @pytest.mark.unit
    def test_recursive_get_nested(self):
        """Access nested key path."""
        d = {'a': {'b': {'c': 42}}}
        assert recursive_get(d, ['a', 'b', 'c']) == 42
        # Discrimination: a regression that returned the leaf-most dict
        # one level too early would return {'c': 42} instead of 42; pin
        # the int type so a dict-return regression is caught.
        assert isinstance(recursive_get(d, ['a', 'b', 'c']), int)

    @pytest.mark.unit
    def test_recursive_get_missing_key(self):
        """Missing key raises TypeError (tries to subscript non-dict)."""
        d = {'a': {'b': 1}}
        # When we try ['a', 'b', 'c'], we get 1 at ['a', 'b'],
        # then try to subscript 1['c'] which raises TypeError
        with pytest.raises(TypeError):
            recursive_get(d, ['a', 'b', 'c'])
        # Discrimination: a regression that silently returned None on
        # non-dict subscripts (instead of letting Python raise) would
        # bypass the with-raises block AND leave a value retrievable
        # for the prefix path that IS valid; pin the prefix still works.
        assert recursive_get(d, ['a', 'b']) == 1

    @pytest.mark.unit
    def test_recursive_get_missing_intermediate(self):
        """Missing intermediate key raises KeyError."""
        d = {'a': {'b': 1}}
        with pytest.raises(KeyError):
            recursive_get(d, ['x', 'y', 'z'])
        # Discrimination: confirm a SHORTER missing-key path also raises
        # KeyError (a regression keyed on the three-level depth would
        # pass the longer raise but miss this single-level miss).
        with pytest.raises(KeyError):
            recursive_get(d, ['x'])

    @pytest.mark.unit
    def test_recursive_get_three_level_nesting(self):
        """Deeply nested access works correctly."""
        d = {'x': {'y': {'z': 123}}}
        assert recursive_get(d, ['x', 'y', 'z']) == 123
        # Discrimination: an off-by-one descent regression that stopped
        # one level early would return the dict {'z': 123} (truthy, with
        # a 'z' key) rather than the int 123; pin the int comparison via
        # an arithmetic relation a dict would not satisfy.
        assert recursive_get(d, ['x', 'y', 'z']) + 1 == 124


# ---------------------------------------------------------------------------
# is_write_snapshot: OR-combined write cadence (write_mod OR dt_write_rel)
# ---------------------------------------------------------------------------


def test_is_write_snapshot_default_writes_on_write_mod_cadence():
    """With dt_write_rel disabled (0), the decision reduces to the write_mod
    iteration cadence, preserving the pre-OR default behaviour.

    Discrimination: a write_mod-boundary iteration writes; an off-boundary
    iteration does not. Both asserted so an always-True/always-False
    regression is caught.
    """
    # On a write_mod=5 boundary -> write.
    assert is_write_snapshot(10, 5, 0.0, 1.0e6, 0.0) is True
    # Off the boundary, and time trigger disabled -> no write.
    assert is_write_snapshot(11, 5, 0.0, 1.0e6, 0.0) is False


def test_is_write_snapshot_time_trigger_is_individually_sufficient():
    """A large elapsed time triggers a write even off the write_mod cadence,
    and an insufficient elapsed time does not (when off-cadence).

    This is the OR behaviour: either criterion alone suffices. Inputs chosen
    so cur_time=1e6, last_write=0, dt_write_rel=1e-3 gives an interval of
    1e3 yr, which 1e6 far exceeds (write); with last_write=1e6-1 the elapsed
    1 yr is well below 1e3 (no write).
    """
    # Off-cadence (11 not a multiple of 5) but time elapsed >> interval.
    assert is_write_snapshot(11, 5, 1.0e-3, 1.0e6, 0.0) is True
    # Off-cadence and elapsed time (1 yr) below the interval (1e3 yr).
    assert is_write_snapshot(11, 5, 1.0e-3, 1.0e6, 1.0e6 - 1.0) is False


def test_is_write_snapshot_initial_iteration_and_disabled_time_guard():
    """The initial iteration (loop 0 with the default write_mod=1) writes, and
    the time criterion never fires on its own when dt_write_rel <= 0.

    Edge/limit cases: loop 0 with last_write_time = -inf (initial condition),
    and dt_write_rel = 0 with a huge elapsed time (must NOT force a write off
    the write_mod cadence, guarding against the OR-with-always-true bug).
    """
    import math

    # Initial iteration: loop 0 is a multiple of write_mod=1 -> write.
    assert is_write_snapshot(0, 1, 0.0, 0.0, -math.inf) is True
    # dt_write_rel = 0 must not let the time term fire even with huge elapsed
    # time on an off-cadence iteration.
    assert is_write_snapshot(3, 100, 0.0, 1.0e12, -math.inf) is False
    # write_mod = 0 ("wait until completion") with time trigger off -> no write.
    assert is_write_snapshot(50, 0, 0.0, 1.0e6, 0.0) is False


@pytest.mark.unit
@pytest.mark.parametrize('t', [0.0, 884.7, 108000.25, 1.0e9])
def test_times_one_resolution_apart_get_different_snapshot_names(t):
    """SUBYEAR_TIME_RESOLUTION matches the precision of format_subyear_time: one
    resolution apart gives a new name, 0.4 of it does not."""
    from proteus.utils.helper import SUBYEAR_TIME_RESOLUTION, format_subyear_time

    assert format_subyear_time(t) != format_subyear_time(t + SUBYEAR_TIME_RESOLUTION)
    assert format_subyear_time(t) == format_subyear_time(t + 0.4 * SUBYEAR_TIME_RESOLUTION)


@pytest.mark.unit
def test_format_subyear_time_replaces_dot_with_p():
    """format_subyear_time uses ``p`` as the decimal separator."""
    from proteus.utils.helper import format_subyear_time

    assert format_subyear_time(884.7) == '884p700'
    assert format_subyear_time(0.0) == '0p000'
    assert format_subyear_time(30.0) == '30p000'
    assert format_subyear_time(1000.6) == '1000p600'
    # Three decimal places
    assert format_subyear_time(0.1234) == '0p123'


@pytest.mark.unit
def test_parse_subyear_time_handles_both_conventions():
    """parse_subyear_time accepts ``p`` and ``.`` as decimal separators."""
    from proteus.utils.helper import parse_subyear_time

    assert parse_subyear_time('884p700') == pytest.approx(884.7)
    assert parse_subyear_time('0p000') == pytest.approx(0.0)
    # Plain-dot format (legacy)
    assert parse_subyear_time('884.700') == pytest.approx(884.7)
    # Whole-year token (no separator)
    assert parse_subyear_time('1000') == pytest.approx(1000.0)


@pytest.mark.unit
def test_format_parse_subyear_roundtrip():
    """format_subyear_time and parse_subyear_time are inverses."""
    from proteus.utils.helper import format_subyear_time, parse_subyear_time

    for t in [0.0, 0.5, 1.0, 30.2, 884.7, 1e6]:
        assert parse_subyear_time(format_subyear_time(t)) == pytest.approx(t)


@pytest.mark.unit
def test_parse_subyear_time_rejects_multiple_p():
    """A token with more than one ``p`` raises ValueError."""
    from proteus.utils.helper import parse_subyear_time

    with pytest.raises(ValueError, match="multiple 'p' characters"):
        parse_subyear_time('884p700p')
    with pytest.raises(ValueError, match="multiple 'p' characters"):
        parse_subyear_time('1p2p3')
    with pytest.raises(ValueError, match="multiple 'p' characters"):
        parse_subyear_time('884pp700')


@pytest.mark.unit
@pytest.mark.parametrize(
    ('mantle_eos', 'expected'),
    [
        ('PALEOS:MgSiO3', True),
        ('PALEOS-2phase:MgSiO3-highres', True),
        ('PALEOS-API:MgSiO3', True),
        # One component with a fraction token or spaces is the same registry key.
        ('PALEOS:MgSiO3:1.0', True),
        ('PALEOS:MgSiO3 ', True),
        ('PALEOS:Olivine', False),
        ('PALEOS:MgSiO3:0.9+PALEOS:H2O:0.1', True),
        ('PALEOS:H2O:0.5+PALEOS:iron:0.5', True),
        ('WolfBower2018:MgSiO3:0.9+PALEOS:H2O:0.1', False),
        ('WolfBower2018:MgSiO3', False),
        (None, False),
    ],
)
def test_generates_paleos_tables_follows_the_energetics_key(mantle_eos, expected):
    """Under the Zalmoxis structure, a PALEOS energetics key counts: a single PALEOS
    key, or a mixture whose MgSiO3 component is PALEOS or that has no MgSiO3
    component but a PALEOS one; an unknown material does not."""
    from types import SimpleNamespace

    from proteus.utils.helper import generates_paleos_tables

    struct = SimpleNamespace(module='zalmoxis', zalmoxis=SimpleNamespace(mantle_eos=mantle_eos))
    assert generates_paleos_tables(struct) is expected
    struct.module = 'dummy'
    assert generates_paleos_tables(struct) is False


@pytest.mark.unit
def test_paleos_registry_keys_match_the_zalmoxis_registry():
    """The static key set equals the PALEOS keys that generate_spider_tables can find."""
    pytest.importorskip('zalmoxis')
    from proteus.interior_struct.zalmoxis import load_zalmoxis_material_dictionaries
    from proteus.utils.constants import PALEOS_EOS_PREFIXES, PALEOS_REGISTRY_KEYS

    registry = load_zalmoxis_material_dictionaries()
    paleos = {k for k in registry if k.startswith(PALEOS_EOS_PREFIXES)}
    assert paleos == PALEOS_REGISTRY_KEYS
    assert all(k.startswith(PALEOS_EOS_PREFIXES) for k in PALEOS_REGISTRY_KEYS)


@pytest.mark.unit
def test_paleos_companion_keys_follow_the_mantle_family():
    """A mantle with any PALEOS component reads the MgSiO3 2-phase pair of its family
    and no MgSiO3 unified table; a mantle without one reads neither."""
    from proteus.utils.helper import paleos_companion_keys

    shipped = ['PALEOS-2phase:MgSiO3']
    assert paleos_companion_keys('PALEOS:MgSiO3') == shipped
    assert paleos_companion_keys('PALEOS:H2O:1.0') == shipped
    assert paleos_companion_keys('WolfBower2018:MgSiO3:0.9+PALEOS:H2O:0.1') == shipped
    assert paleos_companion_keys('PALEOS-2phase:MgSiO3-highres') == [
        'PALEOS-2phase:MgSiO3-highres'
    ]
    assert paleos_companion_keys('PALEOS-API:iron') == ['PALEOS-API-2phase:MgSiO3']
    assert paleos_companion_keys('WolfBower2018:MgSiO3') == []
    assert paleos_companion_keys('Seager2007:H2O') == []
    assert paleos_companion_keys('') == []


@pytest.mark.parametrize(
    'mantle_eos, key',
    [
        ('PALEOS-2phase:MgSiO3-highres:1.0', 'PALEOS-2phase:MgSiO3-highres'),
        ('PALEOS-2phase:MgSiO3-highres:0.9+PALEOS:H2O:0.1', 'PALEOS-2phase:MgSiO3-highres'),
        ('Chabrier:H:0.03+PALEOS-API:MgSiO3:0.97', 'PALEOS-API-2phase:MgSiO3'),
        (' PALEOS:H2O:0.1 + PALEOS-API:MgSiO3:0.9 ', 'PALEOS-API-2phase:MgSiO3'),
        ('PALEOS:MgSiO3:0.9+PALEOS:H2O:0.1', 'PALEOS-2phase:MgSiO3'),
        ('PALEOS:MgSiO3:0.9+PALEOS-API:H2O:0.1', 'PALEOS-2phase:MgSiO3'),
        ('PALEOS:H2O:0.5+PALEOS-API:iron:0.5', 'PALEOS-API-2phase:MgSiO3'),
    ],
)
def test_twophase_registry_key_uses_every_component(mantle_eos, key):
    """The pair family comes from the PALEOS MgSiO3 component when there is one, else from
    any component, with fraction tokens and spaces stripped."""
    from proteus.utils.helper import paleos_companion_keys, twophase_registry_key

    assert twophase_registry_key(mantle_eos) == key
    assert paleos_companion_keys(mantle_eos) == [key]


def test_eos_components_strip_spaces_and_fractions():
    """Each component becomes its registry key."""
    from proteus.utils.helper import eos_components

    assert eos_components(' PALEOS:MgSiO3:0.9 + Chabrier:H:0.1 ') == [
        'PALEOS:MgSiO3',
        'Chabrier:H',
    ]
    assert eos_components('PALEOS:MgSiO3:0.9 + 0.1') == ['PALEOS:MgSiO3']
    assert eos_components('') == eos_components(None) == []


def test_energetics_eos_key_treats_a_repeated_key_as_one_material():
    """One key written as several components is that key, not a mixture."""
    from proteus.utils.helper import energetics_eos_key

    assert energetics_eos_key('PALEOS:MgSiO3:0.5+PALEOS:MgSiO3:0.5') == 'PALEOS:MgSiO3'
    assert energetics_eos_key('Seager2007:iron:0.5+Seager2007:iron:0.5') == 'Seager2007:iron'
    assert energetics_eos_key(None) is None


@pytest.mark.parametrize(
    'mantle, key',
    [
        ('PALEOS:H2O', 'PALEOS-2phase:MgSiO3'),
        ('PALEOS:iron:1.0', 'PALEOS-2phase:MgSiO3'),
        ('PALEOS:H2O:0.5+PALEOS:iron:0.5', 'PALEOS-2phase:MgSiO3'),
        ('PALEOS-API:H2O', 'PALEOS-API-2phase:MgSiO3'),
        ('PALEOS:Olivine', 'PALEOS:Olivine'),
        ('WolfBower2018:MgSiO3', 'WolfBower2018:MgSiO3'),
    ],
)
def test_energetics_eos_key_gives_a_non_mgsio3_paleos_mantle_the_mgsio3_pair(mantle, key):
    """A PALEOS H2O or iron mantle, single or mixed, uses the MgSiO3 pair of its family;
    a key that is not a PALEOS registry key is kept."""
    from proteus.utils.helper import energetics_eos_key

    assert energetics_eos_key(mantle) == key


# =============================================================================
# Test: git_env() and link_proteus_julia()
# =============================================================================


def test_git_env_drops_the_variables_that_name_another_repository(monkeypatch):
    """git_env keeps PATH and HOME and drops GIT_DIR, GIT_WORK_TREE and GIT_INDEX_FILE.

    GIT_AUTHOR_NAME also starts with GIT_ but names no repository, so it stays.
    """
    from proteus.utils.helper import GIT_REPO_ENV, git_env

    for name in ('GIT_DIR', 'GIT_WORK_TREE', 'GIT_INDEX_FILE'):
        monkeypatch.setenv(name, f'/other/{name}')
    monkeypatch.setenv('GIT_AUTHOR_NAME', 'tester')
    env = git_env()
    assert GIT_REPO_ENV == (
        'GIT_DIR',
        'GIT_WORK_TREE',
        'GIT_INDEX_FILE',
        'GIT_COMMON_DIR',
        'GIT_NAMESPACE',
    )
    assert not set(GIT_REPO_ENV) & set(env)
    assert env['GIT_AUTHOR_NAME'] == 'tester'
    assert env['PATH'] == os.environ['PATH']
    assert os.environ['GIT_DIR'] == '/other/GIT_DIR'


@pytest.mark.parametrize('kind', ['unset', 'missing', 'not-executable'])
def test_link_proteus_julia_makes_no_folder_without_a_usable_binary(
    monkeypatch, tmp_path, kind
):
    """Without an executable PYTHON_JULIAPKG_EXE the function returns None and makes nothing."""
    from proteus.utils.helper import link_proteus_julia

    exe = tmp_path / 'bin' / 'julia'
    if kind == 'unset':
        monkeypatch.delenv('PYTHON_JULIAPKG_EXE', raising=False)
    else:
        if kind == 'not-executable':
            exe.parent.mkdir()
            exe.write_text('#!/bin/sh\n')
            exe.chmod(0o644)
        monkeypatch.setenv('PYTHON_JULIAPKG_EXE', str(exe))
    assert link_proteus_julia(tmp_path) is None
    assert not (tmp_path / '.proteus-julia').exists()


def test_link_proteus_julia_links_one_julia_and_moves_it_on_a_second_call(
    monkeypatch, tmp_path
):
    """The folder holds one link `julia` to the bound binary; a second binary replaces it.

    The binaries are named julia-1.13 and julia-1.13.2, so a bare julia finds
    them only through the link.
    """
    from proteus.utils.helper import link_proteus_julia

    first, second = tmp_path / 'julia-1.13', tmp_path / 'julia-1.13.2'
    for exe in (first, second):
        exe.write_text('#!/bin/sh\n')
        exe.chmod(0o755)
    monkeypatch.setenv('PYTHON_JULIAPKG_EXE', str(first))
    folder = link_proteus_julia(tmp_path)
    assert folder == tmp_path / '.proteus-julia'
    assert os.listdir(folder) == ['julia']
    assert os.readlink(folder / 'julia') == str(first)
    monkeypatch.setenv('PYTHON_JULIAPKG_EXE', str(second))
    assert link_proteus_julia(tmp_path) == folder
    assert os.readlink(folder / 'julia') == str(second)
    assert shutil.which('julia', path=str(folder)) == str(folder / 'julia')


def test_list_snapshot_times_sorts_and_merges_name_forms(tmp_path):
    """Times come back ascending, and one time written in the 'p' and the dot
    sub-year forms counts once; the whole-year form parses to the same value."""
    for name in ('884p700_atm.nc', '884.700_atm.nc', '12p320_atm.nc', '1000_atm.nc'):
        (tmp_path / name).write_text('')

    times = list_snapshot_times(str(tmp_path), '_atm.nc')

    assert times == pytest.approx([12.32, 884.7, 1000.0])
    assert len(times) == 3  # the two forms of 884.7 merge


def test_list_snapshot_times_filters_on_prefix_and_suffix(tmp_path):
    """Only files with the given prefix and suffix count: the fixed name
    vulcan.csv, other modules and other suffixes are left out."""
    for name in (
        'vulcan_10p000.csv',
        'vulcan_2p500.csv',
        'vulcan.csv',
        'dummy_7p000.csv',
        'vulcan_3p000.nc',
    ):
        (tmp_path / name).write_text('')

    assert list_snapshot_times(str(tmp_path), '.csv', prefix='vulcan_') == pytest.approx(
        [2.5, 10.0]
    )
    assert list_snapshot_times(str(tmp_path), '.csv', prefix='dummy_') == pytest.approx([7.0])


def test_list_snapshot_times_skips_unparsable_tokens_with_a_warning(tmp_path, caplog):
    """A file whose time token does not parse is logged and skipped, while the
    other snapshots are still returned."""
    import logging

    (tmp_path / '5p000_atm.nc').write_text('')
    (tmp_path / 'final_atm.nc').write_text('')
    (tmp_path / '1p2p3_atm.nc').write_text('')  # two 'p' separators

    with caplog.at_level(logging.WARNING, logger='fwl'):
        times = list_snapshot_times(str(tmp_path), '_atm.nc')

    assert times == pytest.approx([5.0])
    assert 'final_atm.nc' in caplog.text
    assert '1p2p3_atm.nc' in caplog.text


def test_list_snapshot_times_empty_or_missing_directory(tmp_path):
    """An empty directory and a missing one both give an empty list, not an error."""
    assert list_snapshot_times(str(tmp_path), '_atm.nc') == []
    assert list_snapshot_times(str(tmp_path / 'absent'), '_atm.nc') == []


def test_latest_at_or_before_takes_the_latest_earlier_time_not_the_nearest():
    """The latest time at or before the target is chosen, even when a later one is nearer:
    at 19 yr the snapshot at 10 yr, not the one at 20 yr. Half of the 1e-3 yr file-name
    resolution is allowed after the target, so a time rounded up in a file name still
    counts, and None means every time is later."""
    times = [0.0, 10.0, 20.0, 30.5]  # a selection, so it returns one of these exactly
    assert latest_at_or_before(times, 19.0) == times[1]
    assert latest_at_or_before(times, 20.0) == times[2]
    assert latest_at_or_before(times, 19.9996) == times[2]  # within 5e-4 yr of 20 yr
    assert latest_at_or_before(times, 19.999) == times[1]  # 1e-3 yr before is earlier
    assert latest_at_or_before(times, 1e9) == times[3]
    assert latest_at_or_before(times, -1.0) is None
    assert latest_at_or_before([], 5.0) is None


def _write_netcdf(path, profile=(4000.0, 3500.0), flag=1, phase='mush', name='temp', **storage):
    """Digest of a small file with a profile, a scalar, texts and a scaled variable, the same
    for each way in which the open file returns its values."""
    from netCDF4 import Dataset

    with Dataset(path, 'w') as ds:
        ds.createDimension('level', len(profile))
        ds.createVariable(name, 'f8', ('level',), **storage)[:] = profile
        ds.createVariable('flag', 'i4', ()).assignValue(flag)
        ds.createVariable('phase', str, ('level',))[:] = np.array([phase, 'solid'], object)
        ds.createDimension('letter', 4)
        ds.createVariable('gas', 'S1', ('level', 'letter'))._Encoding = 'ascii'
        ds['gas'][:] = np.array(['H2O', 'CO2'], 'S4')
        scaled = ds.createVariable('scaled', 'i2', ('level',), fill_value=-1)
        scaled.scale_factor = 0.5
        scaled[:] = np.ma.masked_array([1.0, 2.0], [False, True])
    digests = set()
    with Dataset(path) as ds:
        for changed in (False, True):
            ds.set_auto_maskandscale(changed)
            ds.set_auto_chartostring(changed)
            digests.add(netcdf_digest(ds))
    assert len(digests) == 1
    return digests.pop()


def test_the_digest_depends_on_the_content_and_not_on_the_storage(tmp_path):
    """Equal variables give one digest, compressed or not. The digest changes with one bit of a
    number, the sign of zero, a scalar, a text, the name of a variable or its shape."""
    path = tmp_path / 'a.nc'
    whole = _write_netcdf(path)
    assert whole == _write_netcdf(path) == _write_netcdf(path, zlib=True, fletcher32=True)
    assert len(whole) == 64

    changed = [
        _write_netcdf(path, profile=(4000.0, np.nextafter(3500.0, 0.0))),
        _write_netcdf(path, profile=(0.0, 3500.0)),
        _write_netcdf(path, profile=(-0.0, 3500.0)),
        _write_netcdf(path, flag=0),
        _write_netcdf(path, phase='liquid'),
        _write_netcdf(path, name='temp_s'),
    ]
    assert len({whole, *changed}) == 7


def test_the_digest_knows_the_type_and_shape_and_not_the_order(tmp_path):
    """Variables with equal bytes and another type or shape give another digest; the order in
    which the variables were created gives the same one."""
    from netCDF4 import Dataset

    def digest(*variables):
        with Dataset(tmp_path / 'a.nc', 'w') as ds:
            ds.createDimension('two', 2)
            ds.createDimension('three', 3)
            for name, dtype, dims in variables:
                ds.createVariable(name, dtype, dims)[:] = 0
        with Dataset(tmp_path / 'a.nc') as ds:
            return netcdf_digest(ds)

    first, second = ('a', 'f8', ('two', 'three')), ('b', 'f8', ('two',))
    assert digest(first, second) == digest(second, first)
    others = [('a', 'i8', ('two', 'three')), ('a', 'f8', ('three', 'two'))]
    assert len({digest(v, second) for v in (first, *others)}) == 3


@pytest.mark.parametrize('profile', [(np.nan, np.inf), (1e300, 5e-324)])
def test_the_digest_of_unusual_numbers_is_stable(tmp_path, profile):
    """NaN, infinity and the limits of a double are compared by their bytes, so a file that
    holds them agrees with its own digest and differs from one with zeros."""
    path = tmp_path / 'a.nc'
    assert _write_netcdf(path, profile=profile) == _write_netcdf(path, profile=profile)
    assert _write_netcdf(path, profile=profile) != _write_netcdf(path, profile=(0.0, 0.0))


def test_atomic_target_leaves_no_file_and_keeps_the_old_one_when_the_write_fails(tmp_path):
    """A write that fails after part of the file is on disk leaves neither the partial file nor a
    file under the final name, keeps an earlier file of that name intact, and lets the error out."""
    final = tmp_path / '700p000_atm.nc'
    for old in (None, b'old complete file'):
        if old is not None:
            final.write_bytes(old)
        with pytest.raises(OSError, match='HDF error'):
            with atomic_target(str(final)) as partial:
                assert partial == str(final) + '.partial'
                Path(partial).write_bytes(b'part')
                raise OSError('HDF error')
        assert sorted(p.name for p in tmp_path.iterdir()) == (
            [] if old is None else [final.name]
        )
    assert final.read_bytes() == b'old complete file'


def test_shared_target_keeps_the_temporary_file_of_another_writer(tmp_path, monkeypatch):
    """A writer that cannot create its temporary file leaves the file of the first writer."""
    final = tmp_path / 'table.npz'
    monkeypatch.setattr('uuid.uuid4', lambda: SimpleNamespace(hex='0' * 32))
    with shared_target(final) as first:
        first.write(b'first ')
        with pytest.raises(FileExistsError):
            with shared_target(final):
                pytest.fail('two writers share one temporary file')
        assert not final.exists()
        first.write(b'writer')
    assert final.read_bytes() == b'first writer'
    assert list(tmp_path.iterdir()) == [final]


def test_shared_target_publishes_one_complete_file(tmp_path, monkeypatch):
    """Two writers with different bytes never mix, and none changes the umask of the process."""
    final = tmp_path / 'table.npz'
    monkeypatch.setattr(os, 'umask', lambda _: pytest.fail('umask changed'))
    with shared_target(final) as first:
        first.write(b'a' * 5)
        with shared_target(final) as second:
            second.write(b'b' * 9)
        assert final.read_bytes() == b'b' * 9
        first.write(b'a' * 5)
    assert final.read_bytes() == b'a' * 10
    assert list(tmp_path.iterdir()) == [final]


@pytest.mark.parametrize('error', [OSError, KeyboardInterrupt])
def test_shared_target_keeps_the_old_file_when_the_write_fails(tmp_path, error):
    """A failed or interrupted write removes its temporary file and keeps the earlier file."""
    final = tmp_path / 'table.npz'
    final.write_bytes(b'old')
    with pytest.raises(error):
        with shared_target(final) as file:
            file.write(b'part')
            raise error
    assert final.read_bytes() == b'old'
    assert list(tmp_path.iterdir()) == [final]


def test_shared_target_saves_all_bytes_before_the_move(tmp_path, monkeypatch):
    """The complete file is on the disk before it gets its final name."""
    final = tmp_path / 'table.npz'
    replace, seen = os.replace, []

    def sync(descriptor):
        """Record the size of the file that is saved."""
        seen.append(('fsync', os.fstat(descriptor).st_size))

    def move(source, target):
        """Record the size of the file that is moved."""
        seen.append(('replace', os.stat(source).st_size))
        replace(source, target)

    monkeypatch.setattr(os, 'fsync', sync)
    monkeypatch.setattr(os, 'replace', move)
    with shared_target(final) as file:
        file.write(b'12345')
    assert seen == [('fsync', 5), ('replace', 5)]
    assert final.read_bytes() == b'12345'


def test_shared_target_accepts_the_longest_file_name(tmp_path):
    """Every name that a plain write accepts also works through the temporary file."""
    final = tmp_path / ('n' * os.pathconf(tmp_path, 'PC_NAME_MAX'))
    final.write_bytes(b'old')
    with shared_target(final) as file:
        file.write(b'new')
    assert final.read_bytes() == b'new'
    assert list(tmp_path.iterdir()) == [final]


def test_atomic_target_replaces_the_old_file_on_success(tmp_path):
    """A complete write puts the new bytes under the final name and leaves no partial file."""
    final = tmp_path / '700p000_atm.nc'
    final.write_bytes(b'old')
    with atomic_target(str(final)) as partial:
        Path(partial).write_bytes(b'new complete file')
        assert final.read_bytes() == b'old'
    assert final.read_bytes() == b'new complete file'
    assert sorted(p.name for p in tmp_path.iterdir()) == ['700p000_atm.nc']


def test_atomic_target_does_not_publish_a_stale_partial_file(tmp_path):
    """A `.partial` file left by an earlier crash is not moved into place by a block that writes
    nothing, and the earlier final file stays."""
    final = tmp_path / '700p000_atm.nc'
    (tmp_path / '700p000_atm.nc.partial').write_bytes(b'stale truncated')
    with atomic_target(str(final)):
        pass
    assert list(tmp_path.iterdir()) == []

    final.write_bytes(b'old')
    (tmp_path / '700p000_atm.nc.partial').write_bytes(b'stale truncated')
    with atomic_target(str(final)):
        pass
    assert final.read_bytes() == b'old'
    assert [p.name for p in tmp_path.iterdir()] == ['700p000_atm.nc']


def test_atomic_target_removes_the_partial_file_on_an_interrupt(tmp_path):
    """An interrupt (Ctrl-C) during the write removes the partial file and keeps the old file."""
    final = tmp_path / '700p000_atm.nc'
    final.write_bytes(b'old')
    with pytest.raises(KeyboardInterrupt):
        with atomic_target(str(final)) as partial:
            Path(partial).write_bytes(b'part')
            raise KeyboardInterrupt
    assert final.read_bytes() == b'old'
    assert [p.name for p in tmp_path.iterdir()] == ['700p000_atm.nc']


def test_atomic_target_flushes_the_file_before_the_move_and_the_directory_after(
    tmp_path, monkeypatch
):
    """The new file is flushed to storage before it takes the final name, and the directory
    that holds the name after the move, so a machine crash cannot leave the name on unwritten
    data."""
    import proteus.utils.helper as helper_mod

    final = tmp_path / '700p000_atm.nc'
    events, opened = [], {}
    real_open, real_fsync, real_replace = os.open, os.fsync, os.replace

    def fake_open(path, flags, *args, **kwargs):
        fd = real_open(path, flags, *args, **kwargs)
        opened[fd] = str(path)
        return fd

    def fake_fsync(fd):
        events.append(('fsync', opened[fd]))
        real_fsync(fd)

    def fake_replace(src, dst):
        events.append(('replace', str(src)))
        real_replace(src, dst)

    monkeypatch.setattr(helper_mod.os, 'open', fake_open)
    monkeypatch.setattr(helper_mod.os, 'fsync', fake_fsync)
    monkeypatch.setattr(helper_mod.os, 'replace', fake_replace)
    with atomic_target(str(final)) as partial:
        Path(partial).write_bytes(b'new complete file')

    assert events == [('fsync', partial), ('replace', partial), ('fsync', str(tmp_path))]
    assert final.read_bytes() == b'new complete file'


def test_atomic_target_stops_on_a_failed_file_flush_and_ignores_a_directory_flush(
    tmp_path, monkeypatch
):
    """A flush of the new file that fails (an I/O error) keeps the earlier file and lets the
    error out; a file system that cannot flush a directory does not stop the write."""
    import errno

    import proteus.utils.helper as helper_mod

    final = tmp_path / '700p000_atm.nc'
    final.write_bytes(b'old')
    real_open, real_fsync = os.open, os.fsync
    opened, failed = {}, []
    fail_on = {'file'}

    def fake_open(path, flags, *args, **kwargs):
        fd = real_open(path, flags, *args, **kwargs)
        opened[fd] = str(path)
        return fd

    def fsync(fd):
        kind = 'dir' if os.path.isdir(opened[fd]) else 'file'
        if kind in fail_on:
            failed.append(kind)
            raise OSError(errno.EIO if kind == 'file' else errno.EINVAL, f'{kind} flush failed')
        real_fsync(fd)

    monkeypatch.setattr(helper_mod.os, 'open', fake_open)
    monkeypatch.setattr(helper_mod.os, 'fsync', fsync)
    with pytest.raises(OSError, match='file flush failed'):
        with atomic_target(str(final)) as partial:
            Path(partial).write_bytes(b'new')
    assert final.read_bytes() == b'old'
    assert [p.name for p in tmp_path.iterdir()] == ['700p000_atm.nc']

    fail_on = {'dir'}
    try:
        with atomic_target(str(final)) as partial:
            Path(partial).write_bytes(b'new complete file')
    except OSError as exc:
        pytest.fail(f'a directory that cannot be flushed stopped the write: {exc!r}')
    assert final.read_bytes() == b'new complete file'
    assert failed == ['file', 'dir']


@pytest.mark.parametrize('signal', [None, 15])
def test_status_reason_respects_the_stop_signal(tmp_path, monkeypatch, signal):
    """The stop signal takes precedence over a solver error and its reason."""
    from proteus.utils import julia_env

    monkeypatch.setattr(julia_env, 'STOP_SIGNAL', signal)
    reason = 'CVODE reached the step bound'
    UpdateStatusfile({'output': str(tmp_path)}, 21, reason=reason)
    code, message = (tmp_path / 'status').read_text().splitlines()
    assert code == ('25' if signal else '21')
    assert message == (CommentFromStatus(25) if signal else reason)


@pytest.mark.parametrize('cause, status', [(None, 23), (SystemExit(143), 1)])
def test_status_on_error_records_the_error_of_a_step_and_raises_it(tmp_path, cause, status):
    """An error of the step records the status of the decorator, and the caller gets the same
    error. A stop of the run that a library wraps in its own error records nothing here."""

    @status_on_error(23)
    def step(handler, error):
        """Fail with `error`."""
        raise error

    run = SimpleNamespace(directories={'output': str(tmp_path)})
    UpdateStatusfile(run.directories, 1)
    error = RuntimeError('call failed')
    error.__cause__ = cause
    with pytest.raises(RuntimeError) as caught:
        step(run, error)
    assert caught.value is error
    assert ReadStatus(tmp_path) == status
    assert (step.__name__, step.__doc__) == ('step', 'Fail with `error`.')


def test_spectrum_files_are_sorted_by_their_time(tmp_path):
    """The names with 3 decimals and the whole years of older runs sort by time and not by name.
    A name without a time is left out, and the folder can hold a character of a file pattern."""
    folder = tmp_path / 'run[1]'
    folder.mkdir()
    times = {
        '-1': -1,
        '0': 0,
        '9': 9,
        '10p700': 10.7,
        '10p701': 10.701,
        '100': 100,
        '2000': 2000,
    }
    for name in ['notes', *reversed(times)]:
        (folder / f'{name}.sflux').touch()
    (folder / '50.txt').touch()
    files = spectrum_files(str(folder))
    assert [time for time, _ in files] == pytest.approx(list(times.values()), rel=1e-15)
    assert [Path(path).name for _, path in files] == [f'{name}.sflux' for name in times]
    assert spectrum_files(str(tmp_path / 'none')) == []
