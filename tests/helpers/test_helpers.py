"""Unit tests for the shared test functions of `tests/helpers/helpers.py`.

Contract clauses exercised:

- ``tree_snapshot`` differs after each kind of change that git or a user can make
  to a folder, the permissions of a file included, and is equal without one.
"""

from __future__ import annotations

import pytest
from helpers import tree_snapshot

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


@pytest.mark.parametrize(
    'change',
    [
        lambda d: (d / 'a.txt').write_text('B'),
        lambda d: (d / 'a.txt').chmod(0o755),
        lambda d: (d / 'a.txt').rename(d / 'b.txt'),
        lambda d: (d / '.git' / 'empty').mkdir(),
        lambda d: ((d / 'link').unlink(), (d / 'link').symlink_to('.git')),
    ],
    ids=['content', 'permissions', 'name', 'empty folder', 'link target'],
)
def test_tree_snapshot_sees_each_change(tmp_path, change):
    """A change of the same size in a file, its mode, a name, a folder or a link is seen."""
    (tmp_path / '.git').mkdir()
    (tmp_path / 'a.txt').write_text('A')
    (tmp_path / 'a.txt').chmod(0o644)
    (tmp_path / 'link').symlink_to('a.txt')
    before = tree_snapshot(tmp_path)
    assert tree_snapshot(tmp_path) == before
    assert before['link'] == ('link', 'a.txt') and before['.git'] == ('dir',)
    change(tmp_path)
    assert tree_snapshot(tmp_path) != before
