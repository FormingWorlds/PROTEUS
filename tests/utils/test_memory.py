"""Unit tests for the release of large tables in ``proteus.utils.memory``."""

from __future__ import annotations

import ctypes
import sys
from types import SimpleNamespace

import pytest

import proteus.utils.memory as memory

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


@pytest.fixture
def libc(monkeypatch):
    """Record the calls to ``malloc_trim`` of a stand-in C library."""
    calls = []
    lib = SimpleNamespace(malloc_trim=lambda pad: calls.append(pad) or 1)
    monkeypatch.setattr(ctypes, 'CDLL', lambda name: lib)
    return SimpleNamespace(lib=lib, calls=calls)


def _held(monkeypatch, count):
    """Let Zalmoxis hold ``count`` tables; a release empties the list."""
    held = list(range(count))

    def clear():
        n = len(held)
        held.clear()
        return n

    monkeypatch.setattr('zalmoxis.eos_export.clear_table_cache', clear)
    return held


@pytest.mark.parametrize(
    'platform, count, trims',
    [('linux', 2, [0]), ('linux', 0, []), ('darwin', 2, []), ('darwin', 0, [])],
)
def test_the_heap_is_trimmed_only_on_linux_and_after_a_release(
    monkeypatch, libc, platform, count, trims
):
    """The tables go on each system; the trim, which walks the whole heap, runs only where
    glibc keeps the freed memory and only when tables were released."""
    monkeypatch.setattr(sys, 'platform', platform)
    held = _held(monkeypatch, count)
    assert memory.release_mantle_text_tables() == count
    assert held == []
    assert libc.calls == trims
    assert memory.release_mantle_text_tables() == 0
    assert libc.calls == trims


def test_a_c_library_without_malloc_trim_is_no_error(monkeypatch, libc):
    """musl has no malloc_trim; the tables are released all the same."""
    del libc.lib.malloc_trim
    monkeypatch.setattr(sys, 'platform', 'linux')
    held = _held(monkeypatch, 3)
    assert memory.release_mantle_text_tables() == 3
    assert held == [] and libc.calls == []


def test_the_tables_of_zalmoxis_are_released(tmp_path):
    """A table that Zalmoxis read is gone after the release, and is read again on the next use."""
    from zalmoxis import eos_export

    eos_export.clear_table_cache()
    rows = [
        f'{p:.6e} {t:.6e} 4000.0 1e6 3e3 1.2e3 1.1e3 3e-5 0.2 solid'
        for p in (1e9, 1e10, 1e11)
        for t in (1e3, 2e3, 3e3)
    ]
    path = tmp_path / 'table.dat'
    path.write_text('\n'.join(rows) + '\n')
    first = eos_export.load_paleos_all_properties(path)
    assert memory.release_mantle_text_tables() == 1
    again = eos_export.load_paleos_all_properties(path)
    assert again['rho'] is not first['rho']
    assert again['rho'] == pytest.approx(first['rho'], rel=1e-15)
    assert memory.release_mantle_text_tables() == 1
