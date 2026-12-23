"""
Unit tests for reuse of prepared spectral files across runs.

Covers `proteus.atmos_clim.spectral_cache`: what makes two runs share a
prepared file, that the pair is seeded and stored together, and that a cache
which cannot be read or written costs a run time rather than correctness.

References:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import pytest

from proteus.atmos_clim import spectral_cache
from proteus.atmos_clim.spectral_cache import (
    SPECTRAL_SUFFIXES,
    cache_key,
    seed_from_cache,
    store_in_cache,
)

pytest.importorskip('hypothesis')
from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _make_inputs(tmp_path):
    """Write a base spectral file, a stellar spectrum and the files that name the build."""
    base = tmp_path / 'Honeyside.sf'
    base.write_bytes(b'x' * 4096)
    (tmp_path / 'Honeyside.sf_k').write_bytes(b'opacity table')
    star = tmp_path / '0.sflux'
    star.write_bytes(b'1.0 2.0\n3.0 4.0\n')
    (tmp_path / 'socrates' / 'bin').mkdir(parents=True)
    (tmp_path / 'socrates' / 'bin' / 'prep_spec').write_bytes(b'first build')
    (tmp_path / 'socrates' / 'bin' / 'scatter_average_90').write_bytes(b'first build')
    return base, star


_AGNI = ('1.15.2', 25.0, 6000.0, 5.0)  # version, and temperature grid [K]


def _key(
    base, star, group='Honeyside', bands='48', *, rayleigh=True, aerosols=None, agni=_AGNI
):
    """Name an entry for the build beside the base file, by default for Rayleigh only."""
    return cache_key(
        base,
        star,
        group,
        bands,
        rayleigh=rayleigh,
        aerosols=aerosols,
        rad_dir=base.parent / 'socrates',
        agni_constants=agni,
    )


def _make_prepared(out_dir, marker=b'prepared'):
    """Write the prepared pair a finished build leaves in an output folder."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for suffix in SPECTRAL_SUFFIXES:
        (out_dir / f'runtime.sf{suffix}').write_bytes(marker + suffix.encode())


@pytest.mark.unit
def test_key_tracks_the_stellar_spectrum_and_the_spectral_resolution(tmp_path):
    """Two runs share a prepared file only when every input that goes into
    building it agrees. The stellar spectrum is hashed by content, so a sweep
    over any star parameter changes the key without this module having to know
    which config fields those are.
    """
    base, star = _make_inputs(tmp_path)
    key = _key(base, star)

    # Same inputs, same entry: this is what lets a study reuse one build.
    assert _key(base, star) == key

    # A different stellar spectrum is a different file, even byte-for-byte the
    # same length, so a content hash rather than a size check is required.
    other_star = tmp_path / 'other.sflux'
    other_star.write_bytes(b'9.0 2.0\n3.0 4.0\n')
    assert other_star.stat().st_size == star.stat().st_size
    assert _key(base, other_star) != key

    # Resolution and group select a different base file, so neither may collide.
    assert _key(base, star, bands='256') != key
    assert _key(base, star, group='Frostflow') != key


@pytest.mark.unit
def test_key_tracks_the_scattering_blocks_agni_writes_into_the_file(tmp_path):
    """AGNI writes Rayleigh and aerosol blocks into the prepared file, so runs
    that differ in either setting must not share an entry. Aerosols disabled
    and enabled with no species are different files, and the species list is
    compared as a set, so the order the data folder lists them in is irrelevant.
    """
    base, star = _make_inputs(tmp_path)
    key = _key(base, star)

    assert _key(base, star, rayleigh=False) != key
    with_aerosols = _key(base, star, aerosols=['H2SO4', 'SiO2'])
    assert with_aerosols != key
    # Edge case: enabled with no species still sets the aerosol flag in AGNI.
    assert _key(base, star, aerosols=[]) not in (key, with_aerosols)
    # A different species set is a different file; the same set in another
    # order is the same file.
    assert _key(base, star, aerosols=['H2SO4']) != with_aerosols
    assert _key(base, star, aerosols=['SiO2', 'H2SO4']) == with_aerosols


def test_every_setting_of_the_key_must_be_named(tmp_path):
    """A caller that leaves out a setting, or gives it by position, gets an error, not a key."""
    base, star = _make_inputs(tmp_path)
    named = {
        'rayleigh': True,
        'aerosols': None,
        'rad_dir': tmp_path / 'socrates',
        'agni_constants': _AGNI,
    }
    assert cache_key(base, star, 'Honeyside', '48', **named) == _key(base, star)
    for left_out in named:
        rest = {name: value for name, value in named.items() if name != left_out}
        with pytest.raises(TypeError, match=f"argument: '{left_out}'"):
            cache_key(base, star, 'Honeyside', '48', **rest)
    with pytest.raises(TypeError, match='positional'):
        cache_key(base, star, 'Honeyside', '48', *named.values())


def test_order_of_the_temperature_grid_counts(tmp_path):
    """A grid from 5 K in steps of 25 K is another one than from 25 K in steps of 5 K."""
    base, star = _make_inputs(tmp_path)
    version, low, high, step = _AGNI
    assert _key(base, star, agni=(version, step, high, low)) != _key(base, star)
    assert _key(base, star, agni=(version, low, high, step)) == _key(base, star)


@pytest.mark.parametrize('name', ['Honeyside.sf', 'Honeyside.sf_k'])
def test_key_names_the_content_of_both_base_files(tmp_path, name):
    """An update of the spectral file or of its opacity table is another entry, also when size
    and time stay the same. A second download of the same files is the same entry.
    """
    base, star = _make_inputs(tmp_path)
    key = _key(base, star)
    updated = tmp_path / name
    stat = updated.stat()

    os.utime(updated, (stat.st_atime, stat.st_mtime + 120))
    assert _key(base, star) == key

    updated.write_bytes(b'y' * stat.st_size)
    os.utime(updated, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert updated.stat().st_mtime_ns == stat.st_mtime_ns
    assert _key(base, star) != key


@pytest.mark.parametrize('none', [None, []], ids=['off', 'no species'])
def test_scattering_program_counts_only_with_an_aerosol_species(tmp_path, none):
    """AGNI runs `scatter_average_90` for each aerosol species, so another build of it changes
    no entry of a run without one, and such a run does not need the program.
    """
    base, star = _make_inputs(tmp_path)
    program = tmp_path / 'socrates' / 'bin' / 'scatter_average_90'
    clear, hazy = _key(base, star, aerosols=none), _key(base, star, aerosols=['SiO2'])
    program.write_bytes(b'other build')
    assert _key(base, star, aerosols=['SiO2']) != hazy
    assert _key(base, star, aerosols=none) == clear
    program.unlink()
    assert _key(base, star, aerosols=none) == clear


_NAMES = st.text(st.characters(categories=['L', 'N']), min_size=1, max_size=8)
_KEY_INPUTS = {
    'group': _NAMES,
    'bands': _NAMES,
    'base': st.binary(max_size=32),
    'opacity': st.binary(max_size=32),
    'star': st.binary(max_size=32),
    'rayleigh': st.booleans(),
    'aerosols': st.none() | st.sets(_NAMES, max_size=3).map(sorted),
    'prep_spec': st.binary(max_size=32),
    'agni': st.tuples(_NAMES, *[st.floats(0.0, 1e4)] * 3),
}


def _key_of(inputs):
    """Write one set of key inputs into a new folder and name its entry."""
    with tempfile.TemporaryDirectory() as folder:
        base, star = _make_inputs(Path(folder))
        base.write_bytes(inputs['base'])
        Path(f'{base}_k').write_bytes(inputs['opacity'])
        star.write_bytes(inputs['star'])
        (base.parent / 'socrates' / 'bin' / 'prep_spec').write_bytes(inputs['prep_spec'])
        names = ('group', 'bands', 'rayleigh', 'aerosols', 'agni')
        plain = {name: inputs[name] for name in names}
        return _key(base, star, **plain)


@pytest.mark.parametrize('part', _KEY_INPUTS)
@settings(max_examples=25, deadline=None)
@given(data=st.data())
def test_key_changes_with_each_part_and_with_nothing_else(part, data):
    """One changed part is another entry; equal inputs in another folder are the same one."""
    inputs = data.draw(st.fixed_dictionaries(_KEY_INPUTS))
    other = data.draw(_KEY_INPUTS[part].filter(lambda value: value != inputs[part]))
    key = _key_of(inputs)
    assert _key_of(inputs) == key
    assert _key_of({**inputs, part: other}) != key


def test_key_is_the_same_in_two_processes(tmp_path):
    """Workers with other hash seeds name the same entry, or none would reuse a file."""
    base, star = _make_inputs(tmp_path)
    code = (
        'import runpy, sys\n'
        "cache_key = runpy.run_path(sys.argv[1])['cache_key']\n"
        "print(cache_key(sys.argv[2], sys.argv[3], 'Honeyside', '48', rayleigh=True,\n"
        "      aerosols={'SiO2', 'H2SO4', 'Fe'}, rad_dir=sys.argv[4],\n"
        f'      agni_constants={_AGNI}))'
    )
    argv = [spectral_cache.__file__, base, star, tmp_path / 'socrates']
    keys = [
        subprocess.check_output(
            [sys.executable, '-c', code, *map(str, argv)],
            env={**os.environ, 'PYTHONHASHSEED': seed},
            stderr=subprocess.PIPE,
            text=True,
        ).strip()
        for seed in ('1', '2')
    ]
    assert keys == [_key(base, star, aerosols=['Fe', 'H2SO4', 'SiO2'])] * 2
    assert len(keys[0]) == 32


@pytest.mark.parametrize(
    'name',
    ['Honeyside.sf_k', 'socrates/bin/prep_spec', 'socrates/bin/scatter_average_90'],
)
def test_a_pair_without_one_of_its_files_has_no_key(tmp_path, name):
    """A missing file raises with its path, so no entry gets a key without it."""
    base, star = _make_inputs(tmp_path)
    key = _key(base, star, aerosols=['SiO2'])
    content = (tmp_path / name).read_bytes()
    (tmp_path / name).unlink()
    with pytest.raises(FileNotFoundError) as err:
        _key(base, star, aerosols=['SiO2'])
    assert err.value.filename == str(tmp_path / name)

    (tmp_path / name).write_bytes(content)
    assert _key(base, star, aerosols=['SiO2']) == key


@pytest.mark.unit
def test_a_stored_entry_is_seeded_back_for_a_later_run(tmp_path):
    """The round trip a study relies on: the first run stores what it built and
    every later run with the same inputs starts from it. Both files of the pair
    travel together, because the module that consumes them checks only the
    first and would otherwise run with a missing companion.
    """
    cache = tmp_path / 'cache'
    first = tmp_path / 'run_0'
    _make_prepared(first)

    assert store_in_cache(cache, 'abc123', first) is True

    second = tmp_path / 'run_1'
    assert seed_from_cache(cache, 'abc123', second) is True
    for suffix in SPECTRAL_SUFFIXES:
        seeded = second / f'runtime.sf{suffix}'
        assert seeded.is_file()
        assert seeded.read_bytes() == (first / f'runtime.sf{suffix}').read_bytes()
        # Other users of a shared cache can read an entry as they can the run's file
        entry = cache / f'abc123.sf{suffix}'
        assert entry.stat().st_mode == (first / f'runtime.sf{suffix}').stat().st_mode

    # Discrimination: a key nothing was stored under is a miss, so the run
    # builds its own file rather than silently reusing another star's.
    third = tmp_path / 'run_2'
    assert seed_from_cache(cache, 'def456', third) is False
    assert not (third / 'runtime.sf').exists()


@pytest.mark.parametrize('link', ['symlink_to', 'hardlink_to'])
@pytest.mark.parametrize('fail_copy', [False, True])
def test_seed_replaces_runtime_links_without_writing_to_the_sources(
    tmp_path, monkeypatch, fail_copy, link
):
    """Seeding replaces a link at a runtime path and never writes to the linked file.

    If the opacity copy fails part way through, the run folder stays as it was.
    """
    cache = tmp_path / 'cache'
    run = tmp_path / 'run'
    original = tmp_path / 'original'
    _make_prepared(original, marker=b'source')
    _make_prepared(run)
    assert store_in_cache(cache, 'abc123', run)
    for suffix in SPECTRAL_SUFFIXES:
        target = run / f'runtime.sf{suffix}'
        target.unlink()
        getattr(target, link)(original / target.name)

    if fail_copy:
        copy = shutil.copyfile

        def interrupted(src, dst):
            """Leave an incomplete opacity file behind, as a full disk does."""
            if src.name.endswith('_k'):
                Path(dst).write_bytes(b'partial')
                raise OSError('incomplete opacity table')
            return copy(src, dst)

        monkeypatch.setattr(shutil, 'copyfile', interrupted)

    assert seed_from_cache(cache, 'abc123', run) is not fail_copy
    assert sorted(p.name for p in run.iterdir()) == ['runtime.sf', 'runtime.sf_k']
    for suffix in SPECTRAL_SUFFIXES:
        target = run / f'runtime.sf{suffix}'
        source = original / target.name
        assert source.read_bytes() == b'source' + suffix.encode()
        assert target.samefile(source) is fail_copy
        if not fail_copy:
            assert target.read_bytes() == b'prepared' + suffix.encode()


def test_seed_keeps_the_run_files_that_the_cache_entry_links_to(tmp_path):
    """An entry that links to the run's own pair is a hit, and the pair survives it."""
    cache = tmp_path / 'cache'
    cache.mkdir()
    run = tmp_path / 'run'
    _make_prepared(run)
    for suffix in SPECTRAL_SUFFIXES:
        (cache / f'abc123.sf{suffix}').symlink_to(run / f'runtime.sf{suffix}')

    assert seed_from_cache(cache, 'abc123', run) is True
    for suffix in SPECTRAL_SUFFIXES:
        assert (run / f'runtime.sf{suffix}').read_bytes() == b'prepared' + suffix.encode()


@pytest.mark.parametrize('blocked', [False, True])
def test_store_replaces_links_at_the_cache_entries(tmp_path, blocked):
    """Storing replaces a link at an entry, and a failed store leaves no temporary file."""
    cache = tmp_path / 'cache'
    cache.mkdir()
    run = tmp_path / 'run'
    _make_prepared(run)
    original = tmp_path / 'original'
    _make_prepared(original, marker=b'source')
    for suffix in SPECTRAL_SUFFIXES:
        entry = cache / f'abc123.sf{suffix}'
        if blocked and suffix == '_k':
            entry.mkdir()
        else:
            entry.symlink_to(original / f'runtime.sf{suffix}')

    assert store_in_cache(cache, 'abc123', run) is not blocked
    assert sorted(p.name for p in cache.iterdir()) == ['abc123.sf', 'abc123.sf_k']
    for suffix in SPECTRAL_SUFFIXES:
        source = original / f'runtime.sf{suffix}'
        assert source.read_bytes() == b'source' + suffix.encode()
        entry = cache / f'abc123.sf{suffix}'
        assert not entry.is_symlink()
        if blocked and suffix == '_k':
            assert entry.is_dir()
        else:
            assert entry.read_bytes() == b'prepared' + suffix.encode()


def test_two_writers_with_one_process_number_never_publish_a_partial_file(
    tmp_path, monkeypatch
):
    """Two threads store the same key. The second has written half of its first file
    when the first publishes its pair, so a shared temporary name would publish that half.
    """
    cache = tmp_path / 'cache'
    first = tmp_path / 'run_0'
    second = tmp_path / 'run_1'
    _make_prepared(first, marker=b'from_first')
    _make_prepared(second, marker=b'from_second')
    entries = [cache / f'abc123.sf{suffix}' for suffix in SPECTRAL_SUFFIXES]
    half_written, resume = threading.Event(), threading.Event()
    stored = []
    writer = threading.Thread(
        target=lambda: stored.append(store_in_cache(cache, 'abc123', second)), daemon=True
    )
    copy = shutil.copyfile

    def interleaved(src, dst):
        """Start the second writer after the first copy, and stop it half way."""
        # A rename in one step needs the temporary file on the file system of the cache
        assert cache in Path(dst).parents
        if src == second / 'runtime.sf':
            Path(dst).write_bytes(b'from_')
            half_written.set()
            assert resume.wait(10)
        copy(src, dst)
        if src == first / 'runtime.sf':
            writer.start()
            assert half_written.wait(10)
        return dst

    monkeypatch.setattr(shutil, 'copyfile', interleaved)
    try:
        assert store_in_cache(cache, 'abc123', first) is True
        assert [entry.read_bytes() for entry in entries] == [b'from_first', b'from_first_k']
    finally:
        resume.set()
        if writer.is_alive():
            writer.join(10)

    assert stored == [True]
    assert [entry.read_bytes() for entry in entries] == [b'from_second', b'from_second_k']
    assert len(list(cache.iterdir())) == 2


@pytest.mark.unit
def test_a_half_written_entry_is_not_served(tmp_path):
    """An entry is usable only once both files are in place. A reader that
    accepted the first alone would hand a run a prepared file whose companion
    is missing, which is worse than a miss because the run would not rebuild.
    """
    cache = tmp_path / 'cache'
    cache.mkdir()
    # Only the first of the pair, as a reader would see mid-store.
    (cache / 'abc123.sf').write_bytes(b'prepared')

    out = tmp_path / 'run'
    assert seed_from_cache(cache, 'abc123', out) is False
    assert not (out / 'runtime.sf').exists()

    # Discrimination: completing the pair makes the same key usable, so the
    # refusal above came from the missing companion and not from the reader
    # rejecting every entry.
    (cache / 'abc123.sf_k').write_bytes(b'prepared_k')
    assert seed_from_cache(cache, 'abc123', out) is True
    assert (out / 'runtime.sf').is_file()


@pytest.mark.unit
def test_a_run_that_built_nothing_stores_nothing(tmp_path):
    """Storing is driven by what the run produced, not by being asked. A run
    whose build failed before writing the pair must not publish a partial entry
    that every later run with the same star would then be served.
    """
    cache = tmp_path / 'cache'
    empty = tmp_path / 'run_empty'
    empty.mkdir()

    assert store_in_cache(cache, 'abc123', empty) is False
    assert not (cache / 'abc123.sf').exists()

    # Edge case: one file of the pair present is still nothing worth storing.
    (empty / 'runtime.sf').write_bytes(b'prepared')
    assert store_in_cache(cache, 'abc123', empty) is False
    assert not (cache / 'abc123.sf').exists()

    # Discrimination: the complete pair does store, so the refusals above came
    # from the missing file and not from a writer that always declines.
    (empty / 'runtime.sf_k').write_bytes(b'prepared_k')
    assert store_in_cache(cache, 'abc123', empty) is True
    assert (cache / 'abc123.sf').is_file()


@pytest.mark.unit
def test_an_unusable_cache_costs_time_and_not_correctness(tmp_path, caplog):
    """A cache that cannot be written or read leaves the run to build its own
    file. Bookkeeping around a simulation must not decide whether it runs, so
    both directions report the failure and return rather than raising.
    """
    # A file where the cache folder should be: it cannot be created beneath.
    blocked = tmp_path / 'not_a_directory'
    blocked.write_text('this is a file, so no folder can be made beneath it')

    run = tmp_path / 'run'
    _make_prepared(run)
    assert store_in_cache(blocked, 'abc123', run) is False

    # Reading a cache folder that was never created is a miss, not an error.
    caplog.clear()
    assert seed_from_cache(tmp_path / 'never_made', 'abc123', tmp_path / 'out') is False
    assert caplog.messages == []

    # Errors other than a missing file, as an unreadable folder gives, are a miss too.
    # A name above the length limit raises one for every user, root included.
    unreadable = tmp_path / ('x' * 300)
    assert seed_from_cache(unreadable, 'abc123', tmp_path / 'out') is False
    assert store_in_cache(tmp_path / 'cache', 'abc123', unreadable) is False
    # Each error is reported once, unlike the plain miss above
    assert [message.split(':')[0] for message in caplog.messages] == [
        'Could not seed spectral file from cache',
        'Could not store spectral file in cache',
    ]

    # Discrimination: against a usable folder the same call succeeds, so the
    # False above came from the blocked path rather than from a writer that
    # always fails.
    assert store_in_cache(tmp_path / 'cache', 'abc123', run) is True


@pytest.mark.unit
def test_storing_twice_leaves_one_usable_entry(tmp_path):
    """Workers race to populate the same key, because they start together and
    share a stellar spectrum. The later store replaces both files of the
    earlier one, and a run that starts afterwards gets the later pair.
    """
    cache = tmp_path / 'cache'
    first = tmp_path / 'run_0'
    second = tmp_path / 'run_1'
    _make_prepared(first, marker=b'from_first')
    _make_prepared(second, marker=b'from_second')

    assert store_in_cache(cache, 'abc123', first) is True
    assert store_in_cache(cache, 'abc123', second) is True

    # No temporary files survive to be mistaken for entries.
    assert sorted(p.name for p in cache.iterdir()) == ['abc123.sf', 'abc123.sf_k']

    out = tmp_path / 'run_2'
    assert seed_from_cache(cache, 'abc123', out) is True
    assert (out / 'runtime.sf').read_bytes() == b'from_second'
    assert (out / 'runtime.sf_k').read_bytes() == b'from_second_k'
