"""Tests for the 3.x config migration tool.

Check that the tool preserves explicit values and pins omitted escape,
pressure, spectral, oxygen and AGNI pressure limit settings. AGNI keeps the
continuum default.
"""

from __future__ import annotations

import json
import re
import sys
import types
from contextlib import nullcontext
from pathlib import Path

import pytest
import tomlkit

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

_TOOLS = Path(__file__).resolve().parents[2] / 'tools'
sys.path.insert(0, str(_TOOLS))

# The loader imports proteus.config; stub the heavy pipeline submodule so the
# test never initialises the Julia-backed atmosphere code.
if 'proteus.proteus' not in sys.modules:
    _stub = types.ModuleType('proteus.proteus')
    _stub.Proteus = object
    sys.modules['proteus.proteus'] = _stub

import migrate_config_v3 as mig  # noqa: E402

from proteus.config import read_config_object  # noqa: E402

_V3_0 = """config_version = "3.0"

[escape]
    module = "zephyrus"
    [escape.zephyrus]
        efficiency = 0.2  # kept
"""


def _write(tmp_path, text, name='old.toml'):
    path = tmp_path / name
    path.write_text(text)
    return path


def test_a_3_0_file_is_refused_with_the_migration_command(tmp_path):
    """A 3.0 file is refused before any other check, naming the tool that translates it.

    The file also sets reservoir = "outgas", which the dispatcher default
    refuses; the version is reported instead, since that clash is a symptom of
    the version. The message lists the settings that need explicit values.
    """
    path = _write(tmp_path, _V3_0.replace('[escape]\n', '[escape]\n    reservoir = "outgas"\n'))
    with pytest.raises(ValueError) as excinfo:
        read_config_object(path)
    message = str(excinfo.value)
    assert 'migrate_config_v3.py' in message
    for setting in ('escape.zephyrus.scheme', 'atmos_clim.p_top'):
        assert setting in message, setting
    assert 'conduction' not in message
    assert 'cannot be combined' not in message


def test_a_file_without_a_version_is_read_as_3_0(tmp_path):
    """A file with no config_version is refused as a 3.0 file, the version that allowed it.

    Without this, a 3.0 file that never stated its version would load under the
    3.4 defaults with no message. The same file with the 3.4 version loads, and
    the migration tool translates the version-less file.
    """
    body = '[escape]\n    module = "zephyrus"\n'
    bare = _write(tmp_path, body, name='bare.toml')
    with pytest.raises(ValueError) as excinfo:
        read_config_object(bare)
    assert 'no config_version, read as "3.0"' in str(excinfo.value)
    assert 'migrate_config_v3.py' in str(excinfo.value)

    stated = _write(tmp_path, 'config_version = "3.4"\n' + body, name='stated.toml')
    assert read_config_object(stated).escape.uses_dispatcher is True

    out = tmp_path / 'bare.v3_4.toml'
    assert mig.main([str(bare), '-o', str(out)]) == 0
    assert read_config_object(out).escape.zephyrus.scheme == 'el'


def test_a_translation_that_would_change_the_file_writes_nothing(tmp_path, capsys):
    """Dotted keys and inline tables are refused, since a pin there would change other keys.

    tomlkit adds a new table after dotted keys, which moves them into it, and
    cannot add a sub-table to an inline table. The tool reads its own output
    back and refuses when anything but the version and the pins changed.
    """
    for name, text in (
        (
            'dotted',
            'config_version = "3.0"\nescape.module = "zephyrus"\natmos_clim.module = "janus"\n',
        ),
        ('inline', 'config_version = "3.0"\nescape = { module = "zephyrus" }\n'),
    ):
        src = _write(tmp_path, text, name=f'{name}.toml')
        out = tmp_path / f'{name}.out.toml'
        assert mig.main([str(src), '-o', str(out)]) == 1, name
        assert not out.exists(), name
        assert str(src) in capsys.readouterr().err, name
    assert mig.check('a = 1\n', 'a = 2\n') != []


@pytest.mark.parametrize(
    'version, tables',
    [
        ('3.0', 'atmos_clim, atmos_clim.agni, escape, escape.zephyrus, outgas, planet'),
        ('3.3', 'atmos_clim, atmos_clim.agni, outgas'),
    ],
)
def test_a_refused_file_loads_after_the_named_tables_are_sections(
    tmp_path, capsys, version, tables
):
    """The message names each table that a pin of this file goes into, and the tables around
    it. With these as sections the same settings translate and load."""
    head = f'config_version = "{version}"\n'
    modules = {'escape': 'zephyrus', 'atmos_clim': 'janus', 'outgas': 'calliope'}
    dotted = ''.join(f'{table}.module = "{name}"\n' for table, name in modules.items())
    out = tmp_path / 'out.toml'
    assert mig.main([str(_write(tmp_path, head + dotted)), '-o', str(out)]) == 1
    assert f'Write {tables} as [section] tables' in capsys.readouterr().err
    assert not out.exists()

    sections = ''.join(f'[{table}]\nmodule = "{name}"\n' for table, name in modules.items())
    assert mig.main([str(_write(tmp_path, head + sections)), '-o', str(out)]) == 0
    config = read_config_object(out)
    assert {table: getattr(config, table).module for table in modules} == modules
    assert config.outgas.spherical_mass is False


def test_migrated_file_runs_the_3_0_escape_and_atmosphere(tmp_path):
    """The migrated file loads under the current version with the 3.0 escape and top.

    3.0 ran energy-limited escape with the outgas reservoir, the Hill clip on, the tidal factor off, and a 1e-6 bar top. AGNI conduction stays at its default, which the tool leaves unset. A value the file stated (the efficiency) and its comment survive.
    """
    src = _write(tmp_path, _V3_0)
    out = tmp_path / 'new.toml'
    assert mig.main([str(src), '-o', str(out)]) == 0
    text = out.read_text()
    assert '# kept' in text

    cfg = read_config_object(out)
    assert cfg.config_version == '3.4'
    esc = cfg.escape
    assert esc.zephyrus.scheme == 'el' and esc.uses_dispatcher is False
    assert esc.effective_reservoir == 'outgas'
    assert esc.effective_hill_clamp is True
    assert esc.zephyrus.effective_tidal is False
    assert esc.zephyrus.efficiency == pytest.approx(0.2, rel=1e-12)
    assert cfg.atmos_clim.p_top == pytest.approx(1.0e-6, rel=1e-12)
    assert cfg.atmos_clim.agni.conduction is True
    assert 'conduction' not in text


@pytest.mark.parametrize(
    'stated, group, bands',
    [
        ('', 'Honeyside', '48'),
        ('spectral_group = "Dayspring"\n', 'Dayspring', '48'),
        ('spectral_bands = "256"\n', 'Honeyside', '256'),
    ],
    ids=['unset', 'group-only', 'bands-only'],
)
def test_a_3_1_file_keeps_its_spectral_file_and_takes_the_continuum(
    tmp_path, stated, group, bands
):
    """Each spectral key left unset is pinned to its 3.1 default on its own, and nothing is
    written for the escape, the top or the gas continuum, which is on after the migration."""
    src = _write(tmp_path, f'config_version = "3.1"\n[atmos_clim]\nmodule = "agni"\n{stated}')
    with pytest.raises(ValueError, match='migrate_config_v3.py') as excinfo:
        read_config_object(src)
    assert 'gas continuum' in str(excinfo.value)
    assert 'p_top' not in str(excinfo.value)

    out = tmp_path / 'new.toml'
    assert mig.main([str(src), '-o', str(out)]) == 0
    text = out.read_text()
    assert not [key for key in ('continua', 'p_top', 'scheme') if key in text]
    atm = read_config_object(out).atmos_clim
    assert (atm.spectral_group, atm.spectral_bands) == (group, bands)
    assert atm.continua is True


@pytest.mark.parametrize('version', ['3.0', '3.1', '3.2', '3.3', '3.4'])
def test_a_version_written_as_a_number_is_translated(tmp_path, version):
    """The loader sends a file with `config_version = 3.1` (no quotes) to the tool, which reads
    it as the same version in quotes and writes the same file."""
    outs = []
    for text in (version, f'"{version}"'):
        src = _write(tmp_path, f'config_version = {text}\n[atmos_clim]\nmodule = "agni"\n')
        out = tmp_path / f'out{len(outs)}.toml'
        assert mig.main([str(src), '-o', str(out)]) == 0
        outs.append(out.read_text())
    assert outs[0] == outs[1] and 'config_version = "3.4"' in outs[0]
    assert ('spectral_group = "Honeyside"' in outs[0]) is (version in ('3.0', '3.1'))


def test_the_steps_of_the_tool_match_the_loader():
    """The loader refuses exactly the versions the tool translates, names every setting the
    tool pins from that version on, and the tool writes the version the loader accepts."""
    from proteus.config._config import CURRENT_CONFIG_VERSION, valid_config_version

    assert mig.NEW_VERSION == CURRENT_CONFIG_VERSION
    assert [new for _, new, _ in mig.STEPS[:-1]] == [old for old, _, _ in mig.STEPS[1:]]
    for old, _, _ in mig.STEPS:
        with pytest.raises(ValueError, match='predates') as excinfo:
            valid_config_version(None, None, old)
        pins = mig.pins_from(old)
        assert pins['atmos_clim.agni.psurf_thresh'] == pytest.approx(0.1, rel=1e-12)
        assert pins['outgas.spherical_mass'] is False
        for path, value in pins.items():
            text = json.dumps(value).replace('e-0', 'e-')  # as the loader writes it
            assert f'{path} = {text}' in str(excinfo.value)
    assert mig.pins_from(CURRENT_CONFIG_VERSION) == {}


def test_stated_values_are_never_replaced():
    """A file that already states every changed setting, and conduction, keeps them."""
    doc = tomlkit.parse(
        'config_version = "3.0"\n'
        '[planet]\nfO2_source = "from_O_budget"\n'
        '[escape.zephyrus]\nscheme = "dispatcher"\n'
        '[atmos_clim]\np_top = 2e-4\nspectral_group = "Dayspring"\nspectral_bands = "16"\n'
        '[atmos_clim.agni]\npsurf_thresh = 0.01\nconduction = true\n'
        '[outgas]\nspherical_mass = true\n'
    )
    assert mig.migrate(doc) == []
    assert doc['outgas']['spherical_mass'] is True
    assert doc['planet']['fO2_source'] == 'from_O_budget'
    assert doc['escape']['zephyrus']['scheme'] == 'dispatcher'
    assert doc['atmos_clim']['p_top'] == pytest.approx(2.0e-4, rel=1e-12)
    assert doc['atmos_clim']['agni']['conduction'] is True
    assert doc['atmos_clim']['spectral_group'] == 'Dayspring'
    assert doc['atmos_clim']['spectral_bands'] == '16'
    assert doc['config_version'] == '3.4'


def test_a_grid_file_only_changes_its_version(tmp_path):
    """A grid file takes no pins: they belong in its reference config. Without `-o` the output
    is next to the input, with the new version in its name."""
    src = _write(tmp_path, 'config_version = "3.0"\nref_config = "base.toml"\n')
    assert mig.main([str(src)]) == 0
    out = src.with_suffix('.v3_4.toml')
    assert out.exists()
    assert out.read_text() == 'config_version = "3.4"\nref_config = "base.toml"\n'


@pytest.mark.parametrize('version', ['3.0', '3.3'])
def test_a_grid_file_that_varies_a_retired_key_is_refused(tmp_path, capsys, version):
    """Without a dimension the grid has other cases, so the tool names it and writes nothing;
    the same grid without it is translated."""
    key = 'interior_struct.zalmoxis.lowt_extension'
    head = f'config_version = "{version}"\nref_config = "base.toml"\n'
    kept = '["planet.mass_tot"]\nmethod = "direct"\nvalues = [1.0, 2.0]\n'
    dim = f'["{key}"]\nmethod = "direct"\nvalues = [true, false]\n'
    src = _write(tmp_path, head + kept + dim)
    out = tmp_path / 'new.toml'
    assert mig.main([str(src), '-o', str(out)]) == 1
    assert not out.exists()
    err = capsys.readouterr().err
    assert key in err and 'planet.mass_tot' not in err

    original = src.read_text()
    doc = tomlkit.parse(original)
    with pytest.raises(ValueError, match='quoted key'):
        mig.migrate(doc)
    assert tomlkit.dumps(doc) == original  # a refused document stays as it was

    src.write_text(head + kept)
    assert mig.main([str(src), '-o', str(out)]) == 0
    assert out.read_text() == head.replace(version, '3.4') + kept


def test_a_config_with_a_quoted_retired_key_is_refused(tmp_path, capsys):
    """The loader reads the quoted path as the retired key, so the tool must not report a
    translated config that still holds it."""
    src = _write(tmp_path, 'config_version = "3.3"\n"orbit.obliqua.solid.bulk_l" = 1.0\n')
    out = tmp_path / 'new.toml'
    assert mig.main([str(src), '-o', str(out)]) == 1
    assert 'the quoted key orbit.obliqua.solid.bulk_l' in capsys.readouterr().err
    assert not out.exists()


def test_the_tool_refuses_other_versions_and_never_overwrites(tmp_path):
    """An unknown version is refused, and neither the input nor an existing
    file is replaced."""
    src = _write(tmp_path, _V3_0)
    before = src.read_text()
    assert mig.main([str(src), '-o', str(src)]) == 1
    taken = _write(tmp_path, 'x = 1\n', name='taken.toml')
    assert mig.main([str(src), '-o', str(taken)]) == 1
    assert src.read_text() == before and taken.read_text() == 'x = 1\n'

    newer = _write(tmp_path, 'config_version = "3.5"\n', name='newer.toml')
    assert mig.main([str(newer), '-o', str(tmp_path / 'out.toml')]) == 1
    assert not (tmp_path / 'out.toml').exists()


def test_the_tool_refuses_a_file_of_version_2(tmp_path, capsys):
    """A 2.0 file has ``version`` in place of ``config_version``. It is not a 3.0 file without
    a version line: the tool writes nothing and names the tool for that file."""
    src = _write(tmp_path, _V3_0.replace('config_version = "3.0"', 'version = "2.0"'))
    assert 'config_version' not in src.read_text()
    out = tmp_path / 'new.toml'
    assert mig.main([str(src), '-o', str(out)]) == 1
    assert 'migrate_config_v2_to_v3.py' in capsys.readouterr().err
    assert not out.exists()

    both = _write(tmp_path, 'version = "2.0"\n' + _V3_0, name='both.toml')
    assert mig.main([str(both), '-o', str(out)]) == 0  # config_version decides


_SOLID = """
[orbit]
    module = "obliqua"
    perturber = "star"
    [orbit.obliqua.solid]
        porosity_thresh = 0.02  # kept
        bulk_l = 1e9
        dbulk_power = 1.5
[interior_struct.zalmoxis]
    lookup_nS = 300  # kept
    lowt_extension = true
"""


@pytest.mark.parametrize('version', ['3.0', '3.1', '3.2', '3.3', '3.4'])
def test_keys_no_longer_read_are_removed_and_the_rest_kept(tmp_path, version):
    """bulk_l, dbulk_power and lowt_extension, which the loader refuses, are removed from a
    file of any 3.x version; the other keys and their comments stay, and the output loads.

    Only the 3.0 file takes the escape and top pins.
    """
    src = _write(tmp_path, f'config_version = "{version}"\n' + _SOLID)
    with pytest.raises(Exception, match='bulk_l|dbulk_power|lowt_extension|predates'):
        read_config_object(src)
    out = tmp_path / 'new.toml'
    assert mig.main([str(src), '-o', str(out)]) == 0
    text = out.read_text()
    assert not any(k in text for k in ('bulk_l', 'dbulk_power', 'lowt_extension'))
    assert text.count('# kept') == 2
    cfg = read_config_object(out)
    assert cfg.config_version == '3.4'
    assert cfg.orbit.obliqua.solid.porosity_thresh == pytest.approx(0.02, rel=1e-12)
    assert cfg.interior_struct.zalmoxis.lookup_nS == 300
    assert ('p_top' in text) is (version == '3.0')
    assert ('spectral_group' in text) is (version in ('3.0', '3.1'))

    doc = tomlkit.parse(text)
    assert mig.drop_retired(doc) == []  # nothing left to remove


@pytest.mark.parametrize('version', ['3.0', '3.1', '3.2'])
@pytest.mark.parametrize(
    'source', [None, 'user_constant', 'from_O_budget', 'from_mantle_redox']
)
def test_oxygen_migration(tmp_path, version, source):
    """Preserve the oxygen law and make a second pass a no-op."""
    doc = tomlkit.parse(f'config_version = "{version}"\n[planet]\nmass_tot = 1.0\n')
    if source:
        doc['planet']['fO2_source'] = source
    with pytest.raises(ValueError, match='migrate_config_v3'):
        read_config_object(_write(tmp_path, tomlkit.dumps(doc)))
    mig.migrate(doc)
    text = tomlkit.dumps(doc)
    assert doc['planet']['fO2_source'] == (source or 'user_constant')
    assert doc['config_version'] == '3.4'
    assert mig.migrate(doc) == []
    assert tomlkit.dumps(doc) == text


@pytest.mark.parametrize('version', ['3.0', '3.1', '3.2', '3.3'])
@pytest.mark.parametrize('limit', [None, 0.1, 0.001])
def test_migrate_agni_limit(tmp_path, version, limit):
    """Keep the original pressure limit in bar and the oxygen law of the version."""
    body = f'config_version = "{version}"\n[atmos_clim]\nmodule = "agni"\np_top = 0.0001\n'
    if limit is not None:
        body += f'[atmos_clim.agni]\npsurf_thresh = {limit}\n'
    target = tmp_path / 'current.toml'
    assert mig.main([str(_write(tmp_path, body)), '-o', str(target)]) == 0
    config = read_config_object(target)
    law = 'from_O_budget' if version == '3.3' else 'user_constant'
    assert config.planet.fO2_source == law
    atm = config.atmos_clim
    expected = 0.1 if limit is None else limit
    assert atm.agni.psurf_thresh == pytest.approx(expected, rel=1e-12)
    assert 'psurf_thresh' in target.read_text()
    if version == '3.1':
        assert (atm.spectral_group, atm.spectral_bands) == ('Honeyside', '48')


@pytest.mark.parametrize(
    'keys, top, refused',
    [
        ('module = "agni"', 0.1, True),
        ('', 0.1, True),
        ('module = "agni"', 0.09, False),
        ('module = "agni"\nnum_levels = 500', 0.09, True),
        ('module = "agni"\nnum_levels = "50"', 0.09, False),
        ('module = "janus"', 0.1, False),
    ],
)
def test_migration_names_a_limit_that_leaves_no_room(tmp_path, capsys, keys, top, refused):
    """The tool translates a 3.3 file with p_top at or near the pinned limit of 0.1 bar. Where
    AGNI has no room for its grid, the tool says so and gives the smallest limit that loads."""
    body = f'config_version = "3.3"\n[atmos_clim]\n{keys}\np_top = {top}\np_obs = 1.0\n'
    target = tmp_path / 'current.toml'
    assert mig.main([str(_write(tmp_path, body)), '-o', str(target)]) == 0
    printed = capsys.readouterr().out
    assert ('PROTEUS refuses the new file' in printed) is refused
    if refused:
        with pytest.raises(ValueError, match='psurf_thresh'):
            read_config_object(target)
        smallest = float(re.search(r'psurf_thresh above ([\d.e-]+) bar', printed)[1])
        text = target.read_text().replace('thresh = 0.1', f'thresh = {smallest * 1.000001}')
        target.write_text(text)
    assert read_config_object(target).atmos_clim.p_top == pytest.approx(top, rel=1e-12)


@pytest.mark.parametrize(
    'module, limit, refused',
    [
        ('agni', '0', True),
        ('agni', '1e-4', False),
        ('agni', 'inf', True),
        ('agni', 'nan', True),
        ('agni', 'true', True),
        ('agni', '"0.1"', True),
        ('janus', '0', False),
        ('janus', '-1.0', True),
    ],
)
def test_migration_keeps_a_stated_limit_and_names_one_that_does_not_load(
    tmp_path, capsys, module, limit, refused
):
    """The tool writes the stated value, and names the limit exactly when PROTEUS refuses it."""
    body = f'[atmos_clim]\nmodule = "{module}"\n[atmos_clim.agni]\npsurf_thresh = {limit}'
    target = tmp_path / 'current.toml'
    source = _write(tmp_path, f'config_version = "3.3"\n{body}\n')
    assert mig.main([str(source), '-o', str(target)]) == 0
    assert f'psurf_thresh = {limit}\n' in target.read_text()
    notice = re.search('refuses the new file: .*psurf_thresh', capsys.readouterr().out)
    assert (notice is not None) is refused
    with pytest.raises(Exception, match='psurf_thresh') if refused else nullcontext():
        read_config_object(target)


@pytest.mark.parametrize(
    'version, key',
    [('3.4', 'p_top = 0.01'), ('3.3', 'p_top = "1e-10"'), ('3.3', 'num_levels = inf')],
)
def test_migration_reports_a_grid_value_that_does_not_load(tmp_path, capsys, version, key):
    """The tool reports a p_top above the default limit of a current file, a quoted p_top and
    an infinite number of levels."""
    body = f'config_version = "{version}"\n[atmos_clim]\nmodule = "agni"\n{key}\n'
    target = tmp_path / 'current.toml'
    assert mig.main([str(_write(tmp_path, body)), '-o', str(target)]) == 0
    assert 'PROTEUS refuses the new file' in capsys.readouterr().out
    with pytest.raises((TypeError, ValueError, OverflowError)):
        read_config_object(target)


@pytest.mark.parametrize('version', ['3.0', '3.3', '3.4'])
@pytest.mark.parametrize(
    'body, key',
    [
        ('atmos_clim = 1', 'atmos_clim '),
        ('[atmos_clim]\nagni = 1', 'atmos_clim.agni '),
        ('planet = "earth"', 'planet '),
        ('escape = 1', 'escape '),
        ('[escape]\nzephyrus = [1]', 'escape.zephyrus '),
        ('orbit = 1', 'orbit '),
        ('[outgas]\nlid_seal = true', 'outgas.lid_seal '),
        ('[outgas]\ncalliope = true', 'outgas.calliope '),
        ('outgas = 1', 'outgas '),
        ('[orbit]\nobliqua = 1', 'orbit.obliqua '),
        ('[orbit.obliqua]\nsolid = false', 'orbit.obliqua.solid '),
        ('[atmos_clim]\np_top = true', 'atmos_clim.p_top '),
        ('[atmos_clim]\nmodule = "janus"\np_top = false', 'atmos_clim.p_top '),
    ],
)
def test_migration_refuses_a_key_of_the_wrong_type(tmp_path, capsys, version, body, key):
    """The tool names a value that stands where a section belongs and writes no file. The same
    holds for a boolean top pressure, which would count as 1 bar or 0 bar."""
    target = tmp_path / 'current.toml'
    source = _write(tmp_path, f'config_version = "{version}"\n{body}\n')
    assert mig.main([str(source), '-o', str(target)]) == 1
    assert f'old.toml: {key}must be' in capsys.readouterr().err
    assert not target.exists()


@pytest.mark.parametrize('version', ['3.1', '3.2', '3.3'])
def test_version_error_names_the_old_limit(tmp_path, version):
    """The version error gives the command and the limit of older files in bar."""
    with pytest.raises(ValueError, match='migrate_config_v3.py.*psurf_thresh = 0.1 '):
        read_config_object(_write(tmp_path, f'config_version = "{version}"\n'))
    current = _write(tmp_path, 'config_version = "3.4"\n', name='current.toml')
    config = read_config_object(current)
    assert config.atmos_clim.agni.psurf_thresh == pytest.approx(1e-4, rel=1e-12)
    assert config.outgas.spherical_mass is True


@pytest.mark.parametrize(
    'version, body, warn',
    [
        (None, '', True),
        (3.1, '', True),
        ('3.0', '', True),
        ('3.1', '[atmos_clim]\nmodule = "agni"', True),
        ('3.1', '[atmos_clim]\ncontinua = false', False),
        ('3.1', '[atmos_clim]\ncontinua = true', False),
        ('3.1', '[atmos_clim]\nmodule = "janus"', False),
        ('3.1', 'ref_config = "base.toml"', True),
        (
            '3.1',
            'ref_config = "base.toml"\n["atmos_clim.continua"]\nmethod = "direct"\nvalues = [false]',
            False,
        ),
        ('3.2', '', False),
        ('3.3', '', False),
    ],
)
def test_continuum_notice(tmp_path, capsys, version, body, warn):
    """Only migrations across 3.2 with an implicit AGNI continuum need a notice."""
    header = '' if version is None else f'config_version = {version!r}\n'
    src = _write(tmp_path, f'{header}{body}\n')
    assert mig.main([str(src)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith('Wrote ')
    notices = [i for i, line in enumerate(lines) if 'atmos_clim.continua' in line]
    assert notices == ([1] if warn else [])
    if warn:
        assert lines[1] == (
            'AGNI now includes the gas continuum by default (atmos_clim.continua), '
            'so AGNI runs with a spectral file give different results.'
        )


def test_implicit_fixed_offset_after_migration(tmp_path, capsys):
    """The 3.2 migration explains the oxygen change without a continuum warning."""
    src = _write(tmp_path, 'config_version = "3.2"\n[planet]\nmass_tot = 1.0\n')
    with pytest.raises(ValueError, match='user_constant') as exc:
        read_config_object(src)
    assert 'gas continuum' not in str(exc.value)
    out = tmp_path / 'translated.toml'
    assert mig.main([str(src), '-o', str(out)]) == 0
    notice = capsys.readouterr().out
    assert 'from_O_budget' in notice and 'user_constant' in notice
    assert 'atmos_clim.continua' not in notice
    assert read_config_object(out).planet.fO2_source == 'user_constant'


@pytest.mark.parametrize(
    'setting', ['outgas.module = "dummy"', 'planet.volatile_mode = "gas_prs"']
)
def test_migration_retains_fixed_oxygen_when_no_inversion_is_possible(tmp_path, setting):
    """The migrated file must load without an oxygen inversion."""
    doc = tomlkit.parse(f'config_version = "3.2"\n{setting}\n')
    mig.migrate(doc)
    config = read_config_object(_write(tmp_path, tomlkit.dumps(doc)))
    assert config.planet.fO2_source == 'user_constant'
    if setting.startswith('outgas'):
        assert config.outgas.module == 'dummy'
    else:
        assert config.planet.volatile_mode == 'gas_prs'


@pytest.mark.parametrize(
    'version, seal, oxygen, warn',
    [
        ('3.3', True, None, True),
        ('3.3', True, 'none', False),
        ('3.3', False, None, False),
        (mig.NEW_VERSION, True, None, False),
    ],
)
def test_migration_reports_the_oxygen_choice_for_a_sealed_lid(
    tmp_path, capsys, version, seal, oxygen, warn
):
    """The loader needs an explicit oxygen choice under a seal. Migration cannot choose it."""
    tutorial = _TOOLS.parent / 'input/tutorials/tutorial_lid_seal.toml'
    doc = tomlkit.parse(tutorial.read_text())
    doc['config_version'] = version
    doc['outgas']['lid_seal']['enabled'] = seal
    if oxygen is None:
        del doc['outgas']['calliope']['melt_oxygen']
    src = _write(tmp_path, tomlkit.dumps(doc))
    dst = tmp_path / 'new.toml'
    assert mig.main([str(src), '-o', str(dst)]) == 0
    message = capsys.readouterr().out
    assert ('outgas.calliope.melt_oxygen = "none"' in message) is warn
    assert tomlkit.parse(dst.read_text())['outgas']['calliope'].get('melt_oxygen') == oxygen
    if seal and oxygen is None:
        with pytest.raises(ValueError, match='outgas.calliope.melt_oxygen'):
            read_config_object(dst)
    else:
        assert read_config_object(dst).outgas.lid_seal.enabled is seal


def test_migration_skips_run_checks_for_a_mixed_grid_file(tmp_path, capsys):
    """Even a misplaced run section cannot override the grid reference file."""
    src = _write(
        tmp_path,
        'config_version = "3.3"\nref_config = "planet.toml"\n'
        '[outgas.lid_seal]\nenabled = true\n',
    )
    dst = tmp_path / 'new.toml'
    assert mig.main([str(src), '-o', str(dst)]) == 0
    assert 'melt_oxygen' not in capsys.readouterr().out
    assert tomlkit.parse(dst.read_text())['outgas']['lid_seal']['enabled'] is True


def test_grid_leaves_the_lid_choice_to_the_reference_config(tmp_path, capsys):
    """A grid can refer to a file that sets the melt oxygen choice."""
    src = _write(
        tmp_path,
        'config_version = "3.3"\nref_config = "planet.toml"\n'
        '["outgas.lid_seal.enabled"]\nmethod = "direct"\nvalues = [true, false]\n',
    )
    dst = tmp_path / 'new.toml'
    assert mig.main([str(src), '-o', str(dst)]) == 0
    assert 'melt_oxygen' not in capsys.readouterr().out
    assert tomlkit.parse(dst.read_text())['outgas.lid_seal.enabled']['values'] == [True, False]
    assert tomlkit.parse(dst.read_text())['ref_config'] == 'planet.toml'


@pytest.mark.parametrize('enabled, warn', [('true', True), ('1', False), ('"true"', False)])
def test_migration_recognises_only_a_boolean_seal_in_older_files(
    tmp_path, capsys, enabled, warn
):
    """The notice also applies to a file that needs more than one version step."""
    src = _write(tmp_path, f'config_version = "3.2"\n[outgas.lid_seal]\nenabled = {enabled}\n')
    dst = tmp_path / 'new.toml'
    assert mig.main([str(src), '-o', str(dst)]) == 0
    assert ('outgas.calliope.melt_oxygen = "none"' in capsys.readouterr().out) is warn
    assert 'melt_oxygen' not in dst.read_text()
