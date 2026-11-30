"""Unit tests for tools/ci_phoenix_window.py, the CI step that keeps the PHOENIX window.

Contract checked:
- a missing or malformed ``window:`` in the ``stellar_spectra_phoenix`` block
  stops the step (exit 1) before any fetch;
- every failure after that warns, removes the grid and its archive, and exits 0;
- a fetch keeps only the spectra inside the window, bounds inclusive, and
  writes the marker that makes the next run skip the fetch.

See also:
- .github/actions/setup-proteus/action.yml
- .github/data-manifest.yaml
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import Mock

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

ROOT = Path(__file__).resolve().parents[2]
WINDOW = 'Teff5000-6600_logg4.0-5.0'
INSIDE = ['LTE_T05000_logg4.00_', 'LTE_T06600_logg5.00_', 'LTE_T05800_logg4.50_']
OUTSIDE = [
    'LTE_T04900_logg4.50_',
    'LTE_T06700_logg4.50_',
    'LTE_T05800_logg3.50_',
    'LTE_T05800_logg5.50_',
]


@pytest.fixture(scope='module')
def tool():
    """The shipped ``tools/ci_phoenix_window.py``, loaded as a module."""
    spec = importlib.util.spec_from_file_location(
        'ci_phoenix_window_under_test', ROOT / 'tools' / 'ci_phoenix_window.py'
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _manifest(value, before='', after=''):
    return (
        f'datasets:\n{before}  # PHOENIX grid\n  stellar_spectra_phoenix:\n'
        f'    window: {value}\n{after}\n  aragog:\n    folders: ["x"]\n'
    )


@pytest.mark.parametrize(
    'value',
    [
        WINDOW,
        f'"{WINDOW}"',
        f"'{WINDOW}'",
        f'{WINDOW}  # note',
        f'"{WINDOW}" # note',
    ],
)
def test_window_parses_quotes_and_comments(tool, value):
    """Quotes and a trailing comment around the value give the same window."""
    win = tool.parse_window(_manifest(value))
    assert win == (WINDOW, 5000, 6600, 4.0, 5.0)
    assert win.contains('LTE_T05800_logg4.50_phoenixMedRes_R05000.txt')


def test_window_of_another_block_is_ignored(tool):
    """Only the window inside the stellar_spectra_phoenix block counts."""
    other = '  other:\n    window: Teff1000-2000_logg1.0-2.0\n'
    win = tool.parse_window(_manifest(WINDOW, before=other))
    assert win.label == WINDOW
    assert (win.teff_lo, win.logg_hi) == (5000, 5.0)


@pytest.mark.parametrize(
    ('text', 'found'),
    [
        pytest.param('datasets:\n  aragog:\n    window: ' + WINDOW + '\n', 0, id='no-block'),
        pytest.param(
            'datasets:\n  stellar_spectra_phoenix:\n  aragog:\n    window: ' + WINDOW + '\n',
            0,
            id='window-in-next-block',
        ),
        pytest.param(_manifest(WINDOW, after='    window: ' + WINDOW), 2, id='two-windows'),
        pytest.param(_manifest(WINDOW) * 2, 2, id='two-blocks'),
    ],
)
def test_missing_or_ambiguous_window_stops(tool, text, found):
    """No window, or more than one, in the block is an error that gives the count."""
    with pytest.raises(ValueError) as info:
        tool.parse_window(text)
    assert 'stellar_spectra_phoenix' in str(info.value)
    assert f'found {found}' in str(info.value)


@pytest.mark.parametrize(
    'value',
    [
        f'{WINDOW}.',
        'Teff5000_logg4.0-5.0',
        'Teff5000-6600_logg4.0',
        '',
        '"' + WINDOW,
        'Teff6600-5000_logg4.0-5.0',
        'Teff5000-6600_logg5.0-4.0',
    ],
)
def test_malformed_window_stops(tool, value):
    """Extra characters, a missing bound and lo > hi are all errors."""
    with pytest.raises(ValueError) as info:
        tool.parse_window(_manifest(value))
    assert 'malformed PHOENIX window' in str(info.value)
    assert repr(value) in str(info.value)


def test_shipped_manifest_parses(tool):
    """The shipped window holds the spectrum the std-config nightly run reads."""
    win = tool.parse_window((ROOT / '.github' / 'data-manifest.yaml').read_text())
    assert win.label == WINDOW
    assert win.contains('LTE_T05800_logg4.50_phoenixMedRes_R05000.txt')


def test_window_bounds_are_inclusive(tool):
    """Spectra on a Teff or log g bound are kept; just outside, or another name, dropped."""
    win = tool.parse_window(_manifest(WINDOW))
    assert all(win.contains(stem + 'phoenixMedRes_R05000.txt') for stem in INSIDE)
    assert not any(
        win.contains(stem + 'phoenixMedRes_R05000.txt') for stem in OUTSIDE + ['LTE_bad_']
    )


@pytest.fixture
def layout(tmp_path):
    """An unpacked grid with spectra inside and outside the window, and its archive."""
    base = tmp_path / 'phoenix'
    grid = base / 'FeH-0.0_alpha+0.0'

    def fetch(force):
        grid.mkdir(parents=True, exist_ok=True)
        for stem in INSIDE + OUTSIDE:
            (grid / (stem + 'phoenixMedRes_R05000.txt')).write_text('1 2\n')
        (base / 'FeH-0.0_alpha+0.0_phoenixMedRes_R05000.zip').write_text('zip')
        return True

    return base, grid, Mock(side_effect=fetch)


def _kept(grid):
    return sorted(p.name[:20] for p in grid.glob('LTE_T*.txt'))


@pytest.mark.parametrize(
    ('marker', 'force'), [(None, True), ('Teff1-2_logg1-2', True), (WINDOW, False)]
)
def test_fetch_keeps_the_window(tool, layout, capsys, marker, force):
    """The marker decides the refetch; the window is kept and the archive removed."""
    base, grid, fetch = layout
    if marker is not None:
        grid.mkdir(parents=True)
        (grid / '.ci-window').write_text(marker)
    kept = tool.apply_window(tool.parse_window(_manifest(WINDOW)), grid, base, fetch)
    fetch.assert_called_once_with(force)
    assert kept == len(INSIDE)
    assert _kept(grid) == sorted(INSIDE)
    assert (grid / '.ci-window').read_text() == WINDOW
    assert not list(base.glob('*.zip'))
    assert f'PHOENIX: kept {len(INSIDE)} files ({WINDOW})' in capsys.readouterr().out


@pytest.mark.parametrize('failure', ['returns-false', 'oserror', 'kept-none'])
def test_failure_after_validation_warns_and_cleans_up(tool, layout, capsys, failure):
    """A failed fetch or an empty window warns and leaves no grid or archive to cache."""
    base, grid, fetch = layout
    win = tool.parse_window(_manifest(WINDOW))
    real = fetch.side_effect
    if failure == 'returns-false':
        fetch.side_effect = lambda force: real(force) and False
    elif failure == 'oserror':
        fetch.side_effect = OSError('disk full')
    else:
        win = tool.parse_window(_manifest('Teff9000-9100_logg4.0-5.0'))
    assert tool.apply_window(win, grid, base, fetch) == 0
    assert '::warning::' in capsys.readouterr().out
    assert not grid.exists()
    assert not list(base.glob('*.zip'))


def test_main_stops_before_any_fetch_on_a_bad_window(tool, tmp_path, monkeypatch, capsys):
    """A malformed window gives exit 1 and no call to the fetch."""
    import proteus.utils.data as data

    manifest = tmp_path / 'm.yaml'
    manifest.write_text(_manifest('Teff5000-6600_logg4.0-5.0.'))
    fetch = Mock()
    monkeypatch.setattr(data, 'download_phoenix', fetch)
    assert tool.main(manifest) == 1
    fetch.assert_not_called()
    assert '::error::' in capsys.readouterr().out


def test_main_fetches_the_config_grid(tool, tmp_path, monkeypatch, capsys):
    """main reads the config metallicity and asks for a forced fetch without a marker."""
    import proteus.utils.data as data

    monkeypatch.setattr(data, 'GetFWLData', lambda: tmp_path)
    fetch = Mock(return_value=False)
    monkeypatch.setattr(data, 'download_phoenix', fetch)
    assert tool.main(ROOT / '.github' / 'data-manifest.yaml') == 0
    fetch.assert_called_once_with(FeH=0.0, alpha=0.0, force=True)
    assert '::warning::' in capsys.readouterr().out


def test_setup_step_runs_the_tool_on_linux():
    """The full-data step of setup-proteus calls the tool on Linux runners."""
    text = (ROOT / '.github' / 'actions' / 'setup-proteus' / 'action.yml').read_text()
    assert 'python tools/ci_phoenix_window.py' in text
    assert 'download_phoenix' not in text
