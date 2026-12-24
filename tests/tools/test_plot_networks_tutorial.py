"""
Unit tests for ``tools/plot_networks_tutorial.py``.

The two run folders are synthetic: each holds the short ``offchem/vulcan.csv`` that the
tool reads. The figure is drawn on the Agg backend and its axes are read back.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

_script = Path(__file__).resolve().parents[2] / 'tools' / 'plot_networks_tutorial.py'
_spec = importlib.util.spec_from_file_location('plot_networks_tutorial_under_test', _script)
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)

PRESSURE_PA = np.array([1e-1, 1e2, 1e5])  # top of the column first, as VULCAN's table


@pytest.fixture
def runs(tmp_path):
    """Two run folders; the mixing ratios of the second are 10 times those of the first."""
    folders = []
    for name, factor in (('run_2024', 1.0), ('run_2025', 10.0)):
        (tmp_path / name / 'offchem').mkdir(parents=True)
        rows = ['p ' + ' '.join(tool.GASES)]
        for level, p in enumerate(PRESSURE_PA):
            values = [factor * 10.0 ** -(3 + i + level) for i in range(len(tool.GASES))]
            rows.append(f'{p:.8e} ' + ' '.join(f'{v:.8e}' for v in values))
        (tmp_path / name / 'offchem' / 'vulcan.csv').write_text('\n'.join(rows) + '\n')
        folders.append(tmp_path / name)
    yield folders
    plt.close('all')


def test_profiles_draw_each_gas_dashed_for_2024_and_solid_for_2025(runs, tmp_path):
    """Each network has one line per gas in the colour of that gas, against pressure in bar;
    the first folder is dashed. Exchanged folders would exchange the factor of 10."""
    fig = tool.make_profiles(runs, tmp_path / 'networks.png')

    ax = fig.axes[0]
    old, new = ax.lines[: len(tool.GASES)], ax.lines[len(tool.GASES) :]
    assert [line.get_linestyle() for line in (*old, *new)] == ['--'] * 4 + ['-'] * 4
    for i, (a, b) in enumerate(zip(old, new, strict=True)):
        assert a.get_color() == b.get_color()
        np.testing.assert_allclose(a.get_xdata(), 10.0 ** -(3 + i + np.arange(3)), rtol=1e-6)
        np.testing.assert_allclose(b.get_xdata(), 10.0 * a.get_xdata(), rtol=1e-6)
        np.testing.assert_allclose(a.get_ydata(), [1e-6, 1e-3, 1.0], rtol=1e-6)
    assert ax.yaxis_inverted()
    labels = [text.get_text() for text in fig.legends[0].get_texts()]
    assert labels[-2:] == ['network of 2024', 'network of 2025']
    assert [re.sub('[^A-Z0-9]', '', gas) for gas in labels[:-2]] == ['H2S', 'CS2', 'CH3', 'CH2']


def test_command_line_writes_the_named_figure(runs, tmp_path, capsys):
    """The command draws the 2 folders in the given order into the named file."""
    out = tmp_path / 'figure.png'
    with patch.object(tool, 'make_profiles', wraps=tool.make_profiles) as draw:
        tool.main([str(runs[0]), str(runs[1]), '--output', str(out)])

    draw.assert_called_once_with([runs[0], runs[1]], out)
    assert out.read_bytes()[:8] == b'\x89PNG\r\n\x1a\n'
    assert str(out) in capsys.readouterr().out
