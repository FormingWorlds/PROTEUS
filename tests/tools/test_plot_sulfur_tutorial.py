"""Unit tests for ``tools/plot_sulfur_tutorial.py``.

The 2 run folders hold a short synthetic helpfile. The figure is drawn on the Agg backend and
its lines are read back; no image is compared.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

_script = Path(__file__).resolve().parents[2] / 'tools' / 'plot_sulfur_tutorial.py'
_spec = importlib.util.spec_from_file_location('plot_sulfur_tutorial_under_test', _script)
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)


def _run(folder: Path, fluxes) -> Path:
    """Write a helpfile with 1 row at time 0, then 3 rows in which the magma cools."""
    folder.mkdir()
    rows = ['Time\tT_magma\tF_atm', '0.0\t1600.0\t1.0']
    temps = (1590.0, 1550.0, 1502.0)
    rows += [f'{10.0**k}\t{t}\t{f}' for k, (t, f) in enumerate(zip(temps, fluxes))]
    (folder / 'runtime_helpfile.csv').write_text('\n'.join(rows) + '\n')
    return folder


def test_each_run_keeps_its_own_line_and_label(tmp_path):
    """The first folder is the run with S3 to S8, and the row at time 0 is left out."""
    fluxes = ([6100.0, 7900.0, 5300.0], [970.0, 600.0, 240.0])
    runs = [_run(tmp_path / name, f) for name, f in zip(('on', 'off'), fluxes)]
    fig = tool.make_heat_loss(runs, tmp_path / 'out.png')
    loss, cooling = fig.axes
    for line, flux in zip(loss.lines, fluxes, strict=True):
        np.testing.assert_allclose(line.get_xdata(), [1590.0, 1550.0, 1502.0], rtol=1e-12)
        np.testing.assert_allclose(line.get_ydata(), flux, rtol=1e-12)
    np.testing.assert_allclose(cooling.lines[0].get_xdata(), [1.0, 10.0, 100.0], rtol=1e-12)
    labels = [text.get_text() for text in cooling.get_legend().get_texts()]
    assert labels == [r'S$_2$ to S$_8$', r'S$_2$ alone']
    # the magma cools from left to right
    assert loss.get_xlim()[0] > loss.get_xlim()[1]
    assert (tmp_path / 'out.png').stat().st_size > 0
    plt.close(fig)


def test_a_missing_run_folder_stops_the_plot(tmp_path):
    """With 1 folder, or without its helpfile, no figure is written."""
    run = _run(tmp_path / 'on', [6100.0, 7900.0, 5300.0])
    with pytest.raises(ValueError, match='argument 2 is longer'):
        tool.make_heat_loss([run], tmp_path / 'out.png')
    with pytest.raises(FileNotFoundError):
        tool.make_heat_loss([run, tmp_path / 'off'], tmp_path / 'out.png')
    assert not (tmp_path / 'out.png').exists()
    plt.close('all')
