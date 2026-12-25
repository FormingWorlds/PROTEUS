"""Liquidus that Aragog reads from the P-S tables for both forms of the curve.

The tables are the ones ``generate_spider_tables`` writes for a planet of 10 Earth masses from
the installed PALEOS files, and Aragog reads them with its own table reader.

Invariants checked:
- the melt temperature that Aragog reads at the exact liquidus is the PALEOS liquidus;
- both forms of the curve lie above the solidus at every pressure.

See ``docs/Validation/interior_struct/zalmoxis.md``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from proteus.config import read_config_object
from proteus.interior_struct import zalmoxis as zmod

pytest.importorskip('aragog')
export = pytest.importorskip('zalmoxis.eos_export')

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]

_CONFIG = Path(__file__).parents[2] / 'input' / 'all_options.toml'


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_aragog_reads_the_paleos_liquidus_with_the_exact_curve(
    tmp_path, monkeypatch, validation_plot
):
    """The melt temperature at the written liquidus, both read by Aragog at 20000 pressures from
    1 bar to 1699.9 GPa, is the PALEOS liquidus within 5 K with ``liquidus_curve = 'exact'``.

    With ``'flat'`` it is over 1000 K too hot at the highest pressure, where the liquid entropy
    along the liquidus has fallen below its peak and the written curve stays at the peak.

    Reference: the liquidus that the tables are built for, a formula in pressure. See
    ``docs/Validation/interior_struct/zalmoxis.md``.
    """
    from aragog.eos.entropy import EntropyEOS
    from zalmoxis.melting_curves import paleos_liquidus

    if not hasattr(export, 'LIQUIDUS_CURVES'):
        pytest.skip('the installed Zalmoxis writes only the flat liquidus')
    if not Path(
        zmod.load_zalmoxis_material_dictionaries()['PALEOS:MgSiO3']['eos_file']
    ).is_file():
        pytest.skip('no PALEOS MgSiO3 tables in FWL_DATA')
    monkeypatch.delenv('PROTEUS_PS_CACHE_DIR', raising=False)
    config = read_config_object(_CONFIG)
    config.planet.mass_tot = 10.0  # tables up to 1700 GPa
    P = np.geomspace(1e5, 1.6999e12, 20000)
    liquidus = np.array([paleos_liquidus(p) for p in P])
    error = {}
    for curve in ('exact', 'flat'):
        config.interior_struct.zalmoxis.liquidus_curve = curve
        (tmp_path / curve / 'data').mkdir(parents=True)
        eos = EntropyEOS(
            Path(zmod.generate_spider_tables(config, str(tmp_path / curve))['eos_dir'])
        )
        S_liq = eos.liquidus_entropy(P)
        assert (S_liq > eos.solidus_entropy(P)).all()
        error[curve] = eos.temperature(P, S_liq) - liquidus
    assert np.abs(error['exact']).max() < 5.0
    assert error['flat'][-1] > 1000.0

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.5, 4.4))
        for curve, err in error.items():
            # The largest error of each 200 pressures, at their middle.
            ax.plot(P[100::200] / 1e9, np.abs(err).reshape(-1, 200).max(axis=1), label=curve)
        ax.axhline(5.0, color=plt.rcParams['text.color'], alpha=0.5, lw=0.8, label='limit')
        ax.set(xscale='log', yscale='log', xlabel='Pressure [GPa]')
        ax.set_ylabel('Liquidus error [K]')
        legend = ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3)
        fig.tight_layout()
        fig.canvas.draw()  # places the legend
        assert legend.get_window_extent().y1 < ax.xaxis.label.get_window_extent().y0
        return fig

    validation_plot(figure, 'interior_struct_liquidus_curve')
