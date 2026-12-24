"""Conduction and solidus that Aragog reads from the P-S tables of both bridgmanite entropies.

The tables are the ones ``generate_spider_tables`` writes for a 1 Earth-mass planet from the
installed PALEOS files, and Aragog reads them with its own table reader.

Invariants checked:
- a mantle of uniform temperature conducts no heat (Fourier's law), within the stated limit;
- the solid temperature that Aragog reads at the written solidus is the solidus.

See ``docs/Validation/interior_struct/brg_entropy.md``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from proteus.config import read_config_object
from proteus.interior_struct import zalmoxis as zmod

pytest.importorskip('aragog')
overlay = pytest.importorskip('zalmoxis.eos.paleos_overlay')

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]

_CONFIG = Path(__file__).parents[2] / 'input' / 'all_options.toml'
_OPTIONS = ('debye893', 'paleos')


@pytest.fixture(scope='module')
def tables(tmp_path_factory):
    """Aragog's reader on the tables of each option, written by PROTEUS."""
    from aragog.eos.entropy import EntropyEOS

    if not Path(
        zmod.load_zalmoxis_material_dictionaries()['PALEOS:MgSiO3']['eos_file']
    ).is_file():
        pytest.skip('no PALEOS MgSiO3 tables in FWL_DATA')
    config = read_config_object(_CONFIG)
    found, before = {}, overlay.get_brg_entropy()
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv('PROTEUS_PS_CACHE_DIR', raising=False)
        try:
            for option in _OPTIONS:
                overlay.set_brg_entropy(option)
                outdir = tmp_path_factory.mktemp(option)
                (outdir / 'data').mkdir()
                written = zmod.generate_spider_tables(config, str(outdir))
                found[option] = EntropyEOS(Path(written['eos_dir']))
        finally:
            overlay.set_brg_entropy(before)
    return found


def _conduction(eos, temperature, n_nodes=81):
    """Pressure [Pa] and conductive flux [W/m2] of Aragog at the inner basic nodes of a mantle
    of uniform temperature [K], on a mesh uniform in mass coordinate."""
    from aragog.solver.entropy_solver import EntropySolver

    from tests.interior_energetics.test_aragog_core_balance_smoke import _parameters

    parameters = _parameters()
    parameters.mesh.number_of_nodes = n_nodes
    parameters.mesh.cmb_cell_thickness = parameters.mesh.surface_cell_thickness = 0.0
    solver = EntropySolver(parameters, entropy_eos=eos)
    solver.initialize()
    pressure = np.ravel(solver._P_stag_flat)
    entropy = np.array([eos.entropy_at_temperature(float(p), temperature) for p in pressure])
    np.testing.assert_allclose(eos.temperature(pressure, entropy), temperature, rtol=1e-9)
    solver.state.update(entropy, 0.0)
    flux = np.ravel(solver.state.jcond)[1:-1]
    return np.ravel(solver.state.phase_basic.pressure)[1:-1], flux


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_a_mantle_of_uniform_temperature_conducts_almost_no_heat(tables, validation_plot):
    """The conductive flux of a mantle of 400, 700 and 1300 K, on 81 nodes, stays below
    8 mW/m2 at every inner node with the entropy that PROTEUS uses.

    Aragog computes conduction from the entropy gradient, and the entropy step of the solid at
    12 GPa gives a false flux. The entropy of the PALEOS files gives more than 15 mW/m2 at
    1300 K.

    Reference: Fourier's law, 0 at uniform temperature (analytical). See
    ``docs/Validation/interior_struct/brg_entropy.md``.
    """
    T = (400.0, 700.0, 1300.0)
    flux = {name: [_conduction(eos, t) for t in T] for name, eos in tables.items()}
    peak = {name: [np.abs(q).max() * 1e3 for _, q in f] for name, f in flux.items()}
    assert max(peak['debye893']) < 8.0, peak
    assert peak['paleos'][-1] > 15.0, peak
    for new, old in zip(peak['debye893'], peak['paleos']):
        assert new < old

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.5, 4.6))
        ink = plt.rcParams['text.color']
        for name, fmt, face in (('debye893', 'o-', None), ('paleos', 'o:', 'none')):
            for i, t in enumerate(T):
                P, q = flux[name][i]
                near = (P > 6e9) & (P < 20e9)
                label = f'{t:.0f} K' if face is None else None
                ax.plot(P[near] / 1e9, 1e3 * q[near], fmt, color=f'C{i}', mfc=face, label=label)
        ax.plot([], [], color=ink, label='debye893')
        ax.plot([], [], ':', color=ink, label='paleos')
        for y in (-8.0, 8.0):
            ax.axhline(y, color=ink, alpha=0.5, lw=0.8, label='limit' if y > 0 else None)
        ax.set_xlabel('Pressure [GPa]')
        ax.set_ylabel(r'Conductive flux [mW m$^{-2}$]')
        legend = ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.27), ncol=3)
        fig.tight_layout()
        fig.canvas.draw()  # places the legend
        assert legend.get_window_extent().y1 < ax.xaxis.label.get_window_extent().y0
        return fig

    validation_plot(figure, 'interior_struct_brg_entropy_conduction')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_aragog_reads_the_solidus_at_the_written_solidus(tables, validation_plot):
    """The solid temperature at the written solidus, both read by Aragog at 20000 pressures from
    1 bar to 349.9 GPa, is 0.8 times the PALEOS liquidus within 5 K for both entropies.

    Reference: the solidus that the tables are built for, a formula in pressure.
    """
    from zalmoxis.melting_curves import paleos_liquidus

    P = np.geomspace(1e5, 3.499e11, 20000)
    solidus = 0.8 * np.array([paleos_liquidus(p) for p in P])
    error = {
        name: np.abs(eos.temperature(P, eos.solidus_entropy(P)) - solidus)
        for name, eos in tables.items()
    }
    peak = {name: (e.max(), P[e.argmax()] / 1e9) for name, e in error.items()}
    assert all(largest < 5.0 for largest, _ in peak.values()), peak
    # The formula itself varies by far more than the tolerance over the pressure range.
    assert np.ptp(solidus) > 1000.0

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for name, e in error.items():
            # The largest error of each 100 pressures, at the pressure where it occurs.
            largest = e.reshape(-1, 100).argmax(axis=1) + np.arange(0, P.size, 100)
            ax.plot(P[largest] / 1e9, e[largest], label=name)
        ax.axhline(5.0, color=plt.rcParams['text.color'], alpha=0.5, lw=0.8, label='limit')
        ax.set_xscale('log')
        ax.set_xlabel('Pressure [GPa]')
        ax.set_ylabel('Solidus error [K]')
        legend = ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.27), ncol=3)
        fig.tight_layout()
        fig.canvas.draw()  # places the legend
        assert legend.get_window_extent().y1 < ax.xaxis.label.get_window_extent().y0
        return fig

    validation_plot(figure, 'interior_struct_brg_entropy_solidus')
