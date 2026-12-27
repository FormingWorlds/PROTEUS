"""The equilibrium melting curve in a run on the PALEOS files (``mantle_melting_curve``).

PROTEUS writes the P-S tables of a planet with each curve, and the test reads the liquidus and
the solidus from each place that a run takes them from.

Invariants checked:
- every place gives the curve of the run, and the solidus is 0.8 of it;
- tables of the other curve stop the run;
- a ``liquidus_super`` start has its superheat above the curve of the run.

See ``docs/Validation/interior_struct/zalmoxis.md``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from proteus.config import read_config_object
from proteus.interior_energetics import adiabat, aragog, common, rheology_prf
from proteus.interior_struct import table_options as opts
from proteus.interior_struct import zalmoxis as zmod
from proteus.interior_struct.melting_curve_check import TABLE_TOLERANCE, check_melting_curve

pytest.importorskip('aragog')
pytest.importorskip('zalmoxis.eos.mantle_melting_curve')

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]

_CONFIG = Path(__file__).parents[2] / 'input' / 'all_options.toml'
_ROW = {'P_cmb': 1.42e11, 'R_int': 6.4e6, 'R_core': 3.5e6}


def _run(curve, mass=1.0):
    """Config of a ``liquidus_super`` start with ``curve``; the process takes its options."""
    config = read_config_object(_CONFIG)
    config.planet.mass_tot = mass
    config.planet.temperature_mode = 'liquidus_super'
    config.planet.delta_T_super = 500.0
    zalmoxis = config.interior_struct.zalmoxis
    zalmoxis.mantle_eos, zalmoxis.liquidus_curve = 'PALEOS-2phase:MgSiO3', 'exact'
    zalmoxis.melt_heat, zalmoxis.brg_entropy = 'twostate', 'debye893'
    zalmoxis.mantle_melting_curve = curve
    opts.select_table_options(config, '')
    return config


@pytest.fixture(scope='module', autouse=True)
def _options_of_the_process():
    """Skip without the PALEOS files; give the process its table options back at the end."""
    pair = zmod.load_zalmoxis_material_dictionaries()['PALEOS-2phase:MgSiO3']
    if not Path(pair['melted_mantle']['eos_file']).is_file():
        pytest.skip('no PALEOS MgSiO3 tables in FWL_DATA')
    before = {option: opts.selected_value(option) for option in opts.OPTIONS}
    yield
    for option, value in before.items():
        opts.use_value(option, value)
    zmod._clear_superliquidus_cache()


@pytest.fixture(scope='module')
def folders(tmp_path_factory):
    """The table folder of each curve for 1 Earth mass, written by PROTEUS."""
    found = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv('PROTEUS_PS_CACHE_DIR', raising=False)
        for curve in ('paleos', 'equilibrium'):
            outdir = tmp_path_factory.mktemp(curve)
            found[curve] = zmod.generate_spider_tables(_run(curve), str(outdir))['eos_dir']
    return found


def _table_error(folder, liquidus, P):
    """Temperatures of the tables at the liquidus and at the solidus minus the curve [K]."""
    eos = common._load_entropy_eos(folder)
    melt = eos.temperature(P, eos.liquidus_entropy(P)) - liquidus
    return melt, eos.temperature(P, eos.solidus_entropy(P)) - 0.8 * liquidus


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_every_place_of_a_run_has_the_equilibrium_curve(folders, tmp_path, validation_plot):
    """From 1 bar to 142 GPa the melt of the P-S tables at the liquidus entropy and the solid at
    the solidus entropy have the curve and 0.8 of it within 5 K. The structure, the melt model
    and the rheology have it within 0.01 K, the P-T files of Aragog within 0.5 K at 4 pressures.

    Tables of the published liquidus miss the curve by up to 940 K, so a run with them stops.

    Reference: the curve of Zalmoxis, whose own page checks it against the Gibbs energies of the
    tables. See ``docs/Validation/interior_struct/zalmoxis.md``.
    """
    from zalmoxis.melting_curves import equilibrium_liquidus

    config = _run('equilibrium')
    P = np.geomspace(1e5, _ROW['P_cmb'], 20000)
    curve = equilibrium_liquidus(P)
    mantle_eos = config.interior_struct.zalmoxis.mantle_eos
    for solidus, liquidus in (
        zmod.load_zalmoxis_solidus_liquidus_functions(mantle_eos, config),
        adiabat.load_paleos_melting_curves(config),
    ):
        np.testing.assert_allclose(liquidus(P), curve, rtol=0, atol=0.01)
        np.testing.assert_allclose(solidus(P), 0.8 * curve, rtol=0, atol=0.01)
    np.testing.assert_allclose(rheology_prf.liquidus_temperature(P), curve, rtol=0, atol=0.01)
    points = np.array([5e9, 25e9, 60e9, 135e9])
    for path, factor in zip(aragog._write_paleos_melting_curves(tmp_path, config), (0.8, 1.0)):
        read = np.interp(points, *np.loadtxt(path).T)
        want = factor * equilibrium_liquidus(points)
        np.testing.assert_allclose(read, want, rtol=0, atol=0.5)
    melt, solid = _table_error(folders['equilibrium'], curve, P)
    assert max(np.abs(melt).max(), np.abs(solid).max()) < TABLE_TOLERANCE
    check_melting_curve(config, folders['equilibrium'])
    other = _table_error(folders['paleos'], curve, P)[0]
    assert 930.0 < other.max() < 950.0 and 20e9 < P[other.argmax()] < 23e9
    with pytest.raises(RuntimeError, match='liquidus of the tables'):
        check_melting_curve(config, folders['paleos'])

    def figure():
        import matplotlib.pyplot as plt

        # Pressures of a bin; the plot shows the largest error of each, and round-off as 0.001 K.
        size = 200
        fig, ax = plt.subplots(figsize=(6.5, 4.6), layout='constrained')
        for label, error in (
            ('liquidus of the tables', melt),
            ('solidus of the tables', solid),
            ('tables of the published liquidus', other),
        ):
            ax.plot(
                P[size // 2 :: size] / 1e9,
                np.abs(error).reshape(-1, size).max(axis=1).clip(1e-3),
                label=label,
            )
        ax.axhline(
            TABLE_TOLERANCE, color=plt.rcParams['text.color'], alpha=0.5, lw=0.8, label='limit'
        )
        ax.set(xscale='log', yscale='log', xlabel='Pressure [GPa]')
        ax.minorticks_off()  # keeps the SVG small
        ax.set_ylabel('Distance from the curve [K]')
        legend = fig.legend(loc='outside lower center', ncol=2)
        fig.canvas.draw()  # places the legend
        assert legend.get_window_extent().y1 < ax.xaxis.label.get_window_extent().y0
        return fig

    validation_plot(figure, 'interior_struct_equilibrium_curve')


@pytest.mark.physics_invariant
def test_the_tables_of_10_earth_masses_pass_the_check(tmp_path, monkeypatch):
    """The pressure step of these tables is 5 times that of 1 Earth mass. The check at the start
    passes. From 4 GPa, below which the table has 3 pressures, the error of the liquidus and of the
    solidus is largest at the joint of the curve at 21.64 GPa, and stays below 5 K there."""
    from zalmoxis.melting_curves import equilibrium_liquidus

    monkeypatch.delenv('PROTEUS_PS_CACHE_DIR', raising=False)
    config = _run('equilibrium', mass=10.0)
    folder = zmod.generate_spider_tables(config, str(tmp_path))['eos_dir']
    P = np.geomspace(4e9, 1.6999e12, 20000)
    for error in map(np.abs, _table_error(folder, equilibrium_liquidus(P), P)):
        assert error.max() < TABLE_TOLERANCE
        assert 20e9 < P[error.argmax()] < 23e9


@pytest.mark.physics_invariant
def test_a_start_has_its_superheat_above_the_curve_of_the_run(folders):
    """The smallest distance of the first adiabat from the curve of the run is 500 K, inside the
    melt table. It lies deep in the mantle, where the curves are close, so the first adiabat is
    only 10 to 30 K colder with the equilibrium curve."""
    from zalmoxis.melting_curves import mantle_liquidus

    P, first = np.geomspace(1e5, _ROW['P_cmb'], 2000), {}
    for curve, folder in folders.items():
        config, eos = _run(curve), common._load_entropy_eos(folder)
        S = common.compute_initial_entropy(config, _ROW, spider_eos_dir=folder)
        T = first[curve] = eos.temperature(P, np.full_like(P, S))
        assert (T - mantle_liquidus()(P)).min() == pytest.approx(500.0, abs=5.0)
        assert np.all(eos.domain.melt.distance(P, S) == 0.0)
        anchor = zmod.solve_superliquidus_adiabat(config, _ROW)
        assert anchor['clamped'] is False
        assert anchor['surface_T'] == pytest.approx(T[0], abs=20.0)
    colder = first['paleos'] - first['equilibrium']
    assert 10.0 < colder.min() and colder.max() < 30.0
