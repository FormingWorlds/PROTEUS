"""The calculated MgSiO3 melt in the P-S tables and in the start of a run, on the PALEOS files.

``generate_spider_tables`` writes the tables of both melts for a 1 Earth-mass planet with the
2-phase mantle, and the ``liquidus_super`` start reads them.

Invariants checked:
- the melt changes the melt tables only: the solid stays equal at equal pressure and entropy;
- a start that the melt table can hold has its superheat, and no start gets a lower one.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from proteus.config import read_config_object
from proteus.interior_energetics.common import InitialConditionError, compute_initial_entropy
from proteus.interior_struct import table_options as opts
from proteus.interior_struct import zalmoxis as zmod

pytest.importorskip('aragog')
overlay = pytest.importorskip('zalmoxis.eos.melt_overlay')

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]

_CONFIG = Path(__file__).parents[2] / 'input' / 'all_options.toml'
_ROW = {'P_cmb': 1.42e11, 'R_int': 6.4e6, 'R_core': 3.5e6}


def _run(melt, superheat=500.0, *, liquidus='flat', mass=1.0):
    """Config of a ``liquidus_super`` start of ``mass`` Earth masses; the process takes its
    options."""
    config = read_config_object(_CONFIG)
    config.planet.mass_tot = mass
    config.interior_struct.zalmoxis.liquidus_curve = liquidus
    config.interior_struct.zalmoxis.mantle_eos = 'PALEOS-2phase:MgSiO3'
    config.interior_struct.zalmoxis.melt_heat = melt
    config.planet.temperature_mode = 'liquidus_super'
    config.planet.delta_T_super = superheat
    opts.select_table_options(config, '')
    return config


@pytest.fixture(scope='module', autouse=True)
def _options_of_the_process():
    """Skip without the PALEOS files; give the process its table options back at the end."""
    liquid = zmod.load_zalmoxis_material_dictionaries()['PALEOS-2phase:MgSiO3']
    if not Path(liquid['melted_mantle']['eos_file']).is_file():
        pytest.skip('no PALEOS MgSiO3 tables in FWL_DATA')
    before = {option: opts.selected_value(option) for option in opts.OPTIONS}
    yield
    for option, value in before.items():
        opts.use_value(option, value)
    zmod._clear_superliquidus_cache()


@pytest.fixture(scope='module')
def folders(tmp_path_factory):
    """The table folder of each melt, written by PROTEUS."""
    found = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv('PROTEUS_PS_CACHE_DIR', raising=False)
        for melt in overlay.MELT_HEAT_OPTIONS:
            outdir = tmp_path_factory.mktemp(melt)
            found[melt] = zmod.generate_spider_tables(_run(melt), str(outdir))['eos_dir']
    return found


@pytest.mark.physics_invariant
def test_the_melt_changes_the_melt_tables_only(folders):
    """At equal pressure and entropy the solid is the same to 0.3 percent, the change of its
    entropy axis with the end of the melt. The liquidus entropy is equal at 1 bar and falls
    more with pressure, by 440 to 460 J/kg/K at the core-mantle boundary."""
    from aragog.eos.entropy import EntropyEOS

    for melt, folder in folders.items():
        assert opts.table_value(opts.MELT_HEAT, folder) == melt
    for old in Path(folders['paleos']).glob('*melt*.dat'):
        assert old.read_bytes() != (Path(folders['twostate']) / old.name).read_bytes()
    old, new = (EntropyEOS(Path(folder)) for folder in folders.values())
    P = np.geomspace(1e5, _ROW['P_cmb'], 2000)
    solidus = old.solidus_entropy(P)
    np.testing.assert_allclose(new.solidus_entropy(P), solidus, rtol=0, atol=1.0)
    for below in (5.0, 50.0, 200.0, 800.0):
        for read in ('temperature', 'density', 'heat_capacity'):
            solid = [getattr(eos, read)(P, solidus - below) for eos in (old, new)]
            np.testing.assert_allclose(solid[1], solid[0], rtol=3e-3)
    fall = old.liquidus_entropy(P) - new.liquidus_entropy(P)
    assert abs(fall[0]) < 0.1 and np.diff(fall).min() > -0.1
    assert 440.0 < fall[-1] < 460.0


@pytest.mark.physics_invariant
def test_the_exact_liquidus_belongs_to_the_calculated_melt(tmp_path, monkeypatch):
    """With both options the melt at the written liquidus of a planet of 10 Earth masses has the
    PALEOS liquidus temperature within 5 K. The liquidus entropy falls at high pressure and
    stays above the solidus."""
    from aragog.eos.entropy import EntropyEOS
    from zalmoxis import eos_export
    from zalmoxis.melting_curves import paleos_liquidus

    if not hasattr(eos_export, 'LIQUIDUS_CURVES'):
        pytest.skip('the installed Zalmoxis writes only the flat liquidus')
    monkeypatch.delenv('PROTEUS_PS_CACHE_DIR', raising=False)
    config = _run('twostate', liquidus='exact', mass=10.0)
    folder = zmod.generate_spider_tables(config, str(tmp_path))['eos_dir']
    assert opts.table_value(opts.MELT_HEAT, folder) == 'twostate'
    assert opts.table_value(opts.LIQUIDUS_CURVE, folder) == 'exact'
    eos = EntropyEOS(Path(folder))
    P = np.geomspace(1e5, 1.6999e12, 20000)
    S = eos.liquidus_entropy(P)
    liquidus = [paleos_liquidus(p) for p in P]
    np.testing.assert_allclose(eos.temperature(P, S), liquidus, rtol=0, atol=5.0)
    assert (S > eos.solidus_entropy(P)).all()
    assert S.max() - S[-1] > 100.0


@pytest.mark.physics_invariant
@pytest.mark.parametrize('melt', ['paleos', 'twostate'])
def test_a_start_within_the_table_has_its_superheat(folders, melt):
    """A superheat of 500 K is reached with both melts, by a state inside the melt table at
    the surface and at the core-mantle boundary."""
    from aragog.eos.entropy import EntropyEOS

    config, eos = _run(melt), EntropyEOS(Path(folders[melt]))
    S = compute_initial_entropy(config, _ROW, spider_eos_dir=folders[melt])
    P = np.geomspace(1e5, _ROW['P_cmb'], 2000)
    margin = eos.temperature(P, np.full_like(P, S)) - eos.temperature(
        P, eos.liquidus_entropy(P)
    )
    assert margin.min() == pytest.approx(500.0, abs=1.0)
    assert np.all(eos.domain.melt.distance(P, S) == 0.0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('superheat, end', [(3000.0, 4976.0), (4000.0, 5248.0)])
def test_a_superheat_above_the_melt_table_stops_the_run(folders, superheat, end):
    """At 1 bar the liquid file ends at 5248 K and the P-S tables hold valid melt up to 4976 K.
    With the calculated melt a start above either end stops with the file or folder, this end and
    the largest superheat; with the melt of the files the run starts with that superheat."""
    table = folders['twostate'] if end < 5000.0 else 'liquid.dat'
    with pytest.raises(InitialConditionError) as found:
        compute_initial_entropy(
            _run('twostate', superheat), _ROW, spider_eos_dir=folders['twostate']
        )
    message = str(found.value)
    for part in (f'superheat of {superheat:.0f} K', f'{table} holds no start above', '142 GPa'):
        assert part in message
    possible, last = (
        float(re.search(rf'{words} (\d+) K', message)[1])
        for words in ('largest one is', 'temperature of')
    )
    assert last == pytest.approx(end, abs=5.0)
    assert 2000.0 < possible < superheat
    config = _run('paleos', superheat)
    entropy = compute_initial_entropy(config, _ROW, spider_eos_dir=folders['paleos'])
    anchor = zmod.solve_superliquidus_adiabat(config, _ROW)
    assert entropy > 5000.0 and anchor['clamped'] is True
