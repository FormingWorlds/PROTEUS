"""Tests of the melting-curve guard on the served melting-curve records and the 1 TPa EOS tables.

The module fetches the records r15728072 (``Wolf_Bower+2018``), r15728091 (``Monteux+600``) and
r15728138 (``Monteux-600``), the WB 1 TPa P-S tables r19473625 and the Zalmoxis WolfBower2018
and PALEOS-2phase tables into FWL_DATA, so it runs in the slow tier (misc shard of ``ci-nightly.yml``).

Invariants checked: the limits that the P-S derivation of a run gives for each served set lie
where the rows of the record show them; the stored file limit of ``Wolf_Bower+2018`` equals its
derived liquidus table edge; at a pressure lower than the first row of a set the Zalmoxis structure
takes the solid density and a two-phase mantle EOS the solid adiabatic gradient, which is why both stop there.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from proteus.interior_energetics import melting_guard as mg
from tests.interior_energetics.test_melting_guard import GPA, _write_pt

pytestmark = [pytest.mark.slow, pytest.mark.timeout(1800)]

ENDS = {mg.FILE_START, mg.FILE_END}


@pytest.fixture(scope='module')
def tables(tmp_path_factory):
    """Fetch the served records and the 1 TPa tables; return the rectangular T(P, S) tables."""
    from proteus.data import (
        MELTING_MONTEUX_MINUS600,
        MELTING_MONTEUX_PLUS600,
        MELTING_WOLF_BOWER_2018,
        fetch_dataset,
    )
    from proteus.interior_energetics.wrapper import _rectangularize_spider_ps_file
    from proteus.utils.data import GetFWLData, download_eos_dynamic, resolve_lookup_table_dir

    root = GetFWLData()
    for key in (MELTING_WOLF_BOWER_2018, MELTING_MONTEUX_PLUS600, MELTING_MONTEUX_MINUS600):
        fetch_dataset(key, data_root=root)
    download_eos_dynamic()
    eos, out = Path(resolve_lookup_table_dir()), tmp_path_factory.mktemp('eos')
    for f in ('temperature_melt.dat', 'temperature_solid.dat'):
        _rectangularize_spider_ps_file(str(eos / f), str(out / f))
    return out


def _pair(name):
    from proteus.utils.data import FWL_DATA_DIR, resolve_melting_curve_files

    sol, liq = resolve_melting_curve_files(name, data_root=FWL_DATA_DIR)
    assert sol.is_file() and liq.is_file(), name
    return sol, liq


def _limits(tables, name):
    """The limits of a served set from the P-S derivation of a run, keyed by check."""
    from proteus.interior_energetics.wrapper import _override_melting_curves_from_pt

    sol, liq = _pair(name)
    limits = _override_melting_curves_from_pt(str(tables), str(sol), str(liq), name=name)
    return {lim['check']: lim for lim in limits}


def _ends_hold(name, lims, caplog):
    """The served files run from 0 to 999 GPa, beyond every other limit, with no row below the floor."""
    assert lims[mg.FILE_END]['valid_to'] == pytest.approx(999.0 * GPA, rel=1e-9), name
    starts = lims[mg.FILE_START]['starts']
    assert [(st[1], st[3]) for st in starts] == [(0.0, 'first row')] * 2, name
    with caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.melting_guard'):
        mg.check_limits([lims[mg.FILE_START]], 1.0 * GPA, 0.0)
    assert not [r for r in caplog.records if 'less than the first row' in r.getMessage()]
    others = [lim['valid_to'] or lim['fault_at'] for c, lim in lims.items() if c not in ENDS]
    assert max(others) < lims[mg.FILE_END]['valid_to'], name


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_wolf_bower_fails_where_the_record_shows(tables, validation_plot, caplog):
    """Wolf_Bower+2018 (r15728072) mapped into the 1 TPa tables r19473625.

    Its rows above 397 GPa (liquidus) and 870 GPa (solidus) equal T at the entropy maximum of the
    table, and its solidus passes the liquidus at 475 GPa. The stored file limit must equal the
    derived liquidus table edge.
    """
    from proteus.interior_energetics.wrapper import _load_spider_ps_phase_table

    wb = _limits(tables, 'Wolf_Bower+2018')
    assert set(wb) == {mg.ORDER_CHECK, mg.TABLE_EDGE_SOLIDUS, mg.TABLE_EDGE_LIQUIDUS, *ENDS}
    assert wb[mg.TABLE_EDGE_LIQUIDUS]['valid_to'] == pytest.approx(397.0 * GPA, rel=1e-9)
    assert wb[mg.TABLE_EDGE_LIQUIDUS]['fault_at'] == pytest.approx(398.0 * GPA, rel=1e-9)
    assert wb[mg.TABLE_EDGE_SOLIDUS]['fault_at'] == pytest.approx(871.0 * GPA, rel=1e-9)
    assert wb[mg.ORDER_CHECK]['fault_at'] == pytest.approx(475.0 * GPA, rel=1e-9)
    sol, liq = _pair('Wolf_Bower+2018')
    assert (
        mg.file_limit('Wolf_Bower+2018', sol)['valid_to']
        == (wb[mg.TABLE_EDGE_LIQUIDUS]['valid_to'])
    )
    _ends_hold('Wolf_Bower+2018', wb, caplog)

    def figure():
        import matplotlib.pyplot as plt

        P_s, T_s = mg.read_pt_curve(sol)
        P_l, T_l = mg.read_pt_curve(liq)
        P_g, _, T_g = _load_spider_ps_phase_table(str(tables / 'temperature_melt.dat'))
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(P_s[::20] / GPA, T_s[::20] / 1e3, label='solidus')
        ax.plot(P_l[::20] / GPA, T_l[::20] / 1e3, label='liquidus')
        ax.plot(P_g[::16] / GPA, T_g.max(axis=1)[::16] / 1e3, ls=':', label='ceiling')
        ink = plt.rcParams['text.color']
        for lim, ls, text in (
            (wb[mg.TABLE_EDGE_LIQUIDUS], '--', 'table edge'),
            (wb[mg.ORDER_CHECK], '-.', 'order check'),
        ):
            ax.axvline(lim['fault_at'] / GPA, ls=ls, color=ink, alpha=0.5, label=text)
        ax.set(xlabel='Pressure [GPa]', ylabel='Temperature [kK]', xlim=(0.0, 1000.0))
        ax.set_yticks([5.0, 10.0, 15.0])
        ax.grid(False)
        legend = ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.18), ncols=3)
        fig.tight_layout()
        box = legend.get_window_extent(fig.canvas.get_renderer())
        assert not any(
            line.get_transform()
            .transform_path(line.get_path())
            .intersects_bbox(box, filled=False)
            for line in ax.lines
        )
        return fig

    validation_plot(figure, 'interior_energetics_melting_guard_wolf_bower')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_monteux_minus_600_fails_at_its_liquidus_table_edge(tables, caplog):
    """Monteux-600 (r15728138): the liquidus leaves the 1 TPa table at 714 GPa; no order fault."""
    m600 = _limits(tables, 'Monteux-600')
    assert set(m600) == {mg.TABLE_EDGE_LIQUIDUS, *ENDS}
    assert m600[mg.TABLE_EDGE_LIQUIDUS]['fault_at'] == pytest.approx(714.0 * GPA, rel=1e-9)
    _ends_hold('Monteux-600', m600, caplog)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_monteux_plus_600_fails_its_order_check_from_the_first_row(tables, caplog):
    """Monteux+600 (r15728091) holds the solidus 600 K above the liquidus (Monteux et al. 2016, Eq. 10)."""
    m_plus = _limits(tables, 'Monteux+600')
    assert set(m_plus) == {mg.ORDER_CHECK, mg.TABLE_EDGE_LIQUIDUS, *ENDS}
    assert m_plus[mg.ORDER_CHECK]['valid_to'] is None
    assert m_plus[mg.ORDER_CHECK]['fault_at'] == 0.0
    assert m_plus[mg.TABLE_EDGE_LIQUIDUS]['fault_at'] == pytest.approx(617.0 * GPA, rel=1e-9)
    _ends_hold('Monteux+600', m_plus, caplog)
    with pytest.raises(mg.MeltingCurveRangeError, match='solidus above liquidus from 0 GPa'):
        mg.check_limits(list(m_plus.values()), 10.0 * GPA)


@pytest.mark.physics_invariant
def test_zalmoxis_takes_the_solid_density_shallower_than_the_first_row(tmp_path):
    """Zalmoxis reads NaN shallower than the first row of a set and takes the solid density of a melt."""
    from zalmoxis.eos import tdep

    from proteus.utils.data import download_zalmoxis_eos, get_zalmoxis_EOS, load_melting_curve

    download_zalmoxis_eos('WolfBower2018:MgSiO3')
    mat = get_zalmoxis_EOS()[1]
    P = np.linspace(0.1, 100.0, 50) * GPA
    f_sol = load_melting_curve(_write_pt(tmp_path / 'solidus.dat', P, 1500.0 + 10.0 * P / GPA))
    f_liq = load_melting_curve(_write_pt(tmp_path / 'liquidus.dat', P, 1800.0 + 10.0 * P / GPA))
    solid = tdep.get_tabulated_eos(0.05 * GPA, mat, 'solid_mantle', 4000.0, {})
    melt = tdep.get_tabulated_eos(0.05 * GPA, mat, 'melted_mantle', 4000.0, {})
    assert tdep.get_Tdep_density(0.05 * GPA, 4000.0, mat, f_sol, f_liq, {}) == solid
    assert solid > 1.5 * melt
    assert tdep.get_Tdep_density(0.2 * GPA, 4000.0, mat, f_sol, f_liq, {}) == pytest.approx(
        tdep.get_tabulated_eos(0.2 * GPA, mat, 'melted_mantle', 4000.0, {}), rel=1e-12
    )


@pytest.mark.physics_invariant
def test_a_two_phase_gradient_takes_the_solid_table_shallower_than_the_first_row(tmp_path):
    """The PALEOS-2phase gradient reads NaN curves shallower than the first row and takes the solid table."""
    from scipy.interpolate import interp1d
    from zalmoxis.mixing import LayerMixture, get_mixed_nabla_ad

    from proteus.interior_struct.zalmoxis import load_zalmoxis_material_dictionaries
    from proteus.utils.data import download_zalmoxis_eos, load_melting_curve

    download_zalmoxis_eos('PALEOS-2phase:MgSiO3')
    mat = load_zalmoxis_material_dictionaries()
    mix = LayerMixture(components=['PALEOS-2phase:MgSiO3'], fractions=[1.0])
    P = np.linspace(1.0, 100.0, 50) * GPA
    paths = [
        _write_pt(tmp_path / f'{k}.dat', P, T0 + 10.0 * P / GPA)
        for k, T0 in (('s', 1500.0), ('l', 1800.0))
    ]
    nan_curves = [load_melting_curve(p) for p in paths]
    defined = [
        interp1d(P, T0 + 10.0 * P / GPA, bounds_error=False, fill_value='extrapolate')
        for T0 in (1500.0, 1800.0)
    ]
    solid = [interp1d(P, 1.0e5 + 0.0 * P, bounds_error=False, fill_value=1.0e5)] * 2

    def nabla(curves):
        return get_mixed_nabla_ad(0.5 * GPA, 4000.0, mix, mat, {}, *curves)

    assert np.isnan(nan_curves[0](0.5 * GPA))
    assert nabla(nan_curves) == nabla(solid)
    assert nabla(nan_curves) > 2.0 * nabla(defined)
