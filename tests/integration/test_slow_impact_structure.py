"""Slow test: the structure of a planet after giant impacts, with real Aragog and Zalmoxis.

Source: ``proteus.interior_energetics.impact_structure`` through
``proteus.accretion.wrapper.apply_impact``. A planet of 1 Earth mass with a cooled mantle takes
3 impacts that melt 10 %, 30 % and all of its mantle. After each one the structure is compared
with an independent solution of hydrostatic balance on a mass grid
(``tests/helpers/_mass_grid_structure.py``) with the same equation of state tables and surface
pressure, at the temperature of the re-melted entropy and with the core at ``T_cmb`` of the row.

Contract clauses checked:
  - R_int and R_core agree within 0.1 % and P_cmb within 1 %, for partial and full re-melts
  - T_cmb_node of the row is the temperature of the lowest entropy at the CMB pressure, T_cmb
    that at the middle of the lowest cell
  - the structure on the fully molten mantle misses R_int by more, after a partial re-melt
  - pressure and temperature of the interior profiles are those of the reference at the same
    share of the mantle mass, and the triggers of the next structure update start from the row
  - the stored curves of the plot are those of this run; ``--validation-plots`` stores them again
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from helpers import PROTEUS_ROOT

from proteus import Proteus
from proteus.accretion.common import ImpactEvent
from proteus.accretion.wrapper import apply_impact
from proteus.interior_energetics.wrapper import _structure_core_table
from proteus.interior_struct import zalmoxis as zal
from proteus.utils.constants import M_earth
from proteus.utils.data import download_sufficient_data
from tests.helpers._mass_grid_structure import mass_grid_structure

pytestmark = [pytest.mark.slow, pytest.mark.timeout(7200)]

CONFIG = PROTEUS_ROOT / 'input' / 'dummy.toml'
F_MELT = (0.1, 0.3, 1.0)
GROWTH = 0.1  # mass of each impactor [M_earth]
STORE = PROTEUS_ROOT / 'tests' / 'data' / 'integration' / 'impact_structure.json'
S_COOLED = 3600.0  # entropy of the cooled mantle [J kg-1 K-1], a mush of low melt fraction


def _molten_runner(output_dir):
    """Run a molten planet through its init stage; return the runner with its live solver."""
    text = CONFIG.read_text()
    patched = text.replace('path = "auto"', f'path = "{output_dir}"', 1)
    assert patched != text, 'dummy config no longer carries the auto output path'
    config_path = output_dir.parent / 'config.toml'
    config_path.write_text(patched)
    runner = Proteus(config_path=config_path)
    cfg = runner.config
    cfg.interior_energetics.module = 'aragog'
    cfg.planet.temperature_mode = 'liquidus_super'
    cfg.interior_struct.module = 'zalmoxis'
    cfg.interior_struct.core_frac = 0.325
    cfg.interior_struct.core_frac_mode = 'mass'
    cfg.interior_struct.zalmoxis.equilibrate_init = False
    cfg.interior_struct.zalmoxis.update_interval = 0
    cfg.accretion.remelt = 'computed'
    cfg.params.stop.solid.enabled = False
    cfg.params.stop.time.minimum = 0.0
    cfg.params.stop.iters.minimum = 1
    cfg.params.stop.iters.maximum = 4
    cfg.params.out.plot_mod = None
    cfg.params.out.archive_mod = 'none'
    # Fetch the lookup tables here; the run itself starts offline.
    cfg.params.offline = False
    try:
        download_sufficient_data(cfg)
    finally:
        cfg.params.offline = True
    runner.start(resume=False, offline=True)
    return runner


def _impact(row, f_melt):
    """An impactor of ``GROWTH`` Earth masses that melts the share ``f_melt`` of the mantle."""
    m_target, m_impactor = float(row['M_planet']), GROWTH * M_earth
    return ImpactEvent(
        time=float(row['Time']),
        M_target_before=m_target,
        M_impactor=m_impactor,
        M_merged_after=m_target + m_impactor,
        v_impact=1.2e4,
        v_esc=1.1e4,
        impact_parameter=0.5,
        R_target_before=float(row['R_int']),
        R_impactor=3.2e6,
        rho_target=5500.0,
        rho_impactor=5000.0,
        a_before=7.5e10,
        a_after=7.5e10,
        e_before=0.05,
        e_after=0.05,
        id_target=1,
        id_impactor=2,
        f_melt=f_melt,
    )


def _middle_shares(mass):
    """Share of the mantle mass [1] below the middle of each cell, from the cell masses [kg]."""
    return (np.cumsum(mass) - 0.5 * mass) / np.sum(mass)


def _reference(config, row, interior_o, middle, S):
    """Mass-grid structure of the planet of ``row`` whose mantle has the entropy ``S`` at the
    mass shares ``middle``."""
    from zalmoxis.mixing import calculate_mixed_density_batch, parse_layer_components

    struct = config.interior_struct.zalmoxis
    materials = zal.load_zalmoxis_material_dictionaries()
    curves = zal.load_zalmoxis_solidus_liquidus_functions(struct.mantle_eos, config)
    cache = {}

    def density(eos):
        mix = parse_layer_components(eos)
        factors = {name: struct.mushy_zone_factor for name in mix.components}
        return lambda P, T: calculate_mixed_density_batch(
            P, T, mix, materials, *curves, cache, mushy_zone_factors=factors
        )

    P_core, T_core = _structure_core_table(config, interior_o, row)
    table = interior_o.aragog_solver.entropy_eos
    return mass_grid_structure(
        m_core=float(row['M_core']),
        m_mantle=float(row['M_int']) - float(row['M_core']),
        surface_pressure=1.0e5 * float(row['P_surf']),
        core_density=density(struct.core_eos),
        mantle_density=density(struct.mantle_eos),
        core_temperature=lambda P: np.interp(P, P_core, T_core),
        mantle_temperature=lambda share, P: np.asarray(
            table.temperature(P, np.interp(share, middle, S)), dtype=float
        ).ravel(),
    )


@pytest.fixture(scope='module')
def impacts(tmp_path_factory):
    """Apply the 3 impacts; return for each the row, the stored profiles and the references."""
    runner = _molten_runner(tmp_path_factory.mktemp('impact_structure') / 'run')
    interior_o, solver = runner.interior_o, runner.interior_o.aragog_solver
    # Cool the mantle to one entropy: the solver then takes its state from _last_entropy
    solver._solution = None
    interior_o._last_entropy = np.full(solver._r_stag_flat.size, S_COOLED)
    # The solver takes no step here, so its cells keep the mass shares they have now
    middle = _middle_shares(np.asarray(interior_o.mass))
    results = []
    for f_melt in F_MELT:
        apply_impact(runner, _impact(runner.hf_row, f_melt))
        row = dict(runner.hf_row)
        S = np.asarray(interior_o._last_entropy, dtype=float).copy()
        molten = np.full(S.size, S.max())
        results.append(
            {
                'f': f_melt,
                'row': row,
                'radius': np.asarray(interior_o.radius).copy(),
                'middle': _middle_shares(np.asarray(interior_o.mass)),
                'mass': np.asarray(interior_o.mass).copy(),
                'pres': np.asarray(interior_o.pres).copy(),
                'temp': np.asarray(interior_o.temp).copy(),
                'T_base': [
                    float(solver.entropy_eos.temperature(P, S[0]))
                    for P in (row['P_cmb'], interior_o.pres[0])
                ],
                'reference': _reference(runner.config, row, interior_o, middle, S),
                'molten': _reference(runner.config, row, interior_o, middle, molten),
            }
        )
    return results


def _drawn(impacts):
    """Values of the plot: radius offsets [%] of each impact, and the mantle temperature [K] and
    pressure [GPa] after the first one."""
    drawn = {
        f'offset_{key}': [
            100 * (c[key]['R_int'] / c['reference']['R_int'] - 1) for c in impacts
        ]
        for key in ('row', 'molten')
    }
    case, share = impacts[0], np.linspace(0, 1, 81)
    for key in ('reference', 'molten'):
        for name, unit in (('T', 1.0), ('P', 1e9)):
            values = np.interp(share, case[key]['share'], case[key][name])
            drawn[f'{name}_{key}'] = (values / unit).tolist()
    drawn |= {'T_cells': case['temp'].tolist(), 'P_cells': (case['pres'] / 1e9).tolist()}
    return {key: [round(float(v), 4) for v in values] for key, values in drawn.items()}


def _figure(drawn):
    """Radius against the reference for each impact; temperature profile of the first one."""
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(8, 4), layout='constrained')
    labels = [f'{f:g}' for f in F_MELT]
    band = left.axhspan(-0.1, 0.1, alpha=0.3)
    (code,) = left.plot(labels, drawn['offset_row'], 'o', color='C0')
    (molten,) = left.plot(labels, drawn['offset_molten'], 's--', color='C1', mfc='none')
    curves = {}
    for key, style in (('reference', {'color': 'C2'}), ('molten', {'color': 'C1', 'ls': '--'})):
        (curves[key],) = right.plot(drawn[f'T_{key}'], drawn[f'P_{key}'], **style)
    right.plot(drawn['T_cells'][::2], drawn['P_cells'][::2], 'o', ms=3, color='C0')
    right.invert_yaxis()
    left.set(xlabel='Melted share of the mantle', ylabel='Radius offset (%)')
    right.set(xlabel='Temperature (K)', ylabel='Pressure (GPa)')
    fig.legend(
        [code, curves['reference'], molten, band],
        ['PROTEUS', 'Reference', 'Molten mantle', 'Tolerance'],
        loc='outside upper center',
        ncols=4,
        frameon=False,
    )
    return fig


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_structure_after_an_impact_is_that_of_the_remelted_mantle(
    impacts, validation_plot, request
):
    """R_int and R_core within 0.1 % and P_cmb within 1 % of the independent solution on the
    re-melted entropy, for melted shares of 0.1, 0.3 and 1. The interior profiles agree with it
    within 1 % of P_cmb in pressure and 0.5 % in temperature (mean over the mass). A fully molten
    mantle, which the impact solve starts from, misses R_int by more than 0.4 % at 0.1 and 0.3."""
    for case in impacts:
        row, ref = case['row'], case['reference']
        assert row['R_int'] == pytest.approx(ref['R_int'], rel=1e-3)
        assert row['R_core'] == pytest.approx(ref['R_core'], rel=1e-3)
        assert row['P_cmb'] == pytest.approx(ref['P_cmb'], rel=1e-2)
        base = row['T_cmb_node'], row['T_cmb']
        assert base == pytest.approx(case['T_base'], rel=1e-3)
        assert np.max(case['radius']) == pytest.approx(row['R_int'], rel=1e-9)
        assert row['M_mantle'] == pytest.approx(row['M_int'] - row['M_core'], rel=1e-12)
        P, T = (np.interp(case['middle'], ref['share'], ref[key]) for key in ('P', 'T'))
        np.testing.assert_allclose(case['pres'], P, rtol=0.0, atol=1e-2 * ref['P_cmb'])
        T_miss = np.average(np.abs(case['temp'] / T - 1.0), weights=case['mass'])
        assert T_miss < 5e-3
        assert row['struct_ref_time'] == row['Time']
        if case['f'] < 1.0:
            assert case['molten']['R_int'] / row['R_int'] - 1.0 > 4e-3
    # Only without a mush, where the entropy tables give a density 0.4 % below that of the structure
    assert np.sum(case['mass']) == pytest.approx(row['M_mantle'], rel=2e-3)

    # Compare before a plot refresh can replace the reference.
    drawn = _drawn(impacts)
    stored = json.loads(STORE.read_text())
    assert stored.keys() == drawn.keys()
    for key, values in drawn.items():
        atol = 0.01 if key.startswith('offset') else 1e-3 * max(stored[key])
        np.testing.assert_allclose(values, stored[key], rtol=0.0, atol=atol, err_msg=key)
    if request.config.getoption('validation_plots') is not None:
        body = ',\n'.join(f'{json.dumps(k)}: {json.dumps(v)}' for k, v in drawn.items())
        STORE.write_text('{\n' + body + '\n}\n')
        stored = drawn
    validation_plot(lambda: _figure(stored), 'accretion_impact_structure')


@pytest.mark.parametrize('refresh', [False, True])
def test_bad_radius_offset_preserves_the_reference(
    impacts, tmp_path, monkeypatch, request, refresh
):
    """Reject a radius offset error of 0.1 percentage points before any reference update."""
    path = tmp_path / STORE.name
    values = _drawn(impacts)
    offset = values['offset_row'][0]
    values['offset_row'][0] = offset + 0.1
    original = json.dumps(values)
    path.write_text(original)
    monkeypatch.setattr(request.module, 'STORE', path)
    monkeypatch.setattr(
        request.config.option, 'validation_plots', tmp_path if refresh else None
    )
    with pytest.raises(AssertionError, match='offset_row'):
        test_the_structure_after_an_impact_is_that_of_the_remelted_mantle(
            impacts, lambda *_: None, request
        )
    assert path.read_text() == original

    values['offset_row'][0] = offset + 0.005
    path.write_text(json.dumps(values))
    test_the_structure_after_an_impact_is_that_of_the_remelted_mantle(
        impacts, lambda *_: None, request
    )
    assert json.loads(path.read_text()) == (_drawn(impacts) if refresh else values)
