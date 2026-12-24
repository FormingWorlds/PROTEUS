"""Check the pressure and element budgets in ``proteus.outgas.calliope`` at low melt fraction."""

from __future__ import annotations

import pytest

pytest.importorskip('calliope')

from proteus.outgas.calliope import calc_surface_pressures
from tests.outgas._calliope_helpers import (
    _cold_start_config,
    _surface_pressure_hf_row,
    _without_root_search,
)

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'root_search, expected_limits',
    [(True, [1000]), (False, [1000, 10000])],
    ids=['root_search', 'random_starts'],
)
def test_extended_search_at_low_melt_fraction(
    root_search, expected_limits, monkeypatch, tmp_path
):
    """Solve a 728.757 K state at IW+2 from the preceding partial pressures.

    The solve from these pressures does not converge. The root search of CALLIOPE
    then gives the root within the first limit. With that search off, the random starts of
    seed 42 first converge near guess 2156, so only the search with 10 times
    the limit reaches the same root. The state lies below the range of the
    fits: only numerical convergence and mass closure are tested.
    """
    import proteus.outgas.calliope as wrapper
    from proteus.utils.constants import noble_gases, vol_list

    cfg = _cold_start_config()
    cfg.outgas.T_floor = 700.0
    cfg.outgas.fO2_shift_IW = 2.0
    cfg.outgas.calliope.nguess = 1000
    cfg.outgas.calliope.nsolve = 3000
    cfg.outgas.calliope.p_guess_max = 1e6
    row = _surface_pressure_hf_row()
    row.update(
        Time=297576.27126065583,
        M_mantle=1.1293116392300264e25,
        M_int=1.7072501368116657e25,
        R_int=8485000.0,
        gravity=15.824,
        T_magma=728.757,
        Phi_global=0.117,
        P_surf=110083.92185157358,
        H2O_bar=85293.27547539085,
        CO2_bar=4.678466528377882e-5,
        O2_bar=2.6316507016138147e-24,
        H2_bar=21943.26832798519,
        CH4_bar=2393.4315074270035,
        CO_bar=7.0547497351929025e-6,
        N2_bar=1.0748703169200186e-6,
        NH3_bar=5.791971161982716,
        S2_bar=5.284719858892351e-10,
        SO2_bar=1.305447705685931e-10,
        H2S_bar=448.15451469360926,
        O_kg_total=7.133608033043676e23,
    )
    budgets = dict(
        H=1.1106416457334965e23,
        C=1.1106416457334965e22,
        N=5.553208228667482e21,
        S=5.553208228667482e21,
    )
    row.update({f'{e}_kg_total': m for e, m in budgets.items()})
    row.update({f'{e}_kg_total': 0.0 for e in noble_gases})
    preceding = {s: row[f'{s}_bar'] for s in vol_list}
    real, limits, guesses = wrapper.equilibrium_atmosphere, [], []

    def trace(*args, **kwargs):
        """Record the attempt limits and first pressures, and reject a fallback."""
        limits.append(kwargs['nguess'])
        guesses.append(dict(kwargs['p_guess'] or {}))
        result = real(*args, **kwargs)
        assert not result['fallback']
        return result

    monkeypatch.setattr(wrapper, 'equilibrium_atmosphere', trace)
    if not root_search:
        _without_root_search(monkeypatch)
    calc_surface_pressures({'output': str(tmp_path)}, cfg, row)
    assert limits == expected_limits
    assert guesses == [preceding] * len(limits)
    assert sum(row[f'{s}_bar'] for s in vol_list) == pytest.approx(row['P_surf'])
    assert sum(row[f'{s}_vmr'] for s in vol_list) == pytest.approx(1.0)
    budgets['O'] = row['O_kg_total']
    assert row['P_surf'] == pytest.approx(106384.31916, rel=cfg.outgas.solver_rtol)
    for element, mass in budgets.items():
        held = sum(row[f'{element}_kg_{part}'] for part in ('atm', 'liquid', 'solid'))
        assert held == pytest.approx(mass, rel=cfg.outgas.solver_rtol)
