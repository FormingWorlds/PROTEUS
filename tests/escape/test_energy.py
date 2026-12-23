"""Unit tests for ``proteus.escape.energy``, the power a fast gas loss needs over the power at hand.

Invariants checked: the ratio equals the closed form for a constant heat
capacity; it is linear in the escape rate, falls with the surface temperature,
and lies between 0 and the value of the lift alone; the branches with an energy
limit of their own, and a step without escape, record 0.
"""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import numpy as np
import pytest
from helpers import PROTEUS_ROOT
from scipy.constants import G, R

from proteus.config._escape import Escape, Zephyrus
from proteus.escape.dispatcher import REGIME_CODES, run_dispatcher
from proteus.escape.energy import energy_ratio, gas_heat, warn_energy_ratio
from proteus.utils.constants import gas_list

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

STEPS = json.loads(
    (PROTEUS_ROOT / 'tests' / 'data' / 'escape' / 'energy_ratio_steps.json').read_text()
)
M_H2 = 2.016e-3  # kg mol-1


def _dispatch(name, vmr=None, cp='stored', **row):
    """Run the dispatcher on a stored first loss step and return its helpfile row."""
    case = STEPS[name]
    hf_row = {f'{g}_vmr': 0.0 for g in gas_list} | case['row'] | row
    column = {k: np.array(case['column'][k]) for k in ('p', 'r', 'T', 'cp')}
    column['vmr'] = {g: np.array(x) for g, x in (vmr or case['column']['vmr']).items()}
    if cp is None:
        del column['cp']
    elif cp != 'stored':
        column['cp'] = np.full(column['p'].size, cp)
    # AGNI stores its levels from the top; escape reads them from the base.
    order = slice(None, None, -1)
    column = {k: v[order] for k, v in column.items() if k != 'vmr'} | {
        'vmr': {g: x[order] for g, x in column['vmr'].items()}
    }
    config = SimpleNamespace(
        escape=Escape(module='zephyrus', zephyrus=Zephyrus()),
        star=SimpleNamespace(mass=case['star_mass']),
        atmos_clim=SimpleNamespace(module='agni', p_top=1e-10),
    )
    atmos_o = SimpleNamespace(escape_profile=column, escape_profile_current=True)
    run_dispatcher(config, hf_row, atmos_o=atmos_o, dt=1.0)
    return hf_row


def _closed_form(row, T_out, mu, heat):
    """Ratio of a steady stream that gives off ``heat`` [J kg-1], from ``scipy`` constants."""
    M, R_int, r_h = row['M_planet'], row['R_int'], row['hill_radius']
    tide = 0.5 * (R_int / r_h) ** 3
    lift = G * M / R_int * (1.0 + tide) - 1.5 * G * M / r_h
    need = lift + 0.5 * R * T_out / mu - heat
    supply = np.pi * r_h**2 * row['F_ins'] + 4.0 * np.pi * R_int**2 * row['F_int']
    return row['esc_rate_total'] * need / supply


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_constant_heat_capacity_gives_the_closed_form(validation_plot):
    """A hydrogen column with constant cp needs the power of the closed form.

    Physical scenario: the first loss step of a 0.76 Earth-mass planet whose
    hydrogen boils off at 2.6e14 kg/s, with cp = 9000 J/kg/K at every level and
    surface temperatures of 1500 to 4500 K. Reference: the first law of a steady
    stream, rate (lift + c_s^2 / 2 - cp (T_surf - T_wind)) over the power of
    the star on the Hill disc and of the interior. Discrimination: the lift
    alone misses by more than 15 percent, and the potential without the tide by
    more than 2 percent.
    """
    cp, T_surf = 9.0e3, np.linspace(1500.0, 4500.0, 7)
    vmr = {'H2': np.ones(len(STEPS['g8_7']['column']['p']))}
    ratio, exact, lift, no_tide = [], [], [], []
    for T in T_surf:
        row = _dispatch('g8_7', vmr=vmr, cp=cp, T_surf=T)
        assert row['esc_rate_branch'] == REGIME_CODES['boiloff']
        T_wind = row['T_eqm'] / 2**0.25
        exact.append(_closed_form(row, T_wind, M_H2, cp * (T - T_wind)))
        lift.append(_closed_form(row, T_wind, M_H2, 0.0))
        ratio.append(row['esc_energy_ratio'])
        extra = G * row['M_planet'] / row['hill_radius'] / 2.0
        no_tide.append(_closed_form(row, T_wind, M_H2, cp * (T - T_wind) - extra))
    np.testing.assert_allclose(ratio, exact, rtol=1e-4)
    assert np.all(np.diff(ratio) < 0.0)
    assert np.all(np.array(lift) / ratio > 1.15)
    assert np.all(np.array(no_tide) / ratio > 1.02)

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(T_surf, exact, '-', label='Closed form')
        ax.plot(T_surf, lift, '--', label='Lift alone, without the heat of the gas')
        ax.plot(T_surf, ratio, 'o', label='Dispatcher through PROTEUS')
        ax.set_xlabel(r'Surface temperature $T_\mathrm{surf}$ [K]')
        ax.set_ylabel('Power ratio [1]')
        ax.set_ylim(0.0, 1.35 * max(lift))
        legend = ax.legend(fontsize=8, loc='upper right')
        fig.tight_layout()
        fig.canvas.draw()
        top_line = ax.transData.transform((T_surf[0], max(lift)))[1]
        assert legend.get_window_extent().y0 > top_line, 'the legend covers a line'
        return fig

    validation_plot(figure, 'escape_energy_ratio')


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('name', 'branch', 'expected'),
    [('g8_7', 'boiloff', 2.4764), ('at_c11', 'roche_overflow', 2.9007)],
)
def test_stored_loss_steps_give_the_ratio_of_a_separate_evaluation(name, branch, expected):
    """The first loss step of 2 coupled runs, one for each branch without an energy limit.

    ``g8_7`` is a 0.76 Earth-mass planet that boils off, ``at_c11`` a 10 Earth-mass
    planet that loses its gas through the inner Lagrange point. The dispatcher
    gives the stored rate again. ``expected`` comes from an evaluation of the
    first law on the raw files that shares no code with PROTEUS.
    """
    row = _dispatch(name)
    assert row['esc_rate_branch'] == REGIME_CODES[branch]
    assert row['esc_rate_total'] == pytest.approx(
        STEPS[name]['row']['esc_rate_total'], rel=1e-3
    )
    assert row['esc_energy_ratio'] == pytest.approx(expected, rel=0.01)
    # A diatomic gas with 7/2 R gives off less heat than these hot columns do.
    assert _dispatch(name, cp=None)['esc_energy_ratio'] > 1.02 * row['esc_energy_ratio']


def test_a_branch_with_its_own_energy_limit_records_zero():
    """A cold, bound envelope escapes in an energy-limited or hydrostatic branch: no mark."""
    far = {'semimajorax': 1.5e12, 'hill_radius': 1.0e10, 'T_eqm': 150.0}
    row = _dispatch('g8_7', M_planet=5.972e25, esc_energy_ratio=7.0, **far)
    assert row['esc_rate_total'] > 0.0
    assert row['esc_rate_branch'] not in (
        REGIME_CODES['boiloff'],
        REGIME_CODES['roche_overflow'],
    )
    assert row['esc_energy_ratio'] == pytest.approx(0.0, abs=0.0)


@pytest.mark.physics_invariant
def test_gas_heat_integrates_the_heat_capacity_along_the_column():
    """cp rising linearly with T integrates to the difference of the squares.

    With cp = a T the heat is a (T_surf^2 - T_out^2) / 2 as long as the levels
    are linear in T. The outflow colder or warmer than the top level keeps the
    cp of the top level, and without cp the gas counts as diatomic.
    """
    T = np.linspace(3000.0, 1000.0, 41)
    kg = M_H2 / 6.02214076e23
    column = SimpleNamespace(T=T, mmw=np.full(41, kg))
    heat = gas_heat(column, 3000.0, 1000.0, cp=5.0 * T)
    assert heat == pytest.approx(2.5 * (3000.0**2 - 1000.0**2), rel=1e-12)
    below = gas_heat(column, 3000.0, 600.0, cp=5.0 * T)
    assert below - heat == pytest.approx(5.0 * 1000.0 * 400.0, rel=1e-12)
    skin = gas_heat(column, 3100.0, 1000.0, cp=5.0 * T)
    assert skin - heat == pytest.approx(5.0 * 3000.0 * 100.0, rel=1e-12)
    diatomic = gas_heat(column, 3000.0, 1000.0)
    assert diatomic == pytest.approx(3.5 * R / M_H2 * 2000.0, rel=1e-4)


def _state(mass, radius, rate, F_bol, F_int, T_out):
    """Dispatcher inputs and a boil-off result, reduced to what the ratio reads."""
    kg = M_H2 / 6.02214076e23
    profile = SimpleNamespace(T=np.linspace(2000.0, T_out, 5), mmw=np.full(5, kg))
    inputs = SimpleNamespace(M_p=mass, R_p=radius, F_bol=F_bol, F_int=F_int, profile=profile)
    wind = {'T_wind': T_out, 'c_s': np.sqrt(R * T_out / M_H2)}
    result = SimpleNamespace(rate_branch='boiloff', mdot=rate, diagnostics={'bolometric': wind})
    return inputs, result


@pytest.mark.physics_invariant
def test_the_ratio_is_bounded_and_linear_in_the_rate():
    """The ratio is finite, not negative, linear in the rate, and at most the lift alone.

    The Hill radius goes from half the planet radius, where nothing is left to
    lift, to 1e4 radii. Gas that gives off heat never needs more than gas with
    cp = 0, and a surface colder than the outflow never needs less.
    """
    pytest.importorskip('hypothesis')
    from hypothesis import given, settings
    from hypothesis import strategies as st

    @settings(max_examples=100, deadline=None)
    @given(
        mass=st.floats(1e23, 1e26),
        radius=st.floats(1e6, 2e7),
        hill=st.floats(0.5, 1e4),
        rate=st.floats(1e-3, 1e18),
        F_bol=st.floats(1e-10, 1e8),
        F_int=st.floats(1e-10, 1e7),
        T_out=st.floats(30.0, 3000.0),
        T_surf=st.floats(300.0, 6000.0),
        cp=st.floats(0.0, 2e4),
    )
    def check(mass, radius, hill, rate, F_bol, F_int, T_out, T_surf, cp):
        inputs, result = _state(mass, radius, rate, F_bol, F_int, T_out)

        def ratio_at(cp):
            return energy_ratio(inputs, result, hill * radius, T_surf, cp=np.full(5, cp))

        ratio, lift = ratio_at(cp), ratio_at(0.0)
        assert np.isfinite(ratio) and ratio >= 0.0 and lift > 0.0
        if T_surf >= T_out:
            assert ratio <= lift * (1.0 + 1e-12)
        else:
            assert ratio >= lift * (1.0 - 1e-12)
        result.mdot = 2.0 * rate
        assert ratio_at(cp) == pytest.approx(2.0 * ratio, rel=1e-9, abs=1e-12 * lift)
        result.mdot = 0.0
        assert ratio_at(cp) == pytest.approx(0.0, abs=0.0)

    check()


@pytest.mark.parametrize(('ratio', 'logged'), [(0.0, False), (1.0, False), (1.01, True)])
def test_a_ratio_above_one_is_warned(caplog, ratio, logged):
    """The warning names the ratio and the time, and comes only above 1."""
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.escape.energy'):
        assert warn_energy_ratio({'esc_energy_ratio': ratio, 'Time': 22.0}) is logged
    assert ('1.01 times the power' in caplog.text) is logged
    assert ('22' in caplog.text) is logged
