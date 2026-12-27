"""Sulfur vapour S2 to S8 in AGNI against measurements, NASA CEA and separate thermodynamics.

Module under test: ``src/proteus/atmos_clim/agni.py`` with ``outgas.sulfur_vapour`` and the Julia
module ``AGNI.sulfur``. The reference side (``tests/helpers/_sulfur_reference.py``) shares no
function with AGNI or CALLIOPE.

Invariants asserted: the entropy of a rising gas is constant; the molecules of a cloud layer have
the vapour pressure of sulfur; the partial pressures of the true gas add up to the total.

Validation record: docs/Validation/atmos_clim/sulfur_vapour.md
See also docs/How-to/testing.md and docs/Explanations/test_framework.md
"""

from __future__ import annotations

import os

import numpy as np
import pytest
from helpers import PROTEUS_ROOT
from scipy.optimize import brentq

from proteus import Proteus
from proteus.atmos_clim.agni import activate_julia, init_agni_atmos
from proteus.utils.coupler import ZeroHelpfileRow
from tests.helpers._plot_layout import clear_layout
from tests.helpers._sulfur_reference import (
    ATM,
    DATA,
    R_GAS,
    cea_table,
    closed_gradient,
    entropy_gradient,
    molecules,
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.timeout(300),
    pytest.mark.skipif(
        os.environ.get('PROTEUS_CI_NIGHTLY', '0') != '1',
        reason='runs the compiled AGNI, in the nightly tier',
    ),
]

CP_OTHER = 35.0  # heat capacity of the other gases of the adiabat cases [J K-1 mol-1]


@pytest.fixture(scope='module')
def runner(tmp_path_factory):
    """PROTEUS with the grey-gas AGNI, sulfur vapour on, and Julia activated."""
    run = Proteus(config_path=PROTEUS_ROOT / 'input' / 'dummy.toml')
    cfg = run.config
    cfg.outgas.sulfur_vapour = True
    cfg.atmos_clim.module = 'agni'
    cfg.atmos_clim.p_top = 1e-2
    cfg.atmos_clim.num_levels = 40
    cfg.atmos_clim.agni.spectral_file = 'greygas'
    cfg.atmos_clim.agni.surf_material = 'greybody'
    cfg.atmos_clim.agni.chemistry = 'none'
    cfg.atmos_clim.agni.real_gas = False
    cfg.atmos_clim.agni.hydrograv_constg = True
    cfg.params.out.path = str(tmp_path_factory.mktemp('sulfur') / 'output')
    run.init_directories()
    activate_julia(run.directories, 0)
    return run


@pytest.fixture(scope='module')
def agni(runner):
    """The Julia module AGNI."""
    from juliacall import Main as jl

    return jl.AGNI


def _column(runner, vmr, temp, p_surf, *, sulfur=True, rain=False):
    """AGNI column at one temperature [K], made as PROTEUS makes it; ``p_surf`` in bar."""
    cfg = runner.config
    row = ZeroHelpfileRow()
    row |= {'T_surf': temp, 'T_magma': temp, 'P_surf': p_surf}
    row |= {'gravity': 9.81, 'R_int': 6.371e6, 'hill_radius': 1.5e9, 'axial_period': 1e9}
    row |= {f'{gas}_vmr': x for gas, x in vmr.items()}
    cfg.outgas.sulfur_vapour = sulfur
    cfg.atmos_clim.agni.rainout = rain
    cfg.atmos_clim.agni.oceans = rain
    atmos = init_agni_atmos(runner.directories, cfg, row, '')
    atmos.tmp[:] = temp
    atmos.tmpl[:] = temp
    return atmos


def _saturation_pressure(agni, temp):
    """Measured vapour pressure of sulfur [Pa]: that of AGNI without the fugacity coefficient."""
    sulfur = agni.sulfur
    coefficient = sulfur._fugacity_coeff(temp, sulfur._psat_liquid(temp))
    return sulfur.sulfur_saturation(temp)[1] / coefficient


@pytest.mark.physics_invariant
def test_agni_and_calliope_hold_the_same_constants(agni):
    """The tables of Rau et al. (1973) and the equilibrium constants agree in both languages."""
    import calliope.sulfur as cal

    sulfur = agni.sulfur
    julia = np.array([getattr(sulfur, f'RAU_{key}') for key in 'ABCHS'])
    assert julia.shape == (5, 7)
    np.testing.assert_allclose(julia, cal._RAU.T, rtol=1e-14)
    for temp in (400.0, 717.8, 900.0, 1500.0, 3000.0):
        ln_k = np.array(sulfur._thermo(temp)[2])[1:] + (cal.HALF_ATOMS - 1) * np.log(1e5)
        np.testing.assert_allclose(ln_k, cal.ln_constants(temp), rtol=1e-10, atol=1e-10)
        # atm in place of bar moves ln K by at least 0.007
        assert np.min(np.abs(ln_k - (cal.HALF_ATOMS - 1) * np.log(ATM / 1e5))) > 1e-3


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_boiling_point_of_sulfur(runner, agni, validation_plot):
    """The vapour pressure is 1 atm at 717.824 K, within 1 K; the curve of S2 alone gives 883 K.

    The rain of AGNI has ideal molecules, so its limit is this pressure times the fugacity
    coefficient of the vapour, 0.98 here. The limit reaches 1 atm 1.2 K above the boiling point.
    """
    boiling = 717.824
    found = brentq(lambda t: _saturation_pressure(agni, t) / ATM - 1.0, 600.0, 900.0)
    limit = brentq(lambda t: agni.sulfur.sulfur_saturation(t)[1] / ATM - 1.0, 600.0, 900.0)
    assert 1.0 < limit - boiling < 1.5
    s2 = _column(runner, {'S2': 0.3, 'N2': 0.7}, 900.0, 1.0).gas_dat['S2']
    s2_only = brentq(lambda t: agni.species.get_Psat(s2, t) / ATM - 1.0, 600.0, 1100.0)
    assert found == pytest.approx(boiling, abs=1.0)
    assert s2_only > boiling + 100.0

    def figure():
        import matplotlib.pyplot as plt

        t = np.linspace(550.0, 1100.0, 56)
        fig, ax = plt.subplots(layout='constrained')
        ax.plot(t, [_saturation_pressure(agni, v) / 1e5 for v in t], label='Vapour of S2 to S8')
        ax.plot(t, [agni.species.get_Psat(s2, v) / 1e5 for v in t], '--', label='S2 alone')
        ax.plot(
            [boiling], [ATM / 1e5], 'o', zorder=3, label='Boiling point, 717.824 K at 1 atm'
        )
        ax.set(yscale='log', xlabel='Temperature [K]', ylabel='Pressure over the liquid [bar]')
        ax.minorticks_off()
        ax.legend(loc='lower right')
        return clear_layout(fig)

    validation_plot(figure, 'atmos_clim_sulfur_boiling_point')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_molecules_over_liquid_sulfur(agni, validation_plot):
    """The pressures of S6, S7 and S8 over the liquid agree with Detry et al. (1967) to 10 %."""
    table = np.loadtxt(DATA / 'detry1967_table1.csv', delimiter=',', comments='#', skiprows=3)
    temps, measured = table[:, 0] + 273.15, table[:, 1:] * ATM
    sulfur, half = agni.sulfur, np.array([3.0, 3.5, 4.0])

    def pressures(temp):
        a, b = sulfur.sulfur_saturation(temp)
        p_s2 = sulfur.sulfur_split(temp, b, 1.0)[1] * a
        return np.exp(np.array(sulfur._thermo(temp)[2])[4:] + half * np.log(p_s2))

    ratio = np.array([pressures(t) for t in temps]) / measured
    assert ratio.shape == (5, 3)
    np.testing.assert_allclose(ratio, 1.0, rtol=0.10)

    def figure():
        import matplotlib.pyplot as plt

        t = np.linspace(460.0, 690.0, 47)
        curves = np.array([pressures(v) for v in t]) / 1e5
        fig, (ax, low) = plt.subplots(
            2, 1, sharex=True, height_ratios=(3, 2), layout='constrained'
        )
        for i, (name, mark) in enumerate(zip(('S6', 'S7', 'S8'), 'os^')):
            (line,) = ax.plot(t, curves[:, i], label=f'{name}, AGNI')
            ax.plot(
                temps,
                measured[:, i] / 1e5,
                mark,
                color=line.get_color(),
                label=f'{name}, measured',
            )
            low.plot(temps, 100 * (ratio[:, i] - 1), mark, color=line.get_color())
        for limit in (-10, 10):
            low.axhline(limit, ls=':', color='gray')
        ax.set(yscale='log', ylabel='Pressure [bar]')
        low.set(xlabel='Temperature [K]', ylabel='Difference [%]', ylim=(-13, 13))
        ax.minorticks_off()
        fig.legend(loc='outside right center')
        return clear_layout(fig)

    validation_plot(figure, 'atmos_clim_sulfur_over_liquid')


def _agni_gradient(agni, temp, p, x, cp_other=CP_OTHER):
    """R n delta / C from the split of AGNI."""
    n, _, delta, heat = agni.sulfur.sulfur_split(temp, p, x)
    return R_GAS * n * delta / ((1 - x) * cp_other + heat)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_adiabat_of_reacting_sulfur_vapour(agni, validation_plot):
    """The adiabat of AGNI keeps the entropy to 1e-4, and its formula gives NASA CEA to 0.5 %.

    The formula with the data of CEA comes from the separate code: AGNI holds other constants.
    Without the reaction, or without the change of the number of molecules, the gradient at
    900 K and 2 bar is 0.23 or 0.02 in place of 0.068.
    """
    states = np.loadtxt(DATA / 'nasa_cea_states.csv', delimiter=',', comments='#', skiprows=4)
    assert len(states) == 8
    entropy, formula = [], []
    for temp, p_bar, x, *_ in states:
        p = 1e5 * p_bar
        entropy.append(
            _agni_gradient(agni, temp, p, x) / entropy_gradient(temp, p, x, CP_OTHER)
        )
        formula.append(closed_gradient(temp, p, x, 2.5 * R_GAS, cea_table))
    np.testing.assert_allclose(entropy, 1.0, rtol=1e-4)
    np.testing.assert_allclose(formula, states[:, 5], rtol=5e-3)

    x, p = 0.58, 2e5
    n, _, delta, heat = agni.sulfur.sulfur_split(900.0, p, x)
    no_delta = R_GAS * n / ((1 - x) * CP_OTHER + heat)
    s2_only = R_GAS / ((1 - x) * CP_OTHER + x * agni.sulfur._thermo(900.0)[0][0])
    right = _agni_gradient(agni, 900.0, p, x)
    assert right == pytest.approx(0.0683, abs=5e-4)
    assert no_delta < 0.4 * right and s2_only > 3.0 * right

    def figure():
        import matplotlib.pyplot as plt

        t = np.linspace(600.0, 1700.0, 45)
        marks = np.linspace(600.0, 1700.0, 12)
        fig, (ax, cea) = plt.subplots(1, 2, figsize=(11, 5), layout='constrained')
        ax.plot(t, [_agni_gradient(agni, v, p, x) for v in t], label='AGNI')
        ax.plot(
            marks,
            [entropy_gradient(v, p, x, CP_OTHER) for v in marks],
            'o',
            label='Constant entropy',
        )
        ax.axhline(s2_only, ls='--', color='gray', label='S2 alone')
        ax.set(xlabel='Temperature [K]', ylabel='d ln T / d ln P', ylim=(0, 0.3))
        cea.plot((0.05, 0.4), (0.05, 0.4), color='gray', label='Equal')
        cea.plot(states[:, 5], formula, 's', label='8 states')
        cea.set(xlabel='NASA CEA', ylabel='R n δ / C with the data of CEA')
        for a in (ax, cea):
            a.legend()
        return clear_layout(fig)

    validation_plot(figure, 'atmos_clim_sulfur_adiabat')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_split_agrees_with_fastchem(agni, validation_plot):
    """The solver of AGNI gives the molecules of FastChem on 50 levels, both with JANAF constants.

    The constants of Rau et al. (1973), which AGNI uses in a run, differ by more than the limit.
    """
    states = np.loadtxt(DATA / 'fastchem_states.csv', delimiter=',', comments='#', skiprows=4)
    fits = np.loadtxt(DATA / 'fastchem_ln_k.csv', delimiter=',', comments='#', skiprows=3)
    assert states.shape == (50, 12) and fits.shape == (7, 6)
    half = np.arange(2, 9) / 2

    def split(p, temp, x, ln_k):
        w = 1 + half * (1 - x) / x
        p_k = np.array(agni.sulfur._solve_pressures(tuple(ln_k), tuple(w), p))
        atoms = np.sum(half * p_k)
        return np.append(p * x / atoms, half * p_k / atoms)

    janaf, rau = [], []
    for p_bar, temp, x, *_ in states:
        fit = fits[:, 1:] @ np.array([1 / temp, np.log(temp), 1.0, temp, temp**2])
        ln_k = fit - half * fit[0] + (1 - half) * np.log(1e5)
        janaf.append(split(1e5 * p_bar, temp, x, ln_k))
        rau.append(split(1e5 * p_bar, temp, x, agni.sulfur._thermo(temp)[2]))
    janaf, rau = np.array(janaf), np.array(rau)
    np.testing.assert_allclose(janaf[:, 0], states[:, 3], rtol=0.01)
    np.testing.assert_allclose(janaf[:, 1:], states[:, 5:], atol=0.01, rtol=0)
    np.testing.assert_allclose(np.sum(janaf[:, 1:], axis=1), 1.0, rtol=1e-12)
    assert np.max(np.abs(rau[:, 1] - states[:, 5])) > 0.05

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(layout='constrained')
        for i, k in enumerate((2, 4, 6, 8)):
            ax.plot(janaf[:, k - 1], states[:, 0], color=f'C{i}', label=f'S{k}, AGNI')
            ax.plot(states[::3, k + 3], states[::3, 0], 'o', ms=5, color=f'C{i}')
        ax.plot([], [], 'o', ms=5, color='gray', label='FastChem')
        ax.set(yscale='log', xlabel='Share of the sulfur atoms', ylabel='Pressure [bar]')
        ax.invert_yaxis()
        ax.minorticks_off()
        fig.legend(loc='outside right center')
        return clear_layout(fig)

    validation_plot(figure, 'atmos_clim_sulfur_fastchem')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_sulfur_that_stays_in_a_cloud_layer(runner, agni, validation_plot):
    """After the rain, the molecules of sulfur have the vapour pressure, aloft and at the ground.

    A limit from the S2 pressure alone would leave 0.0007 of the gas at 600 K and 1 bar, and the
    ratio of the 2 pressures without the other gases 0.45, in place of 0.341.
    """
    sulfur = agni.sulfur
    states = [(450.0, 1e4), (600.0, 1e5), (717.8, 5e5), (900.0, 3e6), (1200.0, 2e7)]
    left = []
    for temp, p in states:
        x, limit = sulfur.sulfur_max_vmr(temp, p), sulfur.sulfur_saturation(temp)[1]
        p_k, n = molecules(temp, p, x)
        left.append(x)
        assert np.sum(p_k) == pytest.approx(limit, rel=1e-6)
        assert (1 - x) * p / n + limit == pytest.approx(p, rel=1e-6)
    assert left[1] == pytest.approx(0.341, abs=5e-4)

    # the ground: the other gases keep their pressure and sulfur falls to saturation
    temp, x, p = 900.0, 0.4, 1e7
    atmos = _column(runner, {'S2': x, 'N2': 1 - x}, temp, p / 1e5, rain=True)
    others = (1 - x) * p / molecules(temp, p, x)[1]
    limit = sulfur.sulfur_saturation(temp)[1]
    agni.atmosphere.calc_layer_props_b(atmos)
    assert bool(agni.chemistry._sat_surf_b(atmos))
    assert float(atmos.p_boa) == pytest.approx(others + limit, rel=1e-6)
    x_ground = float(np.array(atmos.gas_vmr['S2'])[-1])
    assert np.sum(molecules(temp, float(atmos.p_boa), x_ground)[0]) == pytest.approx(
        limit, rel=1e-6
    )

    def figure():
        import matplotlib.pyplot as plt

        t = np.linspace(420.0, 1240.0, 83)
        fig, ax = plt.subplots(layout='constrained')
        for i, (temp, p) in enumerate(states):
            ax.plot(
                t,
                [sulfur.sulfur_max_vmr(v, p) for v in t],
                color=f'C{i}',
                label=f'{p / 1e5:g} bar',
            )
            ax.plot([temp], [_count_limit(sulfur, temp, p)], 'o', color=f'C{i}')
        ax.plot([], [], 'o', color='gray', label='Separate count')
        ax.set(yscale='log', ylim=(1e-4, 1.5), xlabel='Temperature [K]')
        ax.set_ylabel('Largest share of sulfur')
        ax.minorticks_off()
        fig.legend(loc='outside right center')
        return clear_layout(fig)

    validation_plot(figure, 'atmos_clim_sulfur_cloud')


def _count_limit(sulfur, temp, p):
    """Share x of the model gas whose molecules, counted separately, have the vapour pressure."""
    limit = sulfur.sulfur_saturation(temp)[1]
    return brentq(lambda x: np.sum(molecules(temp, p, x)[0]) / limit - 1, 1e-8, 1.0)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_water_condenses_at_its_true_pressure_in_sulfur_gas(runner, agni, validation_plot):
    """In a gas of 30 % S2 and 70 % water, the rain leaves water at its saturation pressure.

    The true pressure of water is x P / n. With x P, the dew point is several K too cold.
    """
    from juliacall import Main as jl
    from juliacall import convert

    water, found = _column(runner, {'H2O': 0.7, 'S2': 0.3}, 400.0, 1.0).gas_dat['H2O'], []
    for temp in (350.0, 380.0, 420.0):
        p = 1.38 * agni.species.get_Psat(water, temp)
        atmos = _column(runner, {'S2': 0.3, 'H2O': 0.7}, temp, p / 1e5, rain=True)
        atmos.condensates = convert(jl.Array[jl.String, 1], ['H2O'])
        level = np.array(atmos.p)
        atmos.tmp[:] = temp * (level / p) ** 0.1  # above 200 K, the lowest T of the constants
        agni.chemistry.calc_composition_b(atmos, False, False, True)
        for i in (0, 20, 39):
            t_i, x = float(atmos.tmp[i]), float(np.array(atmos.gas_vmr['H2O'])[i])
            n = molecules(t_i, level[i], 1 - x)[1]
            found.append((t_i, x * level[i], n, agni.species.get_Psat(water, t_i)))
    t, model, n, saturation = np.array(found).T
    np.testing.assert_allclose(model / n, saturation, rtol=1e-6)
    assert np.max(n) < 0.85

    def figure():
        import matplotlib.pyplot as plt

        curve = np.linspace(min(t), max(t), 40)
        fig, ax = plt.subplots(layout='constrained')
        ax.plot(
            curve, [agni.species.get_Psat(water, v) / 1e5 for v in curve], label='Saturation'
        )
        ax.plot(t, model / n / 1e5, 'o', label='$x P / n$, true pressure')
        ax.plot(t, model / 1e5, 'x', label='$x P$, all sulfur as S2')
        ax.set(yscale='log', xlabel='Temperature [K]', ylabel='Pressure of water [bar]')
        ax.minorticks_off()
        ax.legend()
        return clear_layout(fig)

    validation_plot(figure, 'atmos_clim_sulfur_water')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_height_of_a_column_follows_the_number_of_molecules(runner, agni, validation_plot):
    """A column of 900 K is as thick as the sum of n R T dP / (mu g P), to 1e-6."""
    temp, x = 900.0, 0.58
    vmr = {'S2': x, 'N2': 1 - x}
    heights = {}
    for on in (True, False):
        atmos = _column(runner, vmr, temp, 100.0, sulfur=on)
        assert bool(agni.atmosphere.calc_layer_props_b(atmos))
        heights[on] = np.array(atmos.rl) - float(atmos.rp)
    edges, p = np.array(atmos.pl), np.array(atmos.p)
    mu = float(np.array(atmos.layer_μ)[0])
    n = np.array([molecules(temp, v, x)[1] for v in p])
    layers = n * R_GAS * temp * np.diff(edges) / (mu * float(atmos.grav_surf) * p)
    counted = np.append(np.cumsum(layers[::-1])[::-1], 0.0)
    assert heights[True][0] == pytest.approx(counted[0], rel=1e-6)
    np.testing.assert_allclose(heights[True][:-1], counted[:-1], rtol=1e-6)
    assert heights[False][0] > 1.15 * heights[True][0]

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(layout='constrained')
        ax.plot(heights[True] / 1e3, edges / 1e5, label='AGNI, S2 to S8')
        ax.plot(heights[False] / 1e3, edges / 1e5, '--', label='AGNI, S2 alone')
        ax.plot(counted[::4] / 1e3, edges[::4] / 1e5, 'o', ms=4, label='Separate count')
        ax.set(yscale='log', xlabel='Height [km]', ylabel='Pressure [bar]')
        ax.invert_yaxis()
        ax.minorticks_off()
        ax.legend()
        return clear_layout(fig)

    validation_plot(figure, 'atmos_clim_sulfur_height')
