"""Validation of the atmodeller wrapper on real solves.

Module under test: ``proteus.outgas.atmodeller`` with atmodeller 2.1.1, the default
``outgas.atmodeller`` settings (default solubility laws, condensates on).

See ``docs/Validation/outgas/atmodeller.md``.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import attrs
import numpy as np
import pytest

pytest.importorskip('atmodeller')

from proteus.config._outgas import Atmodeller  # noqa: E402
from tests.outgas._atmodeller_fake import make_config, make_row  # noqa: E402

pytestmark = [pytest.mark.slow, pytest.mark.reference_pinned, pytest.mark.timeout(900)]

_T = (1000.0, 1500.0, 2000.0, 2500.0, 3000.0, 3500.0)  # graphite forms at 1000 K, IW-2
_SHIFT = (-2.0, 0.0, 2.0)
# Element budgets [kg]: H of about one Earth ocean; C, N and S of the order of the bulk silicate Earth.
_BUDGET = {'H': 1.6e20, 'C': 1.0e20, 'N': 4.0e18, 'S': 3.0e20}
_PLOT_FLOOR = 1e-12  # relative closure error drawn at this value when smaller (round-off)
_CLOSURE_RTOL = 1e-6  # the closure the wrapper requires on every solve of a run


def _default_config(shift):
    config = make_config(shift=shift)
    defaults = Atmodeller()
    for f in attrs.fields(Atmodeller):
        setattr(config.outgas.atmodeller, f.name, getattr(defaults, f.name))
    config.outgas.T_floor = _T[0]  # make_config sets 1200 K
    return config


@pytest.mark.physics_invariant
def test_element_budgets_close_across_temperature_and_redox(validation_plot):
    """Over 1000-3500 K and IW-2 to IW+2 every solve converges, and for H, C, N and S
    the gas, melt and condensed masses sum to the budget within relative 1e-6; in at least
    one state graphite holds more than half of the C budget.

    The sums use the helpfile columns the wrapper writes and the budgets of the input row,
    so a budget lost between the row and the solver constraints also fails.
    """
    from proteus.outgas.atmodeller import calc_surface_pressures_atmodeller

    err = {el: np.zeros((len(_SHIFT), len(_T))) for el in _BUDGET}
    cond_C = 0.0
    for i, shift in enumerate(_SHIFT):
        config = _default_config(shift)
        assert config.outgas.T_floor <= min(_T)  # else the wrapper clips T_magma up
        for j, T in enumerate(_T):
            row = make_row(T, **_BUDGET)
            calc_surface_pressures_atmodeller({'output': '/tmp'}, config, row)
            assert row['P_surf'] > 0.0
            for el, kg in _BUDGET.items():
                held = sum(row[f'{el}_kg_{r}'] for r in ('atm', 'liquid', 'condensed'))
                err[el][i, j] = abs(held - kg) / kg
            cond_C = max(cond_C, row['C_kg_condensed'] / _BUDGET['C'])
    worst = {el: float(e.max()) for el, e in err.items()}
    assert all(w < _CLOSURE_RTOL for w in worst.values()), worst
    assert cond_C > 0.5, cond_C

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        # round-off differs per platform, so the committed plot draws it at the floor
        plot_y = np.maximum(np.max([e.max(axis=0) for e in err.values()], axis=0), _PLOT_FLOOR)
        ax.semilogy(
            _T,
            plot_y,
            marker='o',
            ms=4,
            label=f'largest of H, C, N, S\n(at {_PLOT_FLOOR:.0e} if smaller)',
        )
        ax.axhline(_CLOSURE_RTOL, color='0.5', ls='--', lw=1, label='tolerance')
        ax.set_xlabel('Magma temperature [K]')
        ax.set_ylabel('Closure error')
        ax.set_ylim(1e-13, 1e-4)
        ax.minorticks_off()
        legend = ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5))
        fig.tight_layout()
        fig.canvas.draw()
        assert legend.get_window_extent().x0 > ax.get_window_extent().x1  # no text on a line
        return fig

    validation_plot(figure, 'outgas_atmodeller_element_closure')


_T_IW = (500.0, 1000.0, 2000.0, 4000.0, 8000.0, 8148.0, 8149.0, 10000.0, 12000.0)


@pytest.mark.physics_invariant
def test_o2_target_follows_the_buffer_rule_from_500_to_12000_k(validation_plot):
    """Every user_constant solve at 500-12000 K and IW-2 to IW+2 gets as its O2 activity
    the 1 bar Hirschmann IW plus the offset, within 1e-12 dex, and converges: atmodeller's
    own buffer below 1000 K, CALLIOPE's from 1000 K up. The wrapper then holds the solved
    O2 activity to the target within 1e-6 dex.

    atmodeller's own Hirschmann buffer equals CALLIOPE's at 1000-8148 K and differs from it
    by the amounts the docs give at 300-700 K and at 8149 and 12000 K.
    """
    import atmodeller.parameters as ap
    from atmodeller.thermodata._redox_buffers import IronWustiteBufferHirschmann
    from calliope.oxygen_fugacity import OxygenFugacity

    from proteus.outgas.atmodeller import calc_surface_pressures_atmodeller

    iw = OxygenFugacity('hirschmann')

    def own_at(T, shift):
        return float(IronWustiteBufferHirschmann(shift).log10_fugacity(T, 1.0))

    target = np.zeros((len(_SHIFT), len(_T_IW)))
    for i, shift in enumerate(_SHIFT):
        config = _default_config(shift)
        config.outgas.T_floor = _T_IW[0]
        for j, T in enumerate(_T_IW):
            row = make_row(T, H=_BUDGET['H'])
            spy = patch.object(ap, 'FixedActivityConstraint', wraps=ap.FixedActivityConstraint)
            with spy as k:
                calc_surface_pressures_atmodeller({'output': '/tmp'}, config, row)
            target[i, j] = np.log10(k.call_args_list[0].args[0])  # the wrapper's call
            want = own_at(T, shift) if T < 1000.0 else iw(T, shift)
            assert target[i, j] == pytest.approx(want, abs=1e-12)
            assert row['P_surf'] > 0.0
    own = IronWustiteBufferHirschmann()
    T_fine = np.linspace(500.0, 12000.0, 231)
    own_iw = np.array([float(own.log10_fugacity(T, 1.0)) for T in T_fine])
    calliope_iw = np.array([iw(T, 0.0) for T in T_fine])
    both = (T_fine >= 1000.0) & (T_fine <= 8148.0)
    np.testing.assert_allclose(own_iw[both], calliope_iw[both], rtol=0, atol=1e-12)
    ref = {300.0: -1.50, 500.0: -0.505, 700.0: -0.180, 8149.0: -42.44, 12000.0: -66.32}
    gap = {T: float(own.log10_fugacity(T, 1.0)) - iw(T, 0.0) for T in ref}
    assert gap == pytest.approx(ref, abs=0.005), gap  # the differences the docs give

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        ax.plot(T_fine, calliope_iw, label='CALLIOPE IW')
        ax.plot(T_fine, own_iw, '--', label='atmodeller IW')
        ax.plot(_T_IW, target[1], 'o', mfc='none', ms=6, label='passed target')
        ax.set_xlabel('Magma temperature [K]')
        ax.set_ylabel('log$_{10}$ fO$_2$ at IW [bar]')
        legend = ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5))
        fig.tight_layout()
        fig.canvas.draw()
        assert legend.get_window_extent().x0 > ax.get_window_extent().x1  # no text on a line
        return fig

    validation_plot(figure, 'outgas_atmodeller_iw_target')


# Bower et al. (2025, ApJ 995, 59), Table C1, p. 34: (T [K], delta IW, oceans of H, C/H by mass)
# -> {gas: (FactSage 8.2, the paper's atmodeller)} [bar]; entries printed as 0 are left out.
_TABLE_C1 = {
    (1400.0, -2.0, 3, 1.0): {
        'CO': (6.2, 6.2),
        'CO2': (0.2, 0.2),
        'H2': (176.0, 175.0),
        'H2O': (13.8, 13.8),
        'CH4': (38.0, 38.1),
    },
    (1400.0, 0.5, 3, 1.0): {
        'CO': (46.4, 46.6),
        'CO2': (30.9, 30.7),
        'H2': (237.0, 237.0),
        'H2O': (337.0, 337.0),
        'CH4': (28.7, 28.7),
    },
    (1400.0, 2.0, 1, 0.1): {
        'CO': (0.9, 0.9),
        'CO2': (3.3, 3.2),
        'H2': (27.4, 27.8),
        'H2O': (218.0, 218.0),
    },
    (1400.0, 4.0, 1, 5.0): {
        'CO': (10.21, 9.6),
        'CO2': (357.0, 358.0),
        'H2': (5.8, 5.4),
        'H2O': (432.0, 432.0),
    },
    (873.0, 0.0, 1, 1.0): {'H2': (59.0, 59.0), 'H2O': (18.3, 18.3), 'CH4': (19.5, 19.5)},
}
_TOL_1400 = 0.05  # dex: the FactSage O2 values minus the offset spread 0.057 dex at 1400 K
_TOL_873_H2O = 0.01  # dex: 3 printed digits round to at most 0.004 dex


@pytest.mark.physics_invariant
def test_partial_pressures_match_factsage_table_c1(validation_plot):
    """Ideal-gas C-H-O atmospheres of an Earth without melt match FactSage 8.2 (Bower et al.
    2025, Table C1): every printed species at 1400 K within 0.05 dex, H2O at 873 K within
    0.01 dex. O2 is not in the table and is not asserted.

    The 873 K row is under user_constant below 1000 K, where the wrapper passes atmodeller's
    own IW buffer, the buffer of the table note; CALLIOPE's buffer puts H2O 0.030 dex off.
    """
    from atmodeller.sci_utils import earth

    from proteus.outgas.atmodeller import calc_surface_pressures_atmodeller

    ocean = float(np.asarray(earth.oceans_to_hydrogen_mass(1)))
    dev = {}  # (case, gas) -> (log10 model / FactSage, log10 paper atmodeller / FactSage) [dex]
    for case, gases in _TABLE_C1.items():
        T, shift, oceans, c_to_h = case
        config = make_config(shift=shift, condensates=True)
        config.outgas.T_floor = 500.0
        config.outgas.atmodeller.solubility_H2O = None
        row = make_row(T, phi=0.0, H=oceans * ocean, C=c_to_h * oceans * ocean)
        M_int, cmf = float(earth.mass), float(earth.core_mass_fraction)
        row.update(M_int=M_int, M_core=cmf * M_int, R_int=float(earth.radius))
        calc_surface_pressures_atmodeller({'output': '/tmp'}, config, row)
        for gas, (factsage, paper) in gases.items():
            dev[case, gas] = (
                np.log10(row[f'{gas}_bar'] / factsage),
                np.log10(paper / factsage),
            )
    hot = {k: d for k, (d, _) in dev.items() if k[0][0] > 1000.0}
    assert len(hot) == 18 and all(abs(d) < _TOL_1400 for d in hot.values()), hot
    cold_h2o = dev[(873.0, 0.0, 1, 1.0), 'H2O'][0]
    assert abs(cold_h2o) < _TOL_873_H2O, cold_h2o

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        ax.axhspan(
            -_TOL_1400, _TOL_1400, color='0.5', alpha=0.15, lw=0, label='tolerance at 1400 K'
        )
        for hot, marker, label in ((True, 'o', '1400 K'), (False, 'D', '873 K')):
            keys = [k for k in dev if (k[0][0] > 1000.0) == hot]
            p_ref = [_TABLE_C1[case][gas][0] for case, gas in keys]
            ax.semilogx(p_ref, [dev[k][0] for k in keys], marker, ms=5, ls='', label=label)
        ax.set_xlabel('FactSage partial pressure [bar]')
        ax.set_ylabel('Offset from\nFactSage [dex]')
        ax.set_ylim(-0.1, 0.1)
        ax.minorticks_off()
        legend = ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5))
        fig.tight_layout()
        fig.canvas.draw()
        assert legend.get_window_extent().x0 > ax.get_window_extent().x1  # no text on a line
        assert ax.yaxis.label.get_window_extent().y1 <= fig.bbox.y1  # label not clipped
        return fig

    validation_plot(figure, 'outgas_atmodeller_factsage_table_c1')


_H_WEIGHT = (1.6e20, 1.0e22, 5.0e22)  # H budgets [kg]: one Earth ocean to a 16 kbar atmosphere
_PHI_WEIGHT = (1.0, 0.4)
_WEIGHT_RTOL = 1e-9
_WEIGHT_FLOOR = 1e-12  # relative error drawn at this value when smaller (round-off)
_RESERVOIRS = ('atm', 'liquid', 'condensed')
_WET = 3.0e21  # dissolved target [kg] of the wet-mantle state, at H = 1e22 kg and Phi = 1


def _weight_error(row, M_below):
    """Relative difference of P_surf from the weight of the atmosphere over ``M_below`` [kg]."""
    from scipy.constants import gravitational_constant as G

    from proteus.utils.constants import vol_element_list

    M_atm = sum(row[f'{el}_kg_atm'] for el in vol_element_list)
    weight = M_atm * G * M_below / (4.0 * np.pi * row['R_int'] ** 4) / 1e5
    return abs(row['P_surf'] / weight - 1.0)


@pytest.mark.physics_invariant
def test_surface_pressure_is_the_weight_of_the_atmosphere_over_the_mass_below(validation_plot):
    """P_surf = M_atm G M_below / (4 pi R_int^4) (Bower et al. 2025, Eq. 8) within relative 1e-9,
    with M_below the dry interior mass plus the dissolved volatile mass, for H budgets from one
    ocean to 5e22 kg over a fully and a partly molten mantle and one wet mantle (2500 K, IW+2,
    default settings).

    The atmosphere is above the surface and is not in M_below; the dissolved volatiles are
    below it and count once. Solved again with a run's ``M_planet`` as the interior mass, every
    state misses the weight by more than 1e3 times the tolerance.
    """
    from proteus.outgas.atmodeller import calc_surface_pressures_atmodeller as calc
    from proteus.utils.constants import vol_element_list

    def dissolved(row):
        return sum(row[f'{el}_kg_liquid'] for el in vol_element_list)

    err, err_mp = np.zeros((2, len(_PHI_WEIGHT), len(_H_WEIGHT)))
    for i, phi in enumerate(_PHI_WEIGHT):
        for j, H in enumerate(_H_WEIGHT):
            row = make_row(2500.0, phi, cmf=0.325, H=H)
            calc({'output': '/tmp'}, _default_config(2.0), row)
            err[i, j] = _weight_error(row, row['M_int'] + dissolved(row))
            # a run's M_planet: the interior plus every element total, O included
            M_ele = sum(row[f'{el}_kg_{r}'] for el in vol_element_list for r in _RESERVOIRS)
            wrong = make_row(2500.0, phi, cmf=0.325, H=H)
            wrong['M_int'] += M_ele
            calc({'output': '/tmp'}, _default_config(2.0), wrong)
            err_mp[i, j] = _weight_error(wrong, row['M_int'] + dissolved(wrong))
    wet = make_row(2500.0, 1.0, cmf=0.325, H=1e22)
    wet.update(M_int=wet['M_int'] + _WET, M_dissolved_target=_WET)
    calc({'output': '/tmp'}, _default_config(2.0), wet)
    err_wet = _weight_error(wet, wet['M_int'] - _WET + dissolved(wet))
    assert max(err.max(), err_wet) < _WEIGHT_RTOL, (err, err_wet)
    assert err_mp.min() > 1e3 * _WEIGHT_RTOL, err_mp  # the check tells M_planet apart

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        # round-off differs per platform, so the committed plot draws it at the floor
        y = np.maximum(err.max(axis=0), _WEIGHT_FLOOR)
        (line,) = ax.loglog(_H_WEIGHT, y, marker='o', ms=4, label='dry mantle')
        ax.loglog(
            [1e22],
            [max(err_wet, _WEIGHT_FLOOR)],
            marker='s',
            ms=5,
            ls='',
            color=line.get_color(),
            label='wet mantle',
        )
        ax.loglog(
            _H_WEIGHT,
            err_mp.max(axis=0),
            marker='o',
            ms=5,
            mfc='none',
            ls=':',
            label='M_planet',
        )
        tol_color = plt.rcParams['text.color']
        ax.axhline(_WEIGHT_RTOL, color=tol_color, alpha=0.5, ls='--', lw=1, label='tolerance')
        ax.set_xlabel('H budget [kg]')
        ax.set_ylabel('Relative error of P_surf')
        ax.set_xlim(5e19, 2e23)
        ax.set_ylim(1e-13, 1.0)
        ax.minorticks_off()
        legend = ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5))
        fig.tight_layout()
        fig.canvas.draw()
        assert legend.get_window_extent().x0 > ax.get_window_extent().x1  # no text on a line
        assert ax.yaxis.label.get_window_extent().y1 <= fig.bbox.y1  # label not clipped
        return fig

    validation_plot(figure, 'outgas_atmodeller_surface_pressure_weight')


_V102 = Path(__file__).parent / 'fixtures' / 'atmodeller_1.0.2_states.csv'
_GASES = ('H2O', 'H2', 'O2', 'CO', 'CO2', 'CH4', 'N2', 'H3N', 'S2', 'O2S', 'H2S')
_SOL_HO = {'H2O': 'H2O_peridotite_sossi23', 'H2': 'H2_basalt_hirschmann12'}
_SOL_C = {
    'CO2': 'CO2_basalt_dixon95',
    'CO': 'CO_basalt_yoshioka19',
    'CH4': 'CH4_basalt_ardia13',
}
_SOL_NS = {'N2': 'N2_basalt_dasgupta22', 'S2': 'S2_basalt_boulliung23'}
_NETS = {
    'HO': (_GASES[:3], _SOL_HO),
    'HCO': (_GASES[:6], _SOL_HO | _SOL_C),
    'HCNSO': (_GASES, _SOL_HO | _SOL_C | _SOL_NS),
    'HCNSO_sulfide': (
        _GASES,
        _SOL_HO | _SOL_C | _SOL_NS | {'S2': 'S2_sulfide_basalt_boulliung23'},
    ),
}

_NETS_PLOT = ('HO', 'HCO', 'HCNSO')


def _solve_211(net, phi):
    """Partial pressures [bar] and dissolved masses [kg] of one state of the 1.0.2 fixture."""
    from atmodeller import (
        ChemicalSpecies,
        EquilibriumModel,
        IronWustiteBuffer,
        Parameters,
        Planet,
        ReservoirSpecies,
        SolverParameters,
        get_solubility_models,
    )

    sol = get_solubility_models()
    gases, laws = _NETS[net]
    planet = Planet.from_species(
        tuple(ChemicalSpecies.create_gas(g) for g in gases),
        planet_mass=5.972e24,
        core_mass_fraction=0.325,
        mantle_melt_fraction=phi,
        surface_radius=6.371e6,
        temperature=3000.0,
        silicate_melt_species=tuple(
            ReservoirSpecies.create_dissolved(g, solubility=sol[k]) for g, k in laws.items()
        ),
    )
    budget = {'H': 1.55e20, 'C': 1.0e20, 'N': 3.0e18, 'S': 5.0e19}
    params = Parameters(
        planet,
        activity_constraints={'O2_g': IronWustiteBuffer(2.0)},
        mass_constraints={el: kg for el, kg in budget.items() if el in net},
        solver_parameters=SolverParameters(
            atol=1e-10, rtol=1e-10, max_steps=1024, max_starts=50
        ),
    )
    out = EquilibriumModel(params).solve_with_default()
    assert bool(np.all(out.checked_solution.success)), (net, phi)
    d = out.to_dict(to_numpy=True)
    got = {
        f'p_{k}': float(np.ravel(v)[0])
        for k, v in d['gas']['species']['partial_pressure'].items()
    }
    melt = d['silicate_melt']['species']['mass']
    return got | {f'm_{k}': float(np.ravel(v)[0]) for k, v in melt.items()}


@pytest.mark.physics_invariant
def test_change_from_atmodeller_1_0_2_is_the_documented_one(validation_plot):
    """At 3000 K and IW+2, on HO, HCO and HCNSO networks with melt fractions 0.2 and 1.0,
    every partial pressure and dissolved mass of a species without S moves by less than 1 %
    from atmodeller 1.0.2, and the S2 partial pressure falls by 1-10 % while the dissolved S2
    rises (the sulfate solubility fix of 2.1.0). With the default sulfide-only S2 law
    (HCNSO_sulfide), which the fix does not touch, every species moves by less than 1 %.
    Values below 1e-12 bar or 1 kg are not compared.
    """
    rows = np.genfromtxt(
        _V102,
        delimiter=',',
        dtype=None,
        encoding='utf-8',
        names=True,
        skip_header=4,
        deletechars='',
    )
    change = {}
    for row in rows:
        net, phi = str(row['network']), float(row['phi'])
        got = _solve_211(net, phi)
        for col in rows.dtype.names[2:]:
            old = float(row[col])
            if np.isnan(old):
                continue
            new = got[col]
            if max(abs(old), abs(new)) < (1e-12 if col.startswith('p_') else 1.0):
                continue
            change[(net, phi, col)] = (new - old) / old
    no_s = {k: v for k, v in change.items() if 'S' not in k[2]}
    assert max(abs(v) for v in no_s.values()) < 0.01, max(
        no_s.items(), key=lambda kv: abs(kv[1])
    )
    for phi in (0.2, 1.0):
        assert -0.10 < change[('HCNSO', phi, 'p_S2_g')] < -0.01
        assert change[('HCNSO', phi, 'm_S2_d')] > 0.0
    sulfide = {k: v for k, v in change.items() if k[0] == 'HCNSO_sulfide'}
    assert len(sulfide) > 30 and max(map(abs, sulfide.values())) < 0.01, sulfide

    def figure():
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D

        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        x = {g: i for i, g in enumerate(_GASES)}
        for i, net in enumerate(_NETS_PLOT):
            for j, phi in enumerate((0.2, 1.0)):
                pts = [
                    (x[k[2][2:-2]] + 0.12 * (2 * j - 1), 100 * v)
                    for k, v in change.items()
                    if k[0] == net and k[1] == phi and k[2].startswith('p_')
                ]
                ax.plot(
                    *zip(*pts),
                    'os^'[i],
                    mfc='none' if j else None,
                    ms=5,
                    color=f'C{i}',
                    ls='none',
                )
        ax.axhspan(-1.0, 1.0, alpha=0.2, lw=0)
        ax.fill_between(
            [x['S2'] - 0.35, x['S2'] + 0.35], -10.0, -1.0, alpha=0.2, lw=0, color='C3'
        )
        names = [g.replace('H3N', 'NH3').replace('O2S', 'SO2') for g in _GASES]
        ax.set_xticks(range(len(_GASES)), names)
        ax.set_ylabel('Change [%]')
        ax.set_ylim(-11.0, 2.0)
        ax.set_yticks([-10, -5, 0])
        handles = [
            Line2D([], [], marker='os^'[i], ls='none', color=f'C{i}', label=net)
            for i, net in enumerate(_NETS_PLOT)
        ]
        handles.append(
            Line2D([], [], marker='o', mfc='none', ls='none', color='0.5', label='melt 1.0')
        )
        legend = fig.legend(
            handles=handles, loc='lower center', ncols=4, bbox_to_anchor=(0.5, 0.0)
        )
        fig.tight_layout(rect=(0, 0.1, 1, 1))
        fig.canvas.draw()
        assert legend.get_window_extent().y1 < ax.get_window_extent().y0  # no text on a marker
        return fig

    validation_plot(figure, 'outgas_atmodeller_change_from_1_0_2')
