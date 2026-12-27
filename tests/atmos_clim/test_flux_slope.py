"""Slope of the atmosphere flux with the magma temperature: the layer, the gas, the fallbacks."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.constants import Stefan_Boltzmann
from scipy.optimize import brentq

import proteus.atmos_clim.flux_slope as flux_slope
from proteus.atmos_clim.flux_slope import (
    black_body_slope,
    first_heat_loss,
    near_reference,
    solved_flux_slope,
)
from proteus.atmos_clim.surface_skin import convective_layer_thickness
from proteus.utils.melt_viscosity import melt_viscosity

pytest.importorskip('hypothesis')
from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

K_LAYER = 2.0  # [W/m/K]


def config(surface_d=0.01, melt_viscosity='constant'):
    """Fields that the slope reads."""
    agni = SimpleNamespace(
        oceans=True,
        chemistry='none',
        rainout=True,
        latent_heat=False,
        convection=True,
        sens_heat=False,
        conduction=True,
    )
    return SimpleNamespace(
        atmos_clim=SimpleNamespace(surface_k=K_LAYER, surface_d=surface_d, agni=agni),
        interior_energetics=SimpleNamespace(melt_viscosity=melt_viscosity, melt_log10visc=-1.0),
    )


def column(share, monkeypatch=None, d=0.01, transparent=False):
    """An AGNI column under a layer of thickness ``d`` [m] whose surface takes the ``share`` of a
    change of the magma temperature."""
    if monkeypatch is not None:
        monkeypatch.setattr(flux_slope, '_surface_share', lambda: lambda atmos, **kw: share)
    return SimpleNamespace(transparent=transparent, skin_k=K_LAYER, skin_d=d)


def solved(F=1.0e4, T_surf=1500.0, converged=True, nonphysical='', F_atm=None):
    """Output of 1 solve, with a net flux of ``F`` unless ``F_atm`` gives another one."""
    return {
        'F_atm': F if F_atm is None else F_atm,
        'F_olr': F,
        'T_surf': T_surf,
        'agni_converged': converged,
        'atm_nonphysical': nonphysical,
    }


def row(slope=0.0, T_ref=0.0, d=0.01):
    """The helpfile row before the solve, with the fluxes [W m-2] and T_surf [K] of its own solve."""
    before = {'F_atm': 1.0e5, 'F_olr': 5.0e5, 'T_surf': 2600.0}
    return before | {
        'F_atm_slope': slope,
        'F_atm_T_magma': T_ref,
        'boundary_layer_thickness': d,
    }


@pytest.mark.physics_invariant
def test_the_layer_counts_once(monkeypatch):
    """An outer slope of 584 W/m2/K below a layer of 200 W/m2/K gives 149 W/m2/K against T_magma.
    With the layer counted 2 times it is 0.57 of this, and the outer slope alone is 3.92 of it."""
    outer, G = 584.0, 200.0
    atmos = column(G / (outer + G), monkeypatch)
    slope = solved_flux_slope(atmos, config(), row(), solved())
    assert slope == pytest.approx(1.0 / (1.0 / outer + 1.0 / G), rel=1e-12)
    assert slope * G / (slope + G) == pytest.approx(0.573 * slope, rel=2e-3)
    assert outer == pytest.approx(3.92 * slope, rel=2e-3)


@pytest.mark.parametrize(
    'setting, value, name',
    [
        ('oceans', False, None),
        ('chemistry', 'eq', None),
        ('rainout', False, None),
        ('latent_heat', True, 'latent'),
        ('convection', False, 'convect'),
        ('sens_heat', True, 'sens'),
        ('conduction', False, 'cond'),
    ],
)
def test_the_matrix_holds_the_physics_of_the_solve(monkeypatch, setting, value, name):
    """Each heat flux of the AGNI solve switches its own term of the matrix. The settings that
    change the gas do not: the matrix belongs to a fixed composition."""
    asked = []

    def share(atmos, **physics):
        asked.append(physics)
        return 0.5

    monkeypatch.setattr(flux_slope, '_surface_share', lambda: share)
    cfg = config()
    solved_flux_slope(column(None), cfg, row(), solved())
    setattr(cfg.atmos_clim.agni, setting, value)
    solved_flux_slope(column(None), cfg, row(), solved())
    before, after = asked
    assert set(before) == set(after) == {'latent', 'convect', 'sens', 'cond'}
    assert {key for key in before if before[key] != after[key]} == ({name} if name else set())
    assert name is None or after[name] is value


@pytest.mark.physics_invariant
@pytest.mark.parametrize('outer', [0.0, 5.0, 150.0, 5000.0])
def test_a_layer_from_convection_gets_thinner_as_its_flux_rises(monkeypatch, outer):
    """F = c (T_magma - T_surf)^(4/3) through the layer and a flux linear in T_surf above it: the
    slope is the derivative of the solved pair. With k/d held it is up to 18 % too small here."""
    c, T_0, F_0 = 700.0, 1500.0, 3.0e4  # [W/m2/K^(4/3)], [K], [W/m2]

    def flux(T_magma):
        T = brentq(
            lambda T: c * (T_magma - T) ** (4 / 3) - F_0 - outer * (T - T_0), 1000.0, T_magma
        )
        return c * (T_magma - T) ** (4 / 3), T

    T_magma = T_0 + (F_0 / c) ** 0.75
    F, T_surf = flux(T_magma)
    exact = (flux(T_magma + 0.01)[0] - flux(T_magma - 0.01)[0]) / 0.02
    d = K_LAYER * (T_magma - T_surf) / F
    G = K_LAYER / d
    atmos = column(G / (outer + G), monkeypatch, d)
    slope = solved_flux_slope(atmos, config('convection'), row(d=d), solved(F, T_surf))
    assert slope == pytest.approx(exact, rel=1e-6, abs=1e-6)
    held = solved_flux_slope(atmos, config(), row(d=d), solved(F, T_surf))
    assert held == pytest.approx(0.0 if outer == 0.0 else outer * G / (outer + G), rel=1e-9)
    if outer > 4000.0:
        assert held < 0.85 * exact


@pytest.mark.physics_invariant
@pytest.mark.parametrize('surface_d', [0.01, 'convection'])
def test_a_surface_without_gas_has_the_slope_of_a_black_body(surface_d):
    """sigma T_surf^4 above a layer: the slope against T_magma is the derivative of the pair,
    for a layer of fixed thickness and for one from convection."""
    T_surf, d = 1500.0, 0.004
    F = Stefan_Boltzmann * T_surf**4
    power = 4 / 3 if surface_d == 'convection' else 1.0
    c = F / (F * d / K_LAYER) ** power  # layer that carries F over the drop F d / k

    def flux(T_magma):
        T = brentq(
            lambda T: c * (T_magma - T) ** power - Stefan_Boltzmann * T**4, 500.0, T_magma
        )
        return Stefan_Boltzmann * T**4

    T_magma = T_surf + F * d / K_LAYER
    exact = (flux(T_magma + 0.01) - flux(T_magma - 0.01)) / 0.02
    out = solved(F, T_surf)
    atmos = column(None, transparent=True)
    slope = solved_flux_slope(atmos, config(surface_d), row(9.0, 1700.0, d), out)
    assert slope == pytest.approx(exact, rel=1e-6)
    assert black_body_slope({**row(d=d), **out}, config(surface_d)) == slope
    assert 4.0 * F / T_surf > 1.05 * exact  # the slope without the layer


@pytest.mark.physics_invariant
@pytest.mark.parametrize('F_ins', [2.6e5, 2.868e5, 2.9e5])
@pytest.mark.parametrize('transparent', [True, False])
def test_the_layer_of_a_small_flux_keeps_its_thickness(monkeypatch, F_ins, transparent):
    """Convection sets the thickness from the net flux down to 100 W/m2 and holds it below that
    flux, also where the planet gains heat. A black surface at 1500 K under a warmer sky: the
    slope is the derivative of the flux with the layer of the code. With 4/3 k/d at each flux it
    is more than 15 % too large near the balance."""

    def solve(T_magma):
        def rest(T):
            F = Stefan_Boltzmann * T**4 - F_ins
            d = convective_layer_thickness(F, 0.1, 12.0, K_LAYER, 0.089)
            return F - K_LAYER * (T_magma - T) / d

        T = brentq(rest, 1000.0, 2000.0, xtol=1e-10)
        return Stefan_Boltzmann * T**4 - F_ins, T

    F, T_surf = solve(1500.0)
    exact = (solve(1500.05)[0] - solve(1499.95)[0]) / 0.1
    d = convective_layer_thickness(F, 0.1, 12.0, K_LAYER, 0.089)
    G, outer = K_LAYER / d, 4.0 * Stefan_Boltzmann * T_surf**3
    atmos = column(G / (outer + G), monkeypatch, d, transparent)
    out = solved(Stefan_Boltzmann * T_surf**4, T_surf, F_atm=F)
    slope = solved_flux_slope(atmos, config('convection'), row(d=d), out)
    assert slope == pytest.approx(exact, rel=1e-4)
    assert (F > 1000.0) == (F_ins < 2.7e5) and (F < 0.0) == (F_ins > 2.88e5)
    if F < 100.0:
        assert 1.0 / (1.0 / outer + 0.75 / G) > 1.15 * slope


@pytest.mark.physics_invariant
@pytest.mark.parametrize('transparent', [True, False])
@pytest.mark.parametrize(
    'T_magma, F_ins',
    [
        (2000.0, 0.0),
        (2000.0, 9.0713e5),
        (3000.0, 1e6),
        (1399.95, 0.0),
        (1400.05, 0.0),
        (2000.0, 2.0e6),
        (2000.0, 6.0e6),
    ],
)
def test_the_slope_holds_the_change_of_the_melt_viscosity(
    monkeypatch, transparent, T_magma, F_ins
):
    """The layer from convection with the viscosity of liquid MgSiO3, at 80 bar below a black
    surface: the slope is the derivative of the flux with the layer of the code, also at a flux
    below 100 W/m2, where the thickness follows the viscosity alone, and on each side of 1400 K,
    below which the law is constant. Over a large drop the slope at a held viscosity is more than
    15 % too small, and at the balance both agree. A sky that heats the magma sends more heat
    through a thinner layer: this makes the slope smaller, and 0 where the flux falls."""
    cfg = config('convection', 'mgsio3')

    def layer(T, F):
        return convective_layer_thickness(F, melt_viscosity(cfg, T, 80e5), 12.0, K_LAYER, 0.089)

    def solve(T_m):
        def rest(T):
            F = Stefan_Boltzmann * T**4 - F_ins
            return F - K_LAYER * (T_m - T) / layer(T_m, F)

        T = brentq(rest, 300.0, T_m + 2000.0, xtol=1e-11)
        return Stefan_Boltzmann * T**4 - F_ins, T

    F, T_surf = solve(T_magma)
    exact = (solve(T_magma + 0.01)[0] - solve(T_magma - 0.01)[0]) / 0.02
    d = layer(T_magma, F)
    G, outer = K_LAYER / d, 4.0 * Stefan_Boltzmann * T_surf**3
    atmos = column(G / (outer + G), monkeypatch, d, transparent)
    out = solved(Stefan_Boltzmann * T_surf**4, T_surf, F_atm=F)
    # the surface and the flux of the row before must not count
    before = row(d=d) | {'T_magma': T_magma, 'P_surf': 80.0, 'T_surf': 999.0, 'F_olr': 1.0}
    before['F_atm'] = 10.0 if F > 100.0 else 1.0e5
    slope = solved_flux_slope(atmos, cfg, before, out)
    assert slope == pytest.approx(max(0.0, exact), rel=1e-4)
    held = solved_flux_slope(atmos, config('convection'), before, out)
    assert (held < 0.85 * exact) == (T_magma - T_surf > 100.0 and T_magma > 1400.0)
    assert (held > 1.15 * exact) == (F_ins > 9.1e5 and T_magma == 2000.0)
    assert (F < 100.0) == (F_ins > 9e5 and T_magma == 2000.0) and (exact < 0.0) == (
        F_ins == 6e6
    )


@pytest.mark.physics_invariant
def test_the_layer_gets_thinner_only_above_the_flux_that_holds_its_thickness():
    """With G = k/d = 1 W/m2/K and 4 W/m2/K from the surface to space the slope is 0.8 W/m2/K for a
    held thickness, still at 100 W/m2, and 1.0 W/m2/K just above, where the layer has 4/3 G."""
    for flux, slope in ((100.0, 0.8), (np.nextafter(100.0, 101.0), 1.0)):
        state = {**row(d=K_LAYER), **solved(1000.0, 1000.0, F_atm=flux)}
        assert black_body_slope(state, config('convection')) == pytest.approx(slope, rel=1e-12)
        assert black_body_slope(state, config(0.01)) == pytest.approx(0.8, rel=1e-12)


@pytest.mark.physics_invariant
@settings(max_examples=300, deadline=None)
@given(
    share=st.floats(-0.01, 1.5),
    d=st.floats(1e-4, 10.0),
    surface_d=st.sampled_from([0.01, 'convection']),
)
def test_the_slope_lies_between_0_and_the_conductance_of_the_layer(share, d, surface_d):
    """A share outside 0 to 1, from the error of the matrix, gives no slope below 0 and none above
    k/d, or 4/3 k/d where convection sets the layer. These are the slopes of the 2 ends."""
    with pytest.MonkeyPatch.context() as patch:
        atmos = column(share, patch, d)
        slope = solved_flux_slope(atmos, config(surface_d), row(d=d), solved())
    largest = K_LAYER / d * (4 / 3 if surface_d == 'convection' else 1.0)
    assert 0.0 <= slope <= largest * (1 + 1e-12)
    if share <= 0.0:
        assert slope == pytest.approx(largest, rel=1e-12)
    if share >= 1.0:
        assert slope == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    'share, output, transparent',
    [
        (float('nan'), solved(), False),
        (float('inf'), solved(), False),
        (float('-inf'), solved(), False),
        (-0.05, solved(), False),
        (0.5, solved(converged=False), False),
        (0.5, solved(converged=False), True),
        (0.5, solved(nonphysical='64 bands hold the fill value'), False),
    ],
    ids=[
        'no_matrix',
        'overflow',
        'negative',
        'below_0',
        'not_converged',
        'transparent',
        'unusable',
    ],
)
@pytest.mark.parametrize('before', [(18.4, 2000.0), (0.0, 2000.0), ()])
def test_a_column_without_a_slope_takes_that_of_a_black_body(
    monkeypatch, caplog, share, output, transparent, before
):
    """The slope of the row before belongs to another temperature. A run of such columns would keep
    it for ever, so it is not used, also where it is 0. The fluxes and T_surf are those of the new
    solve, not of the row before. A warning names the column."""
    atmos = column(share, monkeypatch, transparent=transparent)
    slope = solved_flux_slope(atmos, config(), row(*before), output)
    assert slope == black_body_slope({**row(), **output}, config()) > 20.0
    assert 'No slope from this atmosphere column' in caplog.text
    outside = share in (-0.05, float('inf'), float('-inf'))
    assert ('outside 0 to 1' in caplog.text) is outside


@pytest.mark.parametrize(
    'share, said', [(1.05, True), (1.01, False), (0.5, False), (-0.005, False), (-0.01, False)]
)
def test_a_share_above_1_gives_no_slope_below_0(monkeypatch, caplog, share, said):
    """The surface takes more than 1 K per kelvin where a hotter planet radiates less. The slope
    stays at 0 there, and a warning gives the share when it is above 1.01. A share down to -0.01
    is an error of the matrix and gives the slope of the layer alone."""
    atmos = column(share, monkeypatch)
    assert solved_flux_slope(atmos, config(), row(), solved()) == pytest.approx(
        K_LAYER / 0.01 * (1.0 - min(max(share, 0.0), 1.0)), abs=1e-12
    )
    assert (f'{share:.4g}' in caplog.text) is said


AGNI_STAND_IN = """
module AGNI
const CALLS = Symbol[]
module energy
import ..CALLS
radtrans!(atmos, lw; calc_cf) = push!(CALLS, lw && calc_cf ? :radtrans : :other)
end
module solver
module solve_energy
import ...CALLS
@enum STATUSCODE GOOD BAD
check(args...) = args == (2, false, true, false, true, true) || error("order")
function set!(atmos, x)
    atmos.tmp .= x[1:end-1]
    atmos.tmp_surf = x[end]
end
function _calc_jac_res!(atmos, x, J, r, central, order, which, sol_type, oceans, chem, rainout,
                        latent, convect, sens, cond, deep, easy_sf, tmp_pad, ok, code, fd_rel,
                        fd_abs, compose)
    check(sol_type, latent, convect, sens, cond, deep)
    central && order == 2 && all(which) && !compose || error("order")
    set!(atmos, x .+= 5.0)  # the matrix call moves the column
    atmos.fault == "domain" && sqrt(-1.0)
    atmos.fault == "inexact" && Int(1.5)
    atmos.fault == "call" && sin("text")
    J .= [500.0 0.0 100.0; 0.0 500.0 -300.0; 0.0 -250.0 400.0]
    atmos.fault == "infinite" && (J[2, 1] = Inf)
    atmos.fault == "singular" && (J[3, 3] = 150.0)
    ok[] = atmos.fault != "flux"
    return atmos.fault != "failed"
end
function _fev!(atmos, x, r, sol_type, oceans, chem, rainout, latent, convect, sens, cond, deep,
               easy_sf, ok, code)
    check(sol_type, latent, convect, sens, cond, deep)
    set!(atmos, x)
    push!(CALLS, :fev)
end
end
end
end
mutable struct Column; fault; nlev_c; tmp; tmp_surf; skin_k; skin_d; end
"""


@pytest.mark.physics_invariant
def test_the_column_is_put_back_after_each_fault_of_the_matrix():
    """The Julia part runs against a stand-in for AGNI. Its matrix couples the surface with the
    level above, so 1 K of magma temperature under a layer of 200 W/m2/K moves the surface by
    200 * 500 / (500 * 400 - 300 * 250) = 0.8 K; the last entry of the matrix alone gives 0.5 K.
    Each numerical fault gives no number, and an error of the call itself comes out. The column is
    at its solution after all of them."""
    julia = os.environ.get('PYTHON_JULIAPKG_EXE') or shutil.which('julia')
    if julia is None:
        pytest.skip('needs julia')
    faults = ['infinite', 'domain', 'inexact', 'singular', 'flux', 'failed']
    outcomes = dict.fromkeys(faults, 'NaN') | {'none': '0.8', 'call': 'MethodError'}
    source = flux_slope._JULIA.replace('import AGNI,', 'import ..AGNI,')
    run = f"""
    share = include_string(Main, read(stdin, String))
    for fault in {json.dumps(list(outcomes))}
        empty!(AGNI.CALLS)
        column = Column(fault, 2, [300.0, 400.0], 500.0, 2.0, 0.01)
        found = try
            round(share(column; latent=false, convect=true, sens=false, cond=true); digits=9)
        catch err
            typeof(err)
        end
        back = column.tmp == [300.0, 400.0] && column.tmp_surf == 500.0
        println(found, " ", back, " ", join(AGNI.CALLS, "+"))
    end"""
    done = subprocess.run(
        [julia, '--startup-file=no', '-e', AGNI_STAND_IN + run],
        input=source,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == [f'{x} true fev+radtrans' for x in outcomes.values()]


@pytest.mark.parametrize(
    'F_olr, T_surf',
    [(0.0, 1500.0), (1.0e4, 0.0), (float('nan'), 1500.0), (float('inf'), 1500.0)],
)
def test_a_row_without_a_usable_flux_or_temperature_has_no_slope(F_olr, T_surf):
    """A row from before the first atmosphere solve has no outgoing flux or no temperature, and an
    infinite flux on a layer of 0 thickness would divide by 0. A finite row has a slope."""
    before = {**row(d=0.0), 'F_atm': 1.0e4, 'F_olr': F_olr, 'T_surf': T_surf}
    assert black_body_slope(before, config()) == 0.0
    assert black_body_slope({**before, 'F_olr': 1.0e4, 'T_surf': 1500.0}, config()) > 20.0


@pytest.mark.physics_invariant
def test_the_first_heat_loss_moves_along_the_slope():
    """The next step starts at F_atm where T_magma is the reference, and 368 W/m2 above it at
    20 K more with 18.4 W/m2/K. Without the law it starts at F_atm."""
    r = {'F_atm': 1.0e4, 'T_magma': 2020.0, 'F_atm_slope': 18.4, 'F_atm_T_magma': 2000.0}
    assert first_heat_loss(r) == pytest.approx(1.0e4 + 368.0, abs=1e-9)
    assert first_heat_loss({**r, 'F_atm_T_magma': 2020.0}) == r['F_atm']
    assert first_heat_loss({**r, 'F_atm_slope': 0.0}) == r['F_atm']
    assert first_heat_loss({**r, 'F_atm_slope': 0.0, 'F_atm_T_magma': 0.0}) == r['F_atm']
    without = {'F_atm': np.float64(5.0), 'T_magma': 2020.0}
    assert first_heat_loss(without) == without['F_atm']


@pytest.mark.physics_invariant
@pytest.mark.parametrize('side', [1.0, -1.0])
@pytest.mark.parametrize('sign', [1.0, -1.0])
@pytest.mark.parametrize(
    'slope, inside, outside',
    [(0.0, 199.5, 200.0), (400.0, 10.0, 10.25), (1.0e4, 5.5, 5.75), (3000.0, 5.5, 5.75)],
    ids=['temperature', 'line', 'shortest-step', 'shortest-step-of-a-less-steep-line'],
)
def test_a_line_holds_up_to_each_of_its_limits(slope, inside, outside, sign, side):
    """A line through 1e4 W/m2 at 2000 K holds below 10 % of the temperature, up to 0.4 of the
    way to its zero (25 K for 400 W/m2/K), and always up to 5.5 K. The way to zero is 1 K and
    3.3 K in the last 2 cases. Heat gain, and a warmer magma, have the same limits."""
    flux = sign * 1.0e4
    assert near_reference(2000.0 + side * inside, 2000.0, flux, slope) is True
    assert near_reference(2000.0 + side * outside, 2000.0, flux, slope) is False
