"""Tests for ``src/proteus/atmos_clim/column_mass.py``: the gas mass of the AGNI column.

Invariants covered:
  - the mass of concentric shells, and its limits for a thin shell and at the Hill radius
  - the analytic isothermal column in the field of a point mass
  - the struct is as before after a trial column, also when the trial raises
  - the profile of a trial comes from a converged column only

AGNI is mocked; ``test_slow_column_pressure.py`` runs it.

See docs/How-to/testing.md and docs/Explanations/test_framework.md.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from juliacall import Main as jl
from scipy.integrate import quad

from proteus.atmos_clim import agni as A
from proteus.atmos_clim import column_mass as C
from proteus.atmos_clim.common import Atmos_t
from proteus.utils.helper import snapshot_path_for_time

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

R_INT = 9.817e6
FAR = 1.0e12


def _struct(edges, density, **extra):
    """AGNI struct with layer edges from the top [m] and layer densities [kg m-3]."""
    atmos = SimpleNamespace(rl=np.asarray(edges, float), transparent=False, **extra)
    setattr(atmos, 'layer_ρ', np.asarray(density, float))
    return atmos


def _config(option='column', resume=False):
    return SimpleNamespace(
        outgas=SimpleNamespace(surface_pressure=option),
        params=SimpleNamespace(resume=resume),
        atmos_clim=SimpleNamespace(agni=SimpleNamespace(psurf_thresh=0.1)),
    )


@pytest.mark.physics_invariant
def test_the_mass_is_that_of_concentric_shells():
    """Two shells of 300 and 2 kg m-3 between 1, 1.5 and 3 interior radii.

    A plane-parallel sum with the area of the surface gives 0.6 of it.
    """
    edges = np.array([3.0, 1.5, 1.0]) * R_INT
    mass = C.column_mass(_struct(edges, [2.0, 300.0]), FAR)
    shells = 4.0 / 3.0 * np.pi * R_INT**3 * (2.0 * (27.0 - 3.375) + 300.0 * (3.375 - 1.0))
    assert mass == pytest.approx(shells, rel=1e-12)
    plane = 4.0 * np.pi * R_INT**3 * (2.0 * 1.5 + 300.0 * 0.5)
    assert mass / plane > 1.5


@pytest.mark.physics_invariant
def test_a_layer_much_thinner_than_the_radius_keeps_its_mass():
    """A layer of 1 mm on a planet of 1e7 m has the mass 4 pi r^2 rho dr to 1e-9.

    The difference of the two cubed radii, the control, is off by 1e-7 through round-off.
    """
    dr = 1.0e-3
    top = R_INT + dr
    dr = top - R_INT
    mass = C.column_mass(_struct([top, R_INT], [50.0]), FAR)
    exact = 4.0 * np.pi * R_INT**2 * 50.0 * dr
    assert mass == pytest.approx(exact, rel=1e-9)
    cubes = 4.0 / 3.0 * np.pi * 50.0 * (top**3 - R_INT**3)
    assert abs(cubes / exact - 1.0) > 1e-8


@pytest.mark.physics_invariant
def test_gas_beyond_the_hill_radius_does_not_count():
    """A Hill radius inside the upper layer cuts it there; one below the surface leaves nothing."""
    atmos = _struct(np.array([3.0, 1.5, 1.0]) * R_INT, [2.0, 300.0])
    mass = C.column_mass(atmos, 2.0 * R_INT)
    shells = 4.0 / 3.0 * np.pi * R_INT**3 * (2.0 * (8.0 - 3.375) + 300.0 * (3.375 - 1.0))
    assert mass == pytest.approx(shells, rel=1e-12)
    assert mass < C.column_mass(atmos, FAR)
    assert C.column_mass(atmos, 0.5 * R_INT) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_an_isothermal_column_matches_the_analytic_density_law(validation_plot):
    """Isothermal ideal gas in the field of a point mass: rho = rho0 exp(-lam (1 - R / r)).

    The mass is the quadrature of 4 pi r^2 rho up to 2 R_int, for ratios lam of the radius
    to the scale height from 10 to 300. It is 1.7 to 1.01 times that of the thin shell
    rho0 H 4 pi R_int^2, the plausible wrong answer.
    """
    rho0 = 80.0
    edges = np.linspace(2.0, 1.0, 4001) ** 2
    edges = R_INT * (1.0 + (edges - 1.0) / 3.0)
    centres = 0.5 * (edges[1:] + edges[:-1])
    lams = np.array([10.0, 20.0, 40.0, 100.0, 300.0])

    def density(r, lam):
        return rho0 * np.exp(-lam * (1.0 - R_INT / r))

    def exact(lam):
        return quad(
            lambda r: 4.0 * np.pi * r**2 * density(r, lam),
            R_INT,
            2.0 * R_INT,
            points=[R_INT * (1.0 + 5.0 / max(lam, 10.0))],
            epsrel=1e-10,
        )[0]

    def thin(lam):
        return 4.0 * np.pi * R_INT**2 * rho0 * R_INT / lam

    ratio = []
    for lam in lams:
        mass = C.column_mass(_struct(edges, density(centres, lam)), FAR)
        assert mass == pytest.approx(exact(lam), rel=1e-3)
        ratio.append(mass / thin(lam))
    assert ratio[0] > 1.4
    assert ratio[-1] == pytest.approx(1.0 + 4.0 / lams[-1], rel=1e-3)
    assert np.all(np.diff(ratio) < 0.0)

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        fine = np.geomspace(lams[0], lams[-1], 60)
        ax.semilogx(fine, [exact(x) / thin(x) for x in fine], '-', label='Analytic density law')
        ax.semilogx(lams, np.ones_like(lams), ':', label='Thin shell')
        ax.semilogx(lams, ratio, 'o', label='Sum over the layers')
        ax.set_xlabel('Radius of the surface / scale height [1]')
        ax.set_ylabel('Mass / mass of a thin shell [1]')
        ax.legend(fontsize=8)
        fig.tight_layout()
        return fig

    validation_plot(figure, 'atmos_clim_column_mass_isothermal')


def _julia_struct():
    """A Julia struct with the kinds of fields that the AGNI struct has."""
    if not jl.seval('isdefined(Main, :ColumnMassProbe)'):
        jl.seval(
            'mutable struct ColumnMassProbe; p_boa::Float64; nlev::Int64; flag::Bool; '
            'p::Vector{Float64}; name::String; gas_vmr::Dict{String, Vector{Float64}}; '
            'ocean::Dict{String, Float64}; end'
        )
    return jl.seval(
        'ColumnMassProbe(1e5, 3, true, [1.0, 2.0, 3.0], "a", '
        'Dict("H2" => [0.5, 0.6]), Dict("H2O" => 4.0))'
    )


def test_the_struct_is_restored_field_by_field():
    """Changed numbers, resized arrays, edited dictionaries and new keys all return to the
    stored values, and an array that something else refers to is the same object again."""
    probe = _julia_struct()
    held = probe.p
    save, restore = C._state_functions()
    saved = save(probe)
    probe.p_boa, probe.flag = 7.0, False
    held[0] = -1.0
    probe.p = jl.seval('[9.0, 9.0]')
    probe.gas_vmr['H2'][1] = 0.0
    probe.gas_vmr['He'] = jl.seval('[1.0]')
    probe.ocean['H2O'] = 0.0
    restore(probe, saved)

    assert (probe.p_boa, probe.flag, probe.nlev) == (1e5, True, 3)
    np.testing.assert_array_equal(np.asarray(probe.p), [1.0, 2.0, 3.0])
    assert bool(jl.seval('===')(probe.p, held))
    assert list(probe.gas_vmr.keys()) == ['H2']
    np.testing.assert_array_equal(np.asarray(probe.gas_vmr['H2']), [0.5, 0.6])
    assert probe.ocean['H2O'] == pytest.approx(4.0, rel=1e-15)


class _FakeJulia:
    """juliacall stand-in, with save and restore functions that act on a Python object."""

    def __init__(self, fails=False):
        self.restored = 0
        self.AGNI = SimpleNamespace(atmosphere=SimpleNamespace(calc_layer_props_b=self._props))
        self.fails = fails

    def _props(self, atmos):
        if self.fails:
            raise RuntimeError('hydrostatic integration failed')
        atmos.integrated = True

    def state_functions(self):
        def restore(atmos, saved):
            self.restored += 1
            vars(atmos).clear()
            vars(atmos).update(saved)

        return lambda atmos: dict(vars(atmos)), restore


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('p_surf', 'p_grid'), [(3.0e4, 3.0e4), (0.02, 0.1)], ids=['envelope', 'transparent']
)
def test_a_trial_column_ends_at_the_pressure_of_the_row(monkeypatch, p_surf, p_grid):
    """The grid ends at P_surf, or at the threshold of a transparent column, where the mass is
    scaled by the pressure, so that it stays continuous there. The struct is restored."""
    seen = {}

    def set_column(atmos, config, dirs, row, p, t, *, p_surf):
        seen.update(p=p, t=t, p_surf=p_surf)
        atmos.rl = atmos.rl * 1.1

    fake = _FakeJulia()
    monkeypatch.setattr(C, 'jl', fake)
    monkeypatch.setattr(C, '_state_functions', fake.state_functions)
    monkeypatch.setattr(A, 'set_agni_column', set_column)
    edges = np.array([1.2, 1.0]) * R_INT
    atmos = _struct(edges, [3.0], hill_radius=FAR)
    mass = C.trial_column_mass(atmos, _config(), {}, {'P_surf': p_surf}, ([1.0], [900.0]))

    assert seen == {'p': [1.0], 't': [900.0], 'p_surf': p_grid}
    inflated = C.column_mass(_struct(edges * 1.1, [3.0]), FAR)
    assert mass == pytest.approx(inflated * p_surf / p_grid, rel=1e-12)
    np.testing.assert_array_equal(atmos.rl, edges)
    assert fake.restored == 1 and not hasattr(atmos, 'integrated')


def test_a_failed_trial_restores_the_struct(monkeypatch):
    """The struct returns to its state when the hydrostatic integration raises."""
    fake = _FakeJulia(fails=True)
    monkeypatch.setattr(C, 'jl', fake)
    monkeypatch.setattr(C, '_state_functions', fake.state_functions)
    monkeypatch.setattr(A, 'set_agni_column', lambda atmos, *a, **k: setattr(atmos, 'rl', None))
    atmos = _struct([1.2 * R_INT, R_INT], [3.0], hill_radius=FAR)
    with pytest.raises(RuntimeError, match='hydrostatic integration failed'):
        C.trial_column_mass(atmos, _config(), {}, {'P_surf': 10.0}, ([1.0], [900.0]))
    np.testing.assert_array_equal(atmos.rl, [1.2 * R_INT, R_INT])
    assert fake.restored == 1


@pytest.mark.parametrize(
    ('converged', 'transparent', 'stored'),
    [(True, False, True), (False, False, False), (True, True, False)],
    ids=['converged', 'rejected', 'transparent'],
)
def test_only_a_converged_column_replaces_the_profile(converged, transparent, stored):
    """A rejected or transparent solve leaves the profile of the last converged one."""
    atmos_o = Atmos_t()
    assert atmos_o.column_profile is None
    atmos_o.column_profile = ([1.0, 2.0], [500.0, 600.0])
    atmos_o._atm = SimpleNamespace(p=[1.0, 3.0], tmp=[700.0, 800.0], transparent=transparent)
    atmos_o.converged = converged
    C.store_column_profile(atmos_o)
    expected = ([1.0, 3.0], [700.0, 800.0]) if stored else ([1.0, 2.0], [500.0, 600.0])
    assert atmos_o.column_profile == expected


def _write_profile(folder, time, temperature):
    """Snapshot of one row with the two variables that the pressure solve reads."""
    from netCDF4 import Dataset

    path = snapshot_path_for_time(str(folder / 'data'), time, '_atm.nc')
    with Dataset(path, 'w') as ds:
        ds.createDimension('n', 2)
        for name, values in (('p', [1.0, 1.0e5]), ('tmp', [temperature, temperature + 1.0])):
            ds.createVariable(name, 'f8', ('n',))[:] = values


def test_a_resumed_run_takes_the_newest_converged_column(tmp_path, monkeypatch):
    """Rows: converged, converged, rejected, converged without a file. The second one counts."""
    (tmp_path / 'data').mkdir()
    for time, temperature in ((1.0e3, 800.0), (2.0e3, 900.0), (3.0e3, 1000.0)):
        _write_profile(tmp_path, time, temperature)
    rows = pd.DataFrame(
        {
            'Time': [1e3, 2e3, 3e3, 4e3],
            'atm_converged': [1.0, 1.0, -1.0, 1.0],
            'P_surf': [90.0, 80.0, 70.0, 60.0],
        }
    )
    atmos_o = Atmos_t()
    prepared = []

    def prepare(atmos_o, *args):
        prepared.append(args[-1])
        atmos_o._atm = SimpleNamespace(transparent=False)

    monkeypatch.setattr('proteus.atmos_clim.wrapper.prepare_agni_struct', prepare)
    monkeypatch.setattr(C, 'trial_column_mass', lambda *args: args[-1])
    solver = C.column_mass_solver(
        atmos_o, _config(resume=True), {'output': str(tmp_path)}, {}, rows, init_stage=False
    )
    assert solver({}) == ([1.0, 1.0e5], [900.0, 901.0])
    assert prepared == [False]

    # The newest of two rows is transparent: its collapsed profile does not count
    rows = pd.DataFrame({'Time': [1e3, 2e3], 'atm_converged': 1.0, 'P_surf': [90.0, 0.01]})
    assert C._profile_of_run(str(tmp_path), rows, 0.1)[1] == [800.0, 801.0]


def _rows(p_surf=50.0):
    return pd.DataFrame({'Time': [1e3], 'atm_converged': [1.0], 'P_surf': [p_surf]})


@pytest.mark.parametrize('case', ['thin', 'first-iteration', 'transparent', 'transparent-row'])
def test_the_row_keeps_its_ratio_without_a_usable_column(case, caplog):
    """No solver, and no warning, under the thin relation, on the first iteration, for a
    transparent struct, and after a transparent row, also outside the init stage."""
    atmos_o = Atmos_t()
    atmos_o.column_profile = ([1.0], [900.0])
    atmos_o._atm = SimpleNamespace(transparent=case == 'transparent')
    config = _config('thin' if case == 'thin' else 'column')
    rows = {'first-iteration': None, 'transparent-row': _rows(0.01)}.get(case, _rows())
    solver = C.column_mass_solver(atmos_o, config, {}, {}, rows, init_stage=False)
    assert solver is None and caplog.text == ''
    # Control: a column with a converged profile gives one
    atmos_o._atm = SimpleNamespace(transparent=False)
    assert callable(C.column_mass_solver(atmos_o, _config(), {}, {}, _rows(), init_stage=False))


@pytest.mark.parametrize('resume', [False, True], ids=['never-converged', 'resume-no-file'])
def test_a_run_without_a_converged_column_warns_and_then_stops(resume, tmp_path, caplog):
    """The init stage goes on with a thin shell and says so. After it the run stops with status
    22, the atmosphere failure, because the pressure of a thin shell would be wrong."""
    call = (Atmos_t(), _config(resume=resume), {'output': str(tmp_path)}, {}, _rows())
    assert C.column_mass_solver(*call, init_stage=True) is None
    assert 'no converged AGNI column' in caplog.text
    with (
        patch.object(C, 'UpdateStatusfile') as status,
        pytest.raises(RuntimeError, match='no converged AGNI column'),
    ):
        C.column_mass_solver(*call, init_stage=False)
    status.assert_called_once_with({'output': str(tmp_path)}, 22)


@pytest.mark.physics_invariant
def test_the_share_of_cut_off_layers_is_found_and_warned_about(caplog):
    """Three layers with half steps of 0.25, 0.5 and 0.1 radii from the top, at a limit of 1
    radius. The middle one is at the limit, so it and the one above count, and nothing beyond
    the Hill radius does. A higher limit leaves no cut-off layer."""
    edges = np.array([2.7, 2.2, 1.2, 1.0]) * R_INT
    centres = np.array([2.45, 1.7, 1.1]) * R_INT
    atmos = _struct(edges, [1.0, 2.0, 50.0], r=centres, hydrograv_maxdr=R_INT, hill_radius=FAR)
    layers = np.array([1.0, 2.0, 50.0]) * -np.diff((edges / R_INT) ** 3)
    share = C.capped_mass_share(atmos, FAR)
    assert share == pytest.approx(layers[:2].sum() / layers.sum(), rel=1e-9)
    assert 0.3 < share < 0.6
    assert C.capped_mass_share(atmos, 1.2 * R_INT) == pytest.approx(0.0, abs=1e-12)
    C.warn_capped_column(atmos)
    assert 'hydrograv_maxdr' in caplog.text
    caplog.clear()
    atmos.hydrograv_maxdr = 3.0 * R_INT
    C.warn_capped_column(atmos)
    assert C.capped_mass_share(atmos, FAR) == pytest.approx(0.0, abs=1e-12)
    assert caplog.text == ''
