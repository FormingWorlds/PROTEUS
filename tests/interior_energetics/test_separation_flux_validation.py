"""
Validation of the separation flux of Aragog on states and runs of PROTEUS.

Invariants: the flux between a mush and the cell above it is the lowest value of the flux law
between their 2 melt fractions, and separation never heats the clear magma above a mush. The
tools that store the data: ``tools/verification/separation_flux/``. See
``docs/Validation/interior_energetics/separation_flux.md``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

_ROOT = Path(__file__).parents[2]
_TOOL = _ROOT / 'tools' / 'verification' / 'separation_flux' / 'clear_magma.py'
DATA = _ROOT / 'tests' / 'data' / 'separation_flux'
# Lowest value of the heat-flux law at 16,385 melt fractions between the 2 cells, from a separate
# script, for the states at 39,392 and 39,655 yr [W/m^2]; and the melt fractions of the 2 cells.
DEPOSIT_FLUX = (1649.8816, 1582.4343)
DEPOSIT_CELLS = ((0.7979462114, 0.9119755677), (0.7933795267, 0.9077972276))


@pytest.fixture
def deposit(tmp_path, monkeypatch):
    """Write the stored tables in the SPIDER layout, and return their equation of state on the
    JAX path of Aragog with the 2 stored states."""
    pytest.importorskip('jax')
    from aragog.jax.eos import EntropyEOS_JAX

    monkeypatch.setenv('ARAGOG_TABLE_CACHE_DIR', str(tmp_path / 'cache'))

    def write(name, scale, *columns):
        header = '\n'.join([f'5 {shape}', 'P', 'S', 'value', ' '.join(map(str, scale))])
        np.savetxt(tmp_path / name, np.column_stack(columns), fmt='%.17g', header=header)

    with np.load(DATA / 'two_cells.npz') as data:
        for table in {k[: -len('.values')] for k in data.files if k.endswith('.values')}:
            P, S, values = (data[f'{table}.{k}'] for k in ('P', 'S', 'values'))
            shape = f'{P.size} {S.size}'
            grid = np.meshgrid(P / 1e9, S)
            write(f'{table}.dat', (1e9, 1.0, 1.0), *map(np.ravel, grid), values.T.ravel())
        for curve in ('solidus', 'liquidus'):
            shape = str(data[f'{curve}.P'].size)
            columns = data[f'{curve}.P'] / 1e9, data[f'{curve}.S']
            write(f'{curve}_P-S.dat', (1e9, 1.0), *columns)
        return EntropyEOS_JAX(tmp_path), data['states']


def _deposit_flux(eos, grid):
    """Function of a stored state that returns 4 arrays: the melt fractions of its 2 cells and,
    as heat fluxes at its node [W/m^2], the flux of Aragog between the cells, the flux law at
    the melt fractions ``grid``, and the flux law at the lower cell, the mean and the upper cell."""
    import jax
    import jax.numpy as jnp
    from aragog.jax.phase import PhaseParams, evaluate_phase, separation_law
    from aragog.separation import face_flux, peak_melt_fraction

    params = PhaseParams(
        phi_width=0.2,
        viscosity_solid=1e22,
        viscosity_liquid=1e2,
        k_liquid=4.0,
        matprop_smooth_width=0.01,
        mixing=False,
        grav_sep=True,
        kappah_floor=10.0,
        separation_viscosity='mixture',
        separation_buoyancy='mixture',
        grain_size=1e-3,
        phase_smoothing='tanh',
    )

    @jax.jit
    def evaluate(state):
        node = state[1:2]
        mesh = SimpleNamespace(P_basic=jnp.repeat(state[1], 3), gravity=jnp.repeat(state[2], 3))
        law = separation_law(eos, params, mesh)
        melt = eos.melt_fraction(state[3:5], state[5:7])
        between = face_flux(law, melt[:1], melt[1:], peak_melt_fraction(law, 1, xp=jnp), xp=jnp)
        middle = 0.5 * (eos.solidus_entropy(node) + eos.liquidus_entropy(node))
        latent_heat = evaluate_phase(eos, params, node, middle).latent_heat
        x = jnp.concatenate([grid, jnp.array([melt[0], melt.mean(), melt[1]])])
        flux = law(x[:, None])[:, 0] * latent_heat
        return melt, between * latent_heat, flux[: grid.size], flux[grid.size :]

    return evaluate


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_flux_at_the_deposit_is_the_solution_of_the_two_cell_problem(
    deposit, validation_plot
):
    """At the top of a mush of 2 stored states the flux of Aragog equals the lowest value of
    the flux law between the 2 cells to 0.1 W/m^2; the law at the mean melt fraction gives over
    300 W/m^2 more. With a clear upper cell the lowest value is 0, although the law at the lower
    cell stays above 1 kW/m^2."""
    eos, states = deposit
    grid = np.linspace(0.6, 1.0, 161)
    evaluate = _deposit_flux(eos, grid)
    for state, expected, cells in zip(states, DEPOSIT_FLUX, DEPOSIT_CELLS, strict=True):
        melt, found, law, at_cells = (np.asarray(v) for v in evaluate(state))
        assert melt == pytest.approx(cells, abs=1e-9)
        assert found[0] == pytest.approx(expected, abs=0.1)
        assert at_cells[1] > expected + 300.0
        clear = state.copy()
        clear[6] = eos.liquidus_entropy(state[4:5])[0] + 1.0
        _, flux_clear, _, law_clear = (np.asarray(v) for v in evaluate(clear))
        assert flux_clear[0] == 0.0
        assert law_clear[0] > 1000.0

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.6, 3.9))
        ax.plot(grid, law, color='C0', label='flux law at the face')
        ax.axhline(expected, ls='--', lw=1, color='C2', label='2-cell solution')
        ax.plot(melt, at_cells[::2], 'o', ms=9, mfc='none', color='C1', label='the 2 cells')
        ax.plot(melt.mean(), at_cells[1], 's', mfc='none', color='C4', label='flux at the mean')
        ax.plot(melt[:1], found, 'x', ms=7, mew=2, color='C3', label='Aragog')
        ax.set_xlabel('melt fraction')
        ax.set_ylabel('heat flux [W m$^{-2}$]')
        ax.set_ylim(top=2300.0)
        ax.legend(loc='center left', bbox_to_anchor=(1.01, 0.5))
        fig.tight_layout()
        return fig

    validation_plot(figure, 'interior_energetics_separation_flux_deposit')


def _steps(case):
    """Steps of a stored run, measured by ``steps`` of clear_magma.py."""
    spec = importlib.util.spec_from_file_location('clear_magma_uut', _TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.steps(DATA / 'clear_magma.npz', case)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.parametrize('planet', ['oxidised', 'cold'])
def test_separation_never_heats_the_clear_magma_of_a_coupled_run(planet, validation_plot):
    """In a coupled run the entropy of the clear magma above a mush ends each step at most
    0.1 J/kg/K above its bound, and no face takes a phase out of a cell that lacks it. The
    same run with the flux at the melt fraction of the face takes over 1 kW/m^2 out of such
    cells. After the first step, which adjusts the start state, the entropy of the magma falls in
    each step with the flux of the 2 cells; with the other flux the oxidised magma gains over
    20 J/kg/K in 1 step."""
    cells, face = _steps(f'{planet}_cells'), _steps(f'{planet}_face')
    assert cells.excess.notna().sum() >= 20
    assert cells.excess.max() <= 0.1
    assert not cells.missing.any()
    assert face.missing.max() > 1000.0
    after_the_first = slice(1, None)
    assert cells.rise[after_the_first].max() < 0.0
    if planet == 'oxidised':
        assert face.rise[after_the_first].max() > 20.0

    def figure():
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(3, 1, figsize=(7.6, 7.6), sharex=True)
        labels = (
            ('T_top', 1.0, 'temperature [K]'),
            ('excess', 1.0, 'excess [J kg$^{-1}$ K$^{-1}$]'),
            ('missing', 1e-3, 'missing phase\n[kW m$^{-2}$]'),
        )
        for ax, (column, scale, label) in zip(axes, labels, strict=True):
            ax.plot(cells.time / 1e3, scale * cells[column], label='both cells')
            ax.plot(face.time / 1e3, scale * face[column], '--', label='face state')
            ax.set_ylabel(label)
        axes[1].axhline(0.0, lw=1, alpha=0.6, color=plt.rcParams['text.color'])
        axes[2].set_xlabel('time [kyr]')
        axes[0].legend(loc='center left', bbox_to_anchor=(1.01, 0.5))
        fig.align_ylabels()
        fig.tight_layout()
        return fig

    validation_plot(figure, f'interior_energetics_separation_flux_{planet}')
