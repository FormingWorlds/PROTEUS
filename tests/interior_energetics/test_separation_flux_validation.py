"""
Validation of the separation flux of Aragog between 2 cells of a coupled run.

Invariant: the heat flux between 2 cells is the lowest value of the flux law between their melt
fractions where the upper cell holds more melt, else the highest. The tool that stores the data:
``tools/verification/separation_flux/two_cells.py``. The stored runs:
``test_separation_flux_runs.py``. See
``docs/Validation/interior_energetics/separation_flux.md``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(60)]

_ROOT = Path(__file__).parents[2]
DATA = _ROOT / 'tests' / 'data' / 'separation_flux'
CONFIG = _ROOT / 'tools' / 'verification' / 'separation_flux' / 'cold.toml'
# Lowest value of the heat-flux law of the NumPy path of Aragog at 16,385 melt fractions between
# the 2 cells, for the states at 39,392 and 39,655 yr [W/m^2]; and their melt fractions.
DEPOSIT_FLUX = (1649.8816, 1582.4343)
DEPOSIT_CELLS = ((0.7979462114, 0.9119755677), (0.7933795267, 0.9077972276))
# Lower and upper melt fraction of cells on 1 side of the peak of the law, at about 0.852.
ONE_SIDE = ((0.70, 0.80), (0.80, 0.75), (0.88, 0.94), (0.95, 0.90))


@pytest.fixture
def deposit(tmp_path, monkeypatch):
    """Write the stored tables in the SPIDER layout, and return their equation of state on the
    JAX path of Aragog with the 2 stored states."""
    pytest.importorskip('jax')
    from aragog.jax.eos import EntropyEOS_JAX

    monkeypatch.setenv('ARAGOG_TABLE_CACHE_DIR', str(tmp_path / 'cache'))

    def write(name, shape, scale, *columns):
        header = '\n'.join([f'5 {shape}', 'P', 'S', 'value', ' '.join(map(str, scale))])
        np.savetxt(tmp_path / name, np.column_stack(columns), fmt='%.17g', header=header)

    with np.load(DATA / 'two_cells.npz') as data:
        for table in {k.removesuffix('.values') for k in data.files if k.endswith('.values')}:
            P, S, values = (data[f'{table}.{k}'] for k in ('P', 'S', 'values'))
            grid = map(np.ravel, np.meshgrid(P / 1e9, S))
            shape = f'{P.size} {S.size}'
            write(f'{table}.dat', shape, (1e9, 1.0, 1.0), *grid, values.T.ravel())
        for curve in ('solidus', 'liquidus'):
            P, S = data[f'{curve}.P'], data[f'{curve}.S']
            write(f'{curve}_P-S.dat', P.size, (1e9, 1.0), P / 1e9, S)
        return EntropyEOS_JAX(tmp_path), data['states']


def _two_cell_problem(eos):
    """Function of a stored state and the melt fractions of its lower and upper cell. It returns
    the heat flux [W/m^2] that separation adds in Aragog at the 3 faces, with the phase parameters
    of the configuration of the run and the peak that a solve stores, and the flux law of the node
    [W/m^2] at the melt fractions ``x``."""
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    from aragog.jax.phase import (
        MeshArrays,
        compute_fluxes,
        evaluate_phase,
        separation_law,
        with_separation_peak,
    )

    from proteus.config import read_config_object
    from proteus.interior_energetics.aragog_phase import build_jax_phase_params

    params = build_jax_phase_params(read_config_object(CONFIG))
    without = eqx.tree_at(lambda p: p.grav_sep, params, 0.0)

    @jax.jit
    def evaluate(state, melt, x):
        P_node, gravity, P_cells = state[1], state[2], state[3:5]
        cell_width = 4.0e4  # m
        radii = 6.0e6 + cell_width * jnp.arange(3.0)
        slope = jnp.array([[-1.0, 1.0]] * 3) / cell_width
        mesh = MeshArrays(
            d_dr_matrix=slope,
            quantity_matrix=jnp.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]]),
            area=4.0 * jnp.pi * radii**2,
            volume=4.0 / 3.0 * jnp.pi * jnp.diff(radii**3),
            radii_basic=radii,
            mixing_length=jnp.zeros(3),
            mixing_length_sq=jnp.zeros(3),
            mixing_length_cu=jnp.zeros(3),
            radii_stag=radii[:2] + 0.5 * cell_width,
            P_stag=P_cells,
            P_basic=jnp.stack([P_cells[0], P_node, P_cells[1]]),
            gravity=jnp.full(3, gravity),
            dP_dr_basic=slope @ P_cells,
        )
        solidus, liquidus = eos.solidus_entropy(P_cells), eos.liquidus_entropy(P_cells)
        entropy = solidus + melt * (liquidus - solidus)
        mesh = with_separation_peak(mesh, eos, params)
        heat, heat_without = (
            compute_fluxes(entropy, 0.0, eos, p, mesh, jnp.zeros(2)).heat_flux
            for p in (params, without)
        )
        node = P_node[None]
        middle = 0.5 * (eos.solidus_entropy(node) + eos.liquidus_entropy(node))
        latent_heat = evaluate_phase(eos, params, node, middle).latent_heat
        law = separation_law(eos, params, mesh)(x[:, None])[:, 0]
        return heat - heat_without, law * latent_heat

    return lambda state, melt, x: tuple(
        np.asarray(v) for v in evaluate(state, jnp.asarray(melt), x)
    )


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_flux_at_the_deposit_is_the_solution_of_the_two_cell_problem(
    deposit, validation_plot
):
    """At the top of a mush of 2 stored states the heat flux of Aragog equals the lowest value of
    the flux law between the 2 cells to 0.1 W/m^2; the law at the mean melt fraction gives over
    300 W/m^2 more. With the melt fractions of the 2 cells exchanged it equals the highest value,
    over 300 W/m^2 above the law at both cells. For 2 cells on the same side of the peak it equals
    the lowest or highest value too, over 100 W/m^2 from the law at the other cell. With a clear
    upper cell it is 0, although the law at the lower cell stays above 1 kW/m^2. The heat flux at
    the 2 outer faces is exactly the one without separation."""
    eos, states = deposit
    flux = _two_cell_problem(eos)
    for state, expected, cells in zip(states, DEPOSIT_FLUX, DEPOSIT_CELLS, strict=True):
        solidus, liquidus = (
            np.asarray(curve(state[3:5]))
            for curve in (eos.solidus_entropy, eos.liquidus_entropy)
        )
        melt = (state[5:7] - solidus) / (liquidus - solidus)
        assert melt == pytest.approx(cells, abs=1e-9)
        between = np.linspace(*melt, 16385)
        found, law = flux(state, melt, between)
        assert found[1] == pytest.approx(expected, abs=0.1)
        at_mean = law[law.size // 2]
        assert at_mean > expected + 300.0
        exchanged, _ = flux(state, melt[::-1], between)
        assert exchanged[1] == pytest.approx(law.max(), abs=0.1)
        assert law.max() > max(law[0], law[-1]) + 300.0
        assert law.max() - at_mean > 0.1
        assert not found[[0, 2]].any() and not exchanged[[0, 2]].any()
        for pair in ONE_SIDE:
            one_side, part = flux(state, pair, np.linspace(*pair, 16385))
            solution = part.min() if pair[0] < pair[1] else part.max()
            assert one_side[1] == pytest.approx(solution, abs=0.1)
            assert not one_side[[0, 2]].any()
            assert abs(part[0] - part[-1]) > 100.0
        clear, _ = flux(state, [melt[0], 1.0 + 1e-3], between)
        assert not clear.any()
        assert law[0] > 1000.0
    grid = np.linspace(0.6, 1.0, 161)
    curve = flux(state, melt, np.resize(grid, between.size))[1][: grid.size]  # 1 compilation

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.6, 3.9))
        ax.plot(grid, curve, color='C0', label='flux law at the face')
        ax.axhline(expected, ls='--', lw=1, color='C2', label='2-cell solution')
        ax.plot(melt, law[[0, -1]], 'o', ms=9, mfc='none', color='C1', label='the 2 cells')
        ax.plot(melt.mean(), at_mean, 's', mfc='none', color='C4', label='flux at the mean')
        ax.plot(melt[:1], found[1:2], 'x', ms=7, mew=2, color='C3', label='Aragog')
        ax.set_xlabel('melt fraction')
        ax.set_ylabel('heat flux [W m$^{-2}$]')
        ax.set_ylim(top=2300.0)
        ax.legend(loc='center left', bbox_to_anchor=(1.01, 0.5))
        fig.tight_layout()
        return fig

    validation_plot(figure, 'interior_energetics_separation_flux_deposit')
