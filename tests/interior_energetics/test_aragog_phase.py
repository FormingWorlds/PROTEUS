"""
Unit tests for proteus.interior_energetics.aragog_phase: the single builder
that resolves the aragog phase parameters from a PROTEUS config.

The aragog interior module builds phase parameters at three call sites: the
numpy entropy solver's ``_PhaseMixedParameters``, the JAX CVODE factory's
``PhaseParams`` (both in ``aragog.py``), and the JAX research runner's
``PhaseParams`` (in ``aragog_jax.py``). The numpy and JAX types name their
fields differently, so a configured quantity resolved at one site but
forgotten or cast differently at another drifts silently.

``aragog_phase`` resolves every configured quantity once in
``_phase_params_from_config`` and feeds ``build_mixed_phase_params`` and
``build_jax_phase_params``. These tests pin the anti-drift contract: the
five quantities shared by the numpy and JAX types carry the SAME configured
value at both, and every configured field reaches its site rather than the
aragog library default, so a dropped or re-cast field at any site surfaces
as a test failure.

See also:
- docs/How-to/testing.md
- tests/interior_energetics/test_aragog_jax.py (the runner-site harness)
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

pytest.importorskip('aragog.jax')

from aragog.jax.phase import PhaseParams  # noqa: E402

from proteus.config import read_config_object  # noqa: E402
from proteus.interior_energetics.aragog import AragogRunner  # noqa: E402
from proteus.interior_energetics.aragog_jax import AragogJAXRunner  # noqa: E402
from proteus.interior_energetics.aragog_phase import (  # noqa: E402
    _JAX_PHASE_SMOOTHING_WIDTH,
    _phase_params_from_config,
    build_jax_phase_params,
    build_mixed_phase_params,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

# The JAX flag of each buoyancy mode, as aragog's PhaseParams sets it.
_FLAG = {'mixture': 1.0, 'solid': 0.0}

# Runtime solidus / liquidus paths the numpy builder stores verbatim.
_SOLIDUS = '/data/lookup/solidus.dat'
_LIQUIDUS = '/data/lookup/liquidus.dat'


def _make_full_config(
    *, separation_viscosity: str = 'mixture', separation_buoyancy: str = 'solid'
):
    """Build a mock PROTEUS Config with every field the builder reads.

    The values are discriminating and differ from the aragog library
    defaults, so a field dropped at a call site (falling back to the
    library default) produces a value mismatch rather than a coincidental
    pass. Unlike ``test_aragog_jax._make_config``, this also sets the
    numpy-only mixed-phase and constant-property fields.

    Parameters
    ----------
    separation_viscosity : str
        The gravitational-separation drag viscosity source ('mixture' or
        'melt'), shared by the numpy and JAX types under different
        representations.
    separation_buoyancy : str
        The buoyancy of the separation velocity ('mixture' or 'solid'). The
        default 'solid' differs from the aragog default, so a dropped kwarg
        mismatches.
    """
    config = MagicMock()
    ie = config.interior_energetics
    # Shared between the numpy and JAX phase parameters.
    ie.rfront_loc = 0.37
    ie.rfront_wid = 0.11
    ie.grain_size = 0.023
    ie.spider.matprop_smooth_width = 0.017
    ie.aragog.separation_viscosity = separation_viscosity
    ie.aragog.separation_buoyancy = separation_buoyancy
    ie.aragog.separation_heat = 'interval'
    # Numpy mixed-phase parameters only.
    ie.latent_heat_of_fusion = 4.1e5
    ie.phase_transition_width = 0.019
    ie.const_properties = True
    ie.const_rho = 4123.0
    ie.const_Cp = 1234.0
    ie.const_alpha = 3.3e-5
    ie.const_cond = 4.7
    ie.const_log10visc = 2.3
    ie.const_T_ref = 3456.0
    ie.const_S_ref = 3021.0
    # JAX phase parameters only.
    ie.solid_log10visc = 22.3
    ie.melt_viscosity = 'constant'
    ie.melt_log10visc = 1.7
    ie.solid_cond = 4.3
    ie.melt_cond = 2.9
    # The transport switches and the smoothing selection differ from the
    # aragog PhaseParams defaults (conduction/convection True, grav_sep
    # False, smoothing 'tanh'), so a dropped kwarg falls back to a value
    # that mismatches the assertion.
    ie.trans_conduction = False
    ie.trans_convection = False
    ie.trans_grav_sep = True
    ie.trans_mixing = True
    ie.eddy_diffusivity_thermal = 0.13
    ie.eddy_diffusivity_chemical = 0.07
    ie.kappah_floor = 1.0e-6
    ie.aragog.phase_smoothing = 'cubic_hermite'
    return config


def _make_runner_interior_o(*, spider_eos_dir: str):
    """Build a mock Interior_t the AragogJAXRunner constructor inspects.

    Mirrors ``test_aragog_jax._make_interior_o`` for the numpy-solver BC,
    mesh, and solver attributes read inside ``_build_jax_components``.
    """
    interior_o = SimpleNamespace()
    interior_o._spider_eos_dir = spider_eos_dir
    interior_o.aragog_solver = MagicMock()
    bc_cfg = MagicMock()
    bc_cfg.outer_boundary_condition = 4
    bc_cfg.outer_boundary_value = 0.0
    bc_cfg.surface_flux_slope = None
    bc_cfg.surface_flux_reference_temperature = None
    bc_cfg.emissivity = 1.0
    bc_cfg.equilibrium_temperature = 1500.0
    bc_cfg.inner_boundary_condition = 3
    bc_cfg.inner_boundary_value = 0.0
    bc_cfg.core_heat_capacity = 880.0
    bc_cfg.tfac_core_avg = 1.147
    interior_o.aragog_solver.parameters.boundary_conditions = bc_cfg
    interior_o.aragog_solver.parameters.mesh.core_density = 12000.0
    interior_o.aragog_solver.parameters.solver.start_time = 0.0
    interior_o.aragog_solver.parameters.solver.end_time = 1.0
    interior_o.aragog_solver._S0 = np.linspace(2000.0, 3000.0, 5)
    return interior_o


def test_shared_quantities_match_across_numpy_and_jax():
    """The five config quantities shared by the numpy and JAX phase types
    carry the same configured value at both sites.

    Contract: ``rfront_loc``, ``rfront_wid``, ``grain_size``,
    ``spider.matprop_smooth_width`` and ``aragog.separation_viscosity`` feed
    both ``_PhaseMixedParameters`` and ``PhaseParams`` under different field
    names. The single builder must map the same resolved input to both, so
    the numpy field and the JAX stored attribute reflect one config value.

    Discrimination: the config values differ from the aragog library
    defaults, so a call site that dropped one of these kwargs would fall
    back to the library default and mismatch the other site. The numpy
    ``matprop_smooth_width`` and the JAX ``matprop_smooth_width`` also pin
    the single float cast: a site that skipped the cast on an already-float
    value would still match here, and the separate parity check below over
    the runner site closes the coercion gap.
    """
    config = _make_full_config()
    ie = config.interior_energetics
    numpy_params = build_mixed_phase_params(config, _SOLIDUS, _LIQUIDUS)
    jax_params = build_jax_phase_params(config)

    assert numpy_params.rheological_transition_melt_fraction == pytest.approx(ie.rfront_loc)
    assert jax_params.phi_rheo == pytest.approx(ie.rfront_loc)
    assert numpy_params.rheological_transition_width == pytest.approx(ie.rfront_wid)
    assert jax_params.phi_width == pytest.approx(ie.rfront_wid)
    assert numpy_params.grain_size == pytest.approx(ie.grain_size)
    assert jax_params.grain_size == pytest.approx(ie.grain_size)
    assert numpy_params.matprop_smooth_width == pytest.approx(ie.spider.matprop_smooth_width)
    assert jax_params.matprop_smooth_width == pytest.approx(ie.spider.matprop_smooth_width)


def test_default_rfront_loc_reaches_both_phase_types(config_minimal):
    """The rfront_loc default reaches the numpy and JAX aragog phase parameters.

    input/minimal.toml sets no rfront_loc, so the parsed value is the Interior default
    (0.4). Both phase types carry it as the rheological transition, an explicit value
    still overrides it, and a value of 1 is rejected before it reaches a builder.
    """
    config = read_config_object(config_minimal)
    mixed = build_mixed_phase_params(config, 'solidus.dat', 'liquidus.dat')
    assert mixed.rheological_transition_melt_fraction == pytest.approx(0.4, abs=1e-12)
    assert build_jax_phase_params(config).phi_rheo == pytest.approx(0.4, abs=1e-12)
    config.interior_energetics.rfront_loc = 0.3
    assert build_jax_phase_params(config).phi_rheo == pytest.approx(0.3, abs=1e-12)
    with pytest.raises(ValueError, match='rfront_loc'):
        config.interior_energetics.rfront_loc = 1.0


@pytest.mark.parametrize(
    ('separation_viscosity', 'expected_mixture_flag'),
    [('mixture', 1.0), ('melt', 0.0)],
)
def test_separation_viscosity_shared_across_sites(separation_viscosity, expected_mixture_flag):
    """The separation-viscosity source reaches the numpy string field and
    the JAX flag from one config value.

    Contract: the numpy type stores ``separation_viscosity`` as the string,
    the JAX type stores it as the ``separation_viscosity_mixture`` flag
    (1.0 for 'mixture', 0.0 for 'melt'). The builder feeds both from
    ``config.interior_energetics.aragog.separation_viscosity``.

    Discrimination: the aragog library default is 'melt', so the 'mixture'
    case fails at either site if the kwarg is dropped there, while the
    'melt' case would pass by coincidence. Parametrizing over both values
    catches a drop at either site regardless of the default.
    """
    config = _make_full_config(separation_viscosity=separation_viscosity)
    numpy_params = build_mixed_phase_params(config, _SOLIDUS, _LIQUIDUS)
    jax_params = build_jax_phase_params(config)

    assert numpy_params.separation_viscosity == separation_viscosity
    assert jax_params.separation_viscosity_mixture == pytest.approx(expected_mixture_flag)


@pytest.mark.parametrize(
    ('separation_buoyancy', 'expected_mixture_flag'),
    [('mixture', 1.0), ('solid', 0.0)],
)
def test_separation_buoyancy_shared_across_sites(separation_buoyancy, expected_mixture_flag):
    """One config value sets the numpy string field and the JAX flag of the separation buoyancy.

    Both values run, so a kwarg dropped at either site fails whichever the aragog default is.
    """
    config = _make_full_config(separation_buoyancy=separation_buoyancy)
    assert _phase_params_from_config(config).separation_buoyancy == separation_buoyancy
    assert build_mixed_phase_params(config, _SOLIDUS, _LIQUIDUS).separation_buoyancy == (
        separation_buoyancy
    )
    assert build_jax_phase_params(config).separation_buoyancy_mixture == pytest.approx(
        expected_mixture_flag, abs=0.0
    )


class _EndMemberEOS:
    """Fixed phase-boundary densities [kg m-3] for the JAX separation velocity."""

    def _lookup_at_phase_boundary(self, prop, pressure, phase):
        import jax.numpy as jnp

        return jnp.full(jnp.shape(pressure), {'solid': 4000.0, 'melt': 3600.0}[phase])


@pytest.mark.physics_invariant
@pytest.mark.parametrize('porosity', [0.02, 0.3, 0.4])
def test_the_built_jax_buoyancy_puts_one_minus_porosity_on_the_matrix_regimes(porosity):
    """With the JAX parameters built from a config, the separation velocity under 'solid' over
    'mixture' is 1 / (1 - phi) in the Blake-Kozeny-Carman and Rumpf-Gupte regimes (McKenzie 1984,
    Eq. 3.7, against Abe 1995, Eq. 40).

    The Stokes term, which keeps no factor, moves the ratio by under 1e-5 up to phi = 0.4, so the
    ratio is the factor alone; a dropped field gives 1, which fails by phi.
    """
    import jax.numpy as jnp
    from aragog.jax.phase import relative_velocity

    def velocity(mode):
        params = build_jax_phase_params(_make_full_config(separation_buoyancy=mode))
        n = jnp.ones(1)
        return float(
            relative_velocity(
                _EndMemberEOS(),
                params,
                1.0e10 * n,
                (4000.0 - porosity * 400.0) * n,
                0.5 * n,
                9.8 * n,
                1.0e3 * n,
            )[0]
        )

    solid, mixture = velocity('solid'), velocity('mixture')
    assert mixture > 0.0 and solid > mixture
    # The soft clip of the JAX porosity (width 1e-3) moves phi by under 1e-5 here.
    assert solid / mixture == pytest.approx(1.0 / (1.0 - porosity), rel=1e-4)


def _solver(staggered, basic=None):
    """A numpy solver after initialize(), its phase evaluators in the given buoyancy modes."""
    return SimpleNamespace(
        state=SimpleNamespace(
            phase_staggered=SimpleNamespace(_separation_buoyancy=staggered),
            phase_basic=SimpleNamespace(_separation_buoyancy=basic or staggered),
        )
    )


@pytest.mark.parametrize('mode', ['mixture', 'solid'])
def test_a_solver_in_the_config_mode_passes_the_check(mode):
    """The check returns quietly when every site carries the configured mode."""
    from proteus.interior_energetics.aragog_phase import check_solver_buoyancy

    config = _make_full_config(separation_buoyancy=mode)
    flag = {'mixture': 1.0, 'solid': 0.0}[mode]
    assert check_solver_buoyancy(config, solver=_solver(mode)) is None
    jax_params = SimpleNamespace(separation_buoyancy_mixture=flag)
    assert check_solver_buoyancy(config, jax_params=jax_params) is None


@pytest.mark.parametrize(
    ('solver', 'jax_flag', 'site', 'got'),
    [
        (_solver('mixture'), None, 'numpy', "'mixture'"),
        (_solver('solid', basic='mixture'), None, 'numpy', "'mixture'"),
        (_solver('mixture', basic='solid'), None, 'numpy', "'mixture'"),
        (None, 1.0, 'jax', "'mixture'"),
    ],
    ids=[
        'numpy_swapped',
        'numpy_basic_nodes_swapped',
        'numpy_staggered_nodes_swapped',
        'jax_swapped',
    ],
)
def test_a_solver_in_another_mode_stops_the_run(solver, jax_flag, site, got):
    """A built solver whose buoyancy differs from the config raises, naming the field, the site and
    both values, so an ignored or swapped field cannot run on silently."""
    from proteus.interior_energetics.aragog_phase import (
        BuoyancyMismatchError,
        check_solver_buoyancy,
    )

    config = _make_full_config(separation_buoyancy='solid')
    jax_params = (
        None if jax_flag is None else SimpleNamespace(separation_buoyancy_mixture=jax_flag)
    )
    with pytest.raises(BuoyancyMismatchError) as err:
        check_solver_buoyancy(config, solver=solver, jax_params=jax_params)
    msg = str(err.value)
    assert 'interior_energetics.aragog.separation_buoyancy' in msg
    assert "is 'solid'" in msg and f'{site} aragog solver' in msg and got in msg


def test_the_check_reads_the_evaluators_aragog_builds():
    """The check reads the buoyancy of real aragog phase evaluators, not stand-ins with its own
    attribute names, so a rename in aragog fails here and not first in a run."""
    from aragog.eos.entropy_phase import EntropyPhaseEvaluator

    from proteus.interior_energetics.aragog_phase import (
        BuoyancyMismatchError,
        check_solver_buoyancy,
    )

    def solver(mode):
        ph = EntropyPhaseEvaluator(None, 9.8, separation_buoyancy=mode)
        return SimpleNamespace(state=SimpleNamespace(phase_staggered=ph, phase_basic=ph))

    config = _make_full_config(separation_buoyancy='solid')
    assert check_solver_buoyancy(config, solver=solver('solid')) is None
    with pytest.raises(BuoyancyMismatchError, match="uses 'mixture'"):
        check_solver_buoyancy(config, solver=solver('mixture'))


def test_a_check_with_nothing_to_check_is_refused():
    """A call that passes neither a solver nor JAX parameters would check nothing; it raises."""
    from proteus.interior_energetics.aragog_phase import check_solver_buoyancy

    with pytest.raises(ValueError, match='solver or jax_params'):
        check_solver_buoyancy(_make_full_config())
    assert check_solver_buoyancy(_make_full_config(), solver=_solver('solid')) is None


@pytest.mark.parametrize(
    ('flag', 'mode'), [(0.9, 'mixture'), (0.51, 'mixture'), (0.5, 'solid'), (0.4, 'solid')]
)
def test_the_jax_flag_is_read_as_aragog_reads_it(flag, mode):
    """aragog takes the JAX flag above 0.5 as 'mixture'; the check decodes it the same way."""
    from proteus.interior_energetics.aragog_phase import (
        BuoyancyMismatchError,
        check_solver_buoyancy,
    )

    params = SimpleNamespace(separation_buoyancy_mixture=flag)
    other = 'solid' if mode == 'mixture' else 'mixture'
    assert (
        check_solver_buoyancy(_make_full_config(separation_buoyancy=mode), jax_params=params)
        is None
    )
    with pytest.raises(BuoyancyMismatchError):
        check_solver_buoyancy(_make_full_config(separation_buoyancy=other), jax_params=params)


def test_the_research_runner_stops_on_jax_params_in_another_buoyancy(tmp_path):
    """The diffrax research runner checks the JAX parameters it builds, as the CVODE factory does."""
    from proteus.interior_energetics.aragog_phase import BuoyancyMismatchError

    config = _make_full_config(separation_buoyancy='solid')
    interior_o = _make_runner_interior_o(spider_eos_dir=str(tmp_path))
    runner = object.__new__(AragogJAXRunner)
    runner.aragog_solver = interior_o.aragog_solver
    with (
        patch('aragog.jax.eos.EntropyEOS_JAX', return_value=MagicMock()),
        patch(
            'proteus.interior_energetics.aragog_jax.build_jax_phase_params',
            return_value=SimpleNamespace(separation_buoyancy_mixture=1.0),
        ),
        pytest.raises(BuoyancyMismatchError, match="is 'solid'"),
    ):
        runner._build_jax_components(config, interior_o)
    assert not any(hasattr(interior_o, k) for k in ('_jax_eos', '_jax_params', '_jax_bc'))


@pytest.mark.parametrize('heat', ['phase', 'interval'])
def test_jax_only_fields_carry_configured_values(heat):
    """Every JAX-only configured field reaches the JAX ``PhaseParams``
    stored attribute rather than the aragog library default.

    Contract: the JAX type carries viscosities (as base-10 logarithms),
    conductivities, the transport switches, the eddy diffusivities, the
    mixing-length floor, and the phase-smoothing selection. A field dropped
    at the JAX builder falls back to the library default.

    Discrimination: the config values differ from the aragog library
    defaults (conduction and convection True, grav_sep False, smoothing
    'tanh'), so a dropped field falls back to a value that mismatches the
    assertion. The transport switches are configured False, False, True, so
    the stored flags read 0.0, 0.0, 1.0; the smoothing is 'cubic_hermite', so
    ``phase_smoothing_tanh`` reads 0.0. ``phase_smoothing_width`` is a
    hardcoded builder constant that happens to equal the aragog library
    default, so a value check on the returned object would pass even with the
    keyword dropped from the constructor call. A spy on ``PhaseParams`` itself captures the exact keyword
    arguments the builder passes in, so a dropped keyword surfaces as a
    missing dict key rather than a coincidentally matching default.
    """
    config = _make_full_config()
    ie = config.interior_energetics
    ie.aragog.separation_heat = heat

    real_phase_params = PhaseParams
    captured_kwargs = []

    def _spy(**kwargs):
        captured_kwargs.append(kwargs)
        return real_phase_params(**kwargs)

    with patch('aragog.jax.phase.PhaseParams', side_effect=_spy):
        jax_params = build_jax_phase_params(config)

    assert jax_params.log10_visc_solid == pytest.approx(ie.solid_log10visc)
    assert jax_params.log10_visc_liquid == pytest.approx(ie.melt_log10visc)
    assert jax_params.k_solid == pytest.approx(ie.solid_cond)
    assert jax_params.k_liquid == pytest.approx(ie.melt_cond)
    assert jax_params.eddy_diff_thermal == pytest.approx(ie.eddy_diffusivity_thermal)
    assert jax_params.eddy_diff_chemical == pytest.approx(ie.eddy_diffusivity_chemical)
    assert jax_params.kappah_floor == pytest.approx(ie.kappah_floor)
    assert jax_params.separation_heat == heat
    assert jax_params.phase_smoothing_tanh == pytest.approx(0.0)
    assert float(jax_params.conduction) == pytest.approx(0.0)
    assert float(jax_params.convection) == pytest.approx(0.0)
    assert float(jax_params.grav_sep) == pytest.approx(1.0)
    assert float(jax_params.mixing) == pytest.approx(1.0)

    assert captured_kwargs, 'PhaseParams was not constructed by the builder'
    call_kwargs = captured_kwargs[0]
    assert call_kwargs['phase_smoothing_width'] == pytest.approx(_JAX_PHASE_SMOOTHING_WIDTH)
    assert 'bottom_up_grav_sep' not in call_kwargs  # Aragog decides


@pytest.mark.parametrize('mode', ['constant', 'mgsio3'])
def test_both_parameter_sets_carry_the_melt_viscosity_option(mode):
    """The option reaches the NumPy and the JAX parameters of Aragog under the same name."""
    config = _make_full_config()
    config.interior_energetics.const_properties = False
    config.interior_energetics.melt_viscosity = mode
    assert build_mixed_phase_params(config, 'sol', 'liq').melt_viscosity == mode
    assert build_jax_phase_params(config).melt_viscosity == mode


def test_numpy_only_fields_carry_configured_values():
    """Every numpy-only configured field reaches the ``_PhaseMixedParameters``
    field rather than the aragog library default.

    Contract: the numpy type carries the latent heat, the phase-transition
    width, and the constant-property block. ``cp_blend`` is intentionally
    NOT wired by PROTEUS, so it must stay at the aragog library default
    'latent'; wiring it would be an out-of-scope schema change.

    Discrimination: the config values differ from the library defaults, so
    a dropped field surfaces as a value mismatch. ``cp_blend`` is asserted
    to equal the library default, so a builder that started forwarding it
    from a non-existent config field would fail here.
    """
    config = _make_full_config()
    ie = config.interior_energetics
    numpy_params = build_mixed_phase_params(config, _SOLIDUS, _LIQUIDUS)

    assert numpy_params.latent_heat_of_fusion == pytest.approx(ie.latent_heat_of_fusion)
    assert numpy_params.phase_transition_width == pytest.approx(ie.phase_transition_width)
    assert numpy_params.const_properties is True
    assert numpy_params.const_rho == pytest.approx(ie.const_rho)
    assert numpy_params.const_Cp == pytest.approx(ie.const_Cp)
    assert numpy_params.const_alpha == pytest.approx(ie.const_alpha)
    assert numpy_params.const_cond == pytest.approx(ie.const_cond)
    assert numpy_params.const_log10visc == pytest.approx(ie.const_log10visc)
    assert numpy_params.const_T_ref == pytest.approx(ie.const_T_ref)
    assert numpy_params.const_S_ref == pytest.approx(ie.const_S_ref)
    assert numpy_params.solidus == _SOLIDUS
    assert numpy_params.liquidus == _LIQUIDUS
    assert numpy_params.phase == 'mixed'
    assert numpy_params.cp_blend == 'latent'


def test_kappah_floor_cast_once_is_float():
    """The mixing-length floor is cast to a Python float once in the shared
    resolver, so both JAX sites store an identical float.

    Contract: ``_phase_params_from_config`` casts ``kappah_floor`` with
    ``float`` so the CVODE factory and the research runner, which both call
    ``build_jax_phase_params``, receive one value. Before the shared
    builder, the factory cast the floor and the runner did not, so an int
    or numpy-scalar config value could store two different Python types.

    Discrimination: the config value is a ``numpy.float64``, which is a
    subclass of ``float``, so an ``isinstance`` check cannot tell a resolver
    that forwards the raw scalar from one that casts it. The test asserts the
    resolved input is exactly a Python ``float`` with ``type(...) is float``,
    so a dropped ``float`` cast, which leaves a ``numpy.float64``, fails here.
    """
    config = _make_full_config()
    config.interior_energetics.kappah_floor = np.float64(1.0e-6)
    inputs = _phase_params_from_config(config)

    assert type(inputs.kappah_floor) is float
    assert inputs.kappah_floor == pytest.approx(config.interior_energetics.kappah_floor)


def test_runner_site_delegates_to_the_shared_jax_builder(tmp_path):
    """The JAX research runner delegates to ``build_jax_phase_params`` and
    stores the builder's own return object.

    Contract: ``AragogJAXRunner._build_jax_components`` sets
    ``interior_o._jax_params = build_jax_phase_params(config)``. This test
    drives the real constructor (with the heavy EOS and mesh construction
    mocked) and spies on the builder at the runner's import site.

    Discrimination: a spy wraps the real builder, so the runner still gets a
    valid ``PhaseParams`` while the test records the call. It asserts the
    builder is called once with the config object, and that the stored
    ``interior_o._jax_params`` IS the object the builder returned. A
    regression that re-inlined ``PhaseParams(...)`` at the runner never calls
    the patched builder, so the spy stays uncalled and the test fails; value
    parity alone could not tell an inline constructor from a delegation.
    """
    config = _make_full_config()
    interior_o = _make_runner_interior_o(spider_eos_dir=str(tmp_path))

    # Wrap the real builder so the runner still receives a valid PhaseParams
    # while the spy records the exact object returned.
    real_builder = build_jax_phase_params
    captured = []

    def _spy(cfg):
        result = real_builder(cfg)
        captured.append(result)
        return result

    with (
        patch(
            'proteus.interior_energetics.aragog_jax.build_jax_phase_params',
            side_effect=_spy,
        ) as mock_builder,
        patch('aragog.jax.eos.EntropyEOS_JAX', return_value=MagicMock()),
        patch.object(AragogJAXRunner, '_build_mesh_arrays', return_value=MagicMock()),
    ):
        AragogJAXRunner(config, {'output': str(tmp_path)}, {}, None, interior_o)

    mock_builder.assert_called_once_with(config)
    assert captured, 'the shared JAX builder was not called at the runner site'
    assert interior_o._jax_params is captured[0]


def test_cvode_factory_site_delegates_to_the_shared_jax_builder(tmp_path):
    """The JAX CVODE factory installer resolves its phase parameters through
    ``build_jax_phase_params``, not an inline ``PhaseParams``.

    Contract: ``AragogRunner._maybe_install_jax_cvode_factory``, active only
    for backend='jax', calls ``build_jax_phase_params(config)`` to build the
    factory's phase pytree. This test spies on that builder while the
    installer runs against a mock solver, with the heavy entropy-EOS load and
    the mesh conversion patched out.

    Discrimination: the spy asserts the builder is called once with the
    config object. A regression that re-inlined ``PhaseParams(...)`` at this
    site never calls the patched builder, so the spy stays uncalled and the
    test fails; the builder call happens before the mesh conversion, so the
    patched mesh keeps the installer on its success path.
    """
    config = _make_full_config()
    config.interior_energetics.aragog.backend = 'jax'
    interior_o = _make_runner_interior_o(spider_eos_dir=str(tmp_path))

    with (
        patch(
            'proteus.interior_energetics.aragog._cached_entropy_eos_jax',
            return_value=MagicMock(),
        ),
        patch('aragog.jax.phase.MeshArrays.from_numpy_mesh', return_value=MagicMock()),
        patch(
            'proteus.interior_energetics.aragog.build_jax_phase_params',
            return_value=MagicMock(
                separation_buoyancy_mixture=_FLAG[
                    config.interior_energetics.aragog.separation_buoyancy
                ]
            ),
        ) as mock_builder,
    ):
        AragogRunner._maybe_install_jax_cvode_factory(config, interior_o)

    mock_builder.assert_called_once_with(config)


def test_cvode_factory_stops_on_jax_params_in_another_buoyancy(tmp_path, monkeypatch):
    """JAX parameters in another buoyancy mode than the config raise from the installer outside
    the nightly too, instead of the warning and the finite-difference fallback that other install
    failures take; no factory is installed or cleared."""
    from proteus.interior_energetics.aragog_phase import BuoyancyMismatchError

    monkeypatch.delenv('PROTEUS_CI_NIGHTLY', raising=False)
    config = _make_full_config(separation_buoyancy='solid')
    config.interior_energetics.aragog.backend = 'jax'
    interior_o = _make_runner_interior_o(spider_eos_dir=str(tmp_path))
    with (
        patch(
            'proteus.interior_energetics.aragog._cached_entropy_eos_jax',
            return_value=MagicMock(),
        ),
        patch(
            'proteus.interior_energetics.aragog.build_jax_phase_params',
            return_value=SimpleNamespace(separation_buoyancy_mixture=1.0),
        ),
        pytest.raises(
            BuoyancyMismatchError, match="is 'solid', but the jax aragog solver uses 'mixture'"
        ),
    ):
        AragogRunner._maybe_install_jax_cvode_factory(config, interior_o)
    interior_o.aragog_solver.set_jax_cvode_factory.assert_not_called()


@pytest.mark.parametrize('spider_eos_dir', ['', 'missing'])
def test_cvode_factory_reads_the_setup_solver_fallback_tables(tmp_path, spider_eos_dir):
    """With no usable ``_spider_eos_dir`` the JAX EOS is read from
    ``outdir/data/spider_eos``, the directory ``setup_solver`` falls back to.
    """
    config = _make_full_config()
    config.interior_energetics.aragog.backend = 'jax'
    eos_dir = str(tmp_path / spider_eos_dir) if spider_eos_dir else ''
    interior_o = _make_runner_interior_o(spider_eos_dir=eos_dir)

    with (
        patch(
            'proteus.interior_energetics.aragog._cached_entropy_eos_jax',
            return_value=MagicMock(),
        ) as mock_eos,
        patch('aragog.jax.phase.MeshArrays.from_numpy_mesh', return_value=MagicMock()),
        patch(
            'proteus.interior_energetics.aragog.build_jax_phase_params',
            return_value=MagicMock(
                separation_buoyancy_mixture=_FLAG[
                    config.interior_energetics.aragog.separation_buoyancy
                ]
            ),
        ),
        patch(
            'aragog.solver.cvode_jax.build_jax_rhs_and_jacobian',
            return_value=(MagicMock(), MagicMock(), MagicMock()),
        ),
    ):
        AragogRunner._maybe_install_jax_cvode_factory(config, interior_o, str(tmp_path))
        factory = interior_o.aragog_solver.set_jax_cvode_factory.call_args[0][0]
        factory(MagicMock(), 'energy_balance')

    # Both install-time verification and factory invocation read the fallback directory.
    assert mock_eos.call_count == 2
    for call in mock_eos.call_args_list:
        assert call.args[0] == str(tmp_path / 'data' / 'spider_eos')
        assert call.args[0] != eos_dir


def test_cvode_factory_reads_live_spider_eos_dir_on_each_call(tmp_path):
    """When _spider_eos_dir updates after install, factory invocations resolve
    the live directory rather than the install-time directory.
    """
    config = _make_full_config()
    config.interior_energetics.aragog.backend = 'jax'
    dir1 = tmp_path / 'eos_initial'
    dir2 = tmp_path / 'eos_regenerated'
    dir1.mkdir()
    dir2.mkdir()
    interior_o = _make_runner_interior_o(spider_eos_dir=str(dir1))

    with (
        patch(
            'proteus.interior_energetics.aragog._cached_entropy_eos_jax',
            return_value=MagicMock(),
        ) as mock_eos,
        patch('aragog.jax.phase.MeshArrays.from_numpy_mesh', return_value=MagicMock()),
        patch(
            'proteus.interior_energetics.aragog.build_jax_phase_params',
            return_value=MagicMock(
                separation_buoyancy_mixture=_FLAG[
                    config.interior_energetics.aragog.separation_buoyancy
                ]
            ),
        ),
        patch(
            'aragog.solver.cvode_jax.build_jax_rhs_and_jacobian',
            return_value=(MagicMock(), MagicMock(), MagicMock()),
        ),
    ):
        AragogRunner._maybe_install_jax_cvode_factory(config, interior_o, str(tmp_path))
        factory = interior_o.aragog_solver.set_jax_cvode_factory.call_args[0][0]
        # Point to the regenerated directory after install
        interior_o._spider_eos_dir = str(dir2)
        factory(MagicMock(), 'energy_balance')

    # Install read initial dir1; subsequent invocation read regenerated dir2.
    assert mock_eos.call_count == 2
    assert mock_eos.call_args_list[0].args[0] == str(dir1)
    assert mock_eos.call_args_list[1].args[0] == str(dir2)


def test_numpy_setup_solver_site_delegates_to_the_shared_builder():
    """The numpy entropy solver builds the mixed-phase parameters through
    ``build_mixed_phase_params``, never by constructing ``_PhaseMixedParameters``
    inline.

    Contract: ``AragogRunner.setup_solver`` sets
    ``phase_mixed = build_mixed_phase_params(config, solidus, liquidus)``.
    This site loads real EOS tables and a real mesh before that call, so a
    runtime spy would need a near-complete real config and real data files;
    the delegation is asserted structurally on the function's own AST instead.

    Discrimination: the test parses ``setup_solver`` and collects every call
    target. It requires ``build_mixed_phase_params`` among them and forbids
    ``_PhaseMixedParameters``, so a regression that re-inlined the mixed-phase
    constructor at this site fails here. The solid and liquid ``_PhaseParameters``
    constructors are a different type and stay legitimately inline.
    """
    source = textwrap.dedent(inspect.getsource(AragogRunner.setup_solver))
    tree = ast.parse(source)

    call_targets = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                call_targets.add(func.id)
            elif isinstance(func, ast.Attribute):
                call_targets.add(func.attr)

    assert 'build_mixed_phase_params' in call_targets
    assert '_PhaseMixedParameters' not in call_targets


def _rheology_config(enabled):
    """A config namespace holding the rheology switch and the PROTEUS defaults of the rest."""
    from proteus.config._interior import Rheology

    aragog = SimpleNamespace(rheology=Rheology(enabled=enabled))
    return SimpleNamespace(interior_energetics=SimpleNamespace(aragog=aragog))


def test_solid_rheology_kwargs_empty_when_off():
    """With the rheology off the aragog constructors get no rheology keyword."""
    from proteus.interior_energetics.aragog_phase import solid_rheology_kwargs

    assert solid_rheology_kwargs(_rheology_config(False)) == {}
    # with the rheology off an aragog without the wiring does not stop the run
    with patch('aragog.solver.EntropySolver', object):
        assert solid_rheology_kwargs(_rheology_config(False)) == {}


def test_solid_rheology_kwargs_on_uses_the_aragog_defaults():
    """With the rheology on the keyword holds the aragog defaults with enabled true."""
    from aragog.rheology import SolidRheologyParams

    from proteus.interior_energetics.aragog_phase import solid_rheology_kwargs

    if not hasattr(__import__('aragog.solver').solver.EntropySolver, '_rheology_enabled'):
        pytest.skip('the installed aragog solver does not read the rheology')
    kw = solid_rheology_kwargs(_rheology_config(True))
    assert kw == {'rheology': SolidRheologyParams(enabled=True)}
    # each call builds its own parameters, so no run shares a mutable default
    assert solid_rheology_kwargs(_rheology_config(True))['rheology'] is not kw['rheology']


def test_solid_rheology_kwargs_refuses_an_aragog_without_the_wiring():
    """An aragog solver that does not read the rheology stops the run."""
    from proteus.interior_energetics.aragog_phase import solid_rheology_kwargs

    with patch('aragog.solver.EntropySolver', object):
        with pytest.raises(RuntimeError, match='does not') as err:
            solid_rheology_kwargs(_rheology_config(True))
    assert 'rheology' in str(err.value)


def _subcell_config(value):
    """A config namespace that holds only the sub-cell switch of the separation flux."""
    aragog = SimpleNamespace(separation_subcell=value)
    return SimpleNamespace(interior_energetics=SimpleNamespace(aragog=aragog))


def _energy_with_subcell(separation_subcell=False):
    """Stand-in for the energy parameters of an aragog that has the setting."""


def _energy_without_subcell(conduction, convection):
    """Stand-in for the energy parameters of an aragog that does not have it."""


def test_the_subcell_keyword_follows_the_setting():
    """Off passes no keyword, also to an aragog without the setting; on passes true."""
    from proteus.interior_energetics.aragog_phase import separation_subcell_kwargs

    name = 'proteus.interior_energetics.aragog_phase._EnergyParameters'
    for energy in (_energy_with_subcell, _energy_without_subcell):
        with patch(name, energy):
            assert separation_subcell_kwargs(_subcell_config(False)) == {}
    with patch(name, _energy_with_subcell):
        assert separation_subcell_kwargs(_subcell_config(True)) == {'separation_subcell': True}


def test_the_subcell_setting_refuses_an_aragog_that_does_not_have_it():
    """An aragog without the setting would run with the cell means, so the run stops, and the
    message names the setting."""
    from proteus.interior_energetics.aragog_phase import separation_subcell_kwargs

    name = 'proteus.interior_energetics.aragog_phase._EnergyParameters'
    with patch(name, _energy_without_subcell):
        with pytest.raises(RuntimeError, match='needs an aragog with this setting') as err:
            separation_subcell_kwargs(_subcell_config(True))
    assert 'interior_energetics.aragog.separation_subcell = true' in str(err.value)


def test_jax_phase_params_carry_the_rheology_switch():
    """The JAX site passes the switch: on reaches PhaseParams, off leaves the default."""
    from aragog.rheology import SolidRheologyParams

    from proteus.config._interior import Rheology

    if not hasattr(__import__('aragog.solver').solver.EntropySolver, '_rheology_enabled'):
        pytest.skip('the installed aragog solver does not read the rheology')
    config = _make_full_config()
    config.interior_energetics.aragog.rheology = Rheology(enabled=True, mlt_bottom_slope=0.5)
    assert build_jax_phase_params(config).rheology == SolidRheologyParams(
        enabled=True, mlt_bottom_slope=0.5
    )
    config.interior_energetics.aragog.rheology = Rheology(enabled=False, mlt_bottom_slope=0.5)
    assert build_jax_phase_params(config).rheology.enabled is False


@pytest.mark.parametrize('lid', [True, False])
def test_cvode_factory_builds_the_lid_parameters_at_each_call(tmp_path, lid):
    """With the lid on, each factory call builds the JAX right-hand side with the current
    ``jax_lid_params()`` of the solver, so the held surface and the cap of that call enter it;
    without the lid it passes ``lid_params=None``."""
    config = _make_full_config()
    config.interior_energetics.aragog.backend = 'jax'
    interior_o = _make_runner_interior_o(spider_eos_dir=str(tmp_path))
    solver = interior_o.aragog_solver
    solver._lid_on = lid
    solver.jax_lid_params = MagicMock(side_effect=['lid call 1', 'lid call 2'])
    with (
        patch(
            'proteus.interior_energetics.aragog._cached_entropy_eos_jax',
            return_value=MagicMock(),
        ),
        patch('aragog.jax.phase.MeshArrays.from_numpy_mesh', return_value=MagicMock()),
        patch(
            'proteus.interior_energetics.aragog.build_jax_phase_params',
            return_value=MagicMock(
                separation_buoyancy_mixture=_FLAG[
                    config.interior_energetics.aragog.separation_buoyancy
                ]
            ),
        ),
        patch(
            'aragog.solver.cvode_jax.build_jax_rhs_and_jacobian',
            return_value=(MagicMock(), MagicMock(), MagicMock()),
        ) as build,
    ):
        AragogRunner._maybe_install_jax_cvode_factory(config, interior_o, str(tmp_path))
        factory = solver.set_jax_cvode_factory.call_args[0][0]
        factory(MagicMock(), 'energy_balance')
        factory(MagicMock(), 'energy_balance')
    for call in build.call_args_list[-2:]:
        boundary = call.args[3]
        assert boundary.surface_flux_slope is None
        assert boundary.surface_flux_reference_temperature is None
    got = [c.kwargs['lid_params'] for c in build.call_args_list[-2:]]
    assert got == (['lid call 1', 'lid call 2'] if lid else [None, None])
    assert solver.jax_lid_params.call_count == (2 if lid else 0)


@pytest.mark.parametrize('backend', ['numpy', 'jax'])
@pytest.mark.parametrize('explicit', [False, True])
def test_activation_parameters_in_solver(tmp_path, backend, explicit):
    """Read the three values at the NumPy evaluator and at the JAX callback for CVODE."""
    from tests.interior_energetics.test_aragog_top_slope import _config, _solver, _unit_scales

    values = dict(
        activation_energy=320e3, activation_volume=4.5e-6, activation_volume_decay_pressure=75e9
    )
    config = _config(tmp_path, {'enabled': 'true', **(values if explicit else {})}, backend)
    solver = _solver(tmp_path, config)
    if backend == 'jax':
        rhs, _ = solver._jax_cvode_factory(_unit_scales(), 'energy_balance')
        params = rhs.rheology
    else:
        params = solver.state.phase_basic._rheology
    expected = list(values.values()) if explicit else [None, 0.0, np.inf]
    configured = config.interior_energetics.aragog.rheology
    assert [getattr(configured, key) for key in values] == expected
    assert [getattr(params, key) for key in values] == expected


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.parametrize('backend', ['numpy', 'jax'])
@pytest.mark.parametrize('volume,decay', [(0.0, np.inf), (1e-6, np.inf), (1e-6, 50e9)])
def test_activation_viscosity_at_solidus_and_below(tmp_path, backend, volume, decay, request):
    """Integrate V(P) = V0 exp(-P/Pd) in m^3/mol over pressure in Pa to obtain the work in J/mol.

    Use the Monteux-600 solidus in K at 0, 25 and 100 GPa (r15728138, solidus.dat).
    The table samples the solidus every 25 GPa. In the solid, T / T_sol = S / S_SOL.
    The viscosity reference is 10^18 Pa s at zero pressure and 1600 K.
    """
    import math

    from aragog.rheology import R_GAS

    from tests.interior_energetics.test_aragog_top_slope import S_SOL, _config, _solver

    config = _config(
        tmp_path,
        dict(
            enabled='true',
            activation_energy=300000,
            activation_volume=volume,
            activation_volume_decay_pressure=decay,
        ),
        backend,
    )
    solidus = np.array([
        1382.1, 2094.2408605431806, 2657.4283752203214, 3148.17089165555,
        3589.7802965600686, 3995.16490102647, 4372.373976909417, 4726.834248521885,
        5062.413154014183, 5381.983989935707, 5687.751768153573, 5981.453177438459,
        6264.485495420319, 6537.993097286677, 6802.927473987182, 7060.090058045517,
        7310.163525144327,
    ])  # fmt: skip
    solver = _solver(tmp_path, config, solidus)
    p = np.tile([0.0, 25e9, 100e9], 3)
    t_sol = np.tile(solidus[[0, 1, 4]], 3)
    fractions = np.repeat([1.0, 0.8, 0.5], 3)
    t = fractions * t_sol
    entropy = S_SOL * fractions
    if backend == 'numpy':
        phase = solver.state.phase_basic
        phase.set_pressure(p)
        phase.set_entropy(entropy)
        phase.update()
        temperature, eta = phase.temperature(), phase.eta_diff()
        actual_solidus = phase.solidus_temperature()
    else:
        import jax.numpy as jnp
        from aragog.jax.eos import EntropyEOS_JAX
        from aragog.jax.phase import evaluate_phase

        phase = evaluate_phase(
            EntropyEOS_JAX(str(tmp_path / 'tables')),
            build_jax_phase_params(config),
            jnp.asarray(p),
            jnp.asarray(entropy),
        )
        temperature, eta = phase.temperature, phase.eta_diff
        actual_solidus = phase.solidus_temperature
    np.testing.assert_allclose(actual_solidus, t_sol, rtol=1e-13)
    np.testing.assert_allclose(temperature, t, rtol=1e-13)
    expected = []
    for pressure, temp in zip(p, t, strict=True):
        work = volume * (
            pressure if math.isinf(decay) else -decay * math.expm1(-pressure / decay)
        )
        expected.append(1e18 * math.exp(((300000 + work) / temp - 300000 / 1600) / R_GAS))
    assert max(expected) < 1e38  # Below the smooth ceiling at 10^40 Pa s.
    np.testing.assert_allclose(eta, expected, rtol=1e-12, atol=1e-30)
    # The homologous law gives one viscosity at all three solidus points.
    assert eta[0] > eta[1] > eta[2] > 0
    assert not np.isclose(eta[0], eta[2], rtol=1e-12, atol=1e-30)

    if np.isfinite(decay):
        # E + P V(P) uses the final volume over the whole pressure interval.
        wrong_enthalpy = 300000 + p * volume * np.exp(-p / decay)
        wrong_viscosity = 1e18 * np.exp((wrong_enthalpy / t - 300000 / 1600) / R_GAS)
        assert not np.any(
            np.isclose(eta[p > 0], wrong_viscosity[p > 0], rtol=1e-12, atol=1e-30)
        )

    if backend == 'numpy' and np.isfinite(decay):
        validation_plot = request.getfixturevalue('validation_plot')
        validation_plot(
            lambda: _activation_plot(p, fractions, eta, expected),
            'interior_energetics_activation_viscosity',
        )


def _activation_plot(pressure, fractions, viscosity, expected):
    """Compare diffusion viscosities [Pa s] at fractions of the solidus and pressures [Pa]."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for fraction in np.unique(fractions):
        use = fractions == fraction
        x = pressure[use] / 1e9
        (line,) = ax.semilogy(
            x,
            np.asarray(expected)[use],
            'o',
            markerfacecolor='none',
            markersize=9,
            label=f'{fraction:g} × solidus',
        )
        ax.plot(x, viscosity[use], '+', color=line.get_color())
    ax.set_xticks(np.unique(pressure) / 1e9)
    # Straight segments between samples misrepresent the pressure dependence.
    assert all(series.get_linestyle() == 'None' for series in ax.lines)
    ax.set_xlabel('Pressure (GPa)')
    ax.set_ylabel('Diffusion viscosity (Pa s)')
    legend = ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), frameon=False)
    fig.tight_layout()
    fig.canvas.draw()
    assert legend.get_window_extent().x0 > ax.get_window_extent().x1
    for label in (ax.xaxis.label, ax.yaxis.label):
        assert not label.get_window_extent().overlaps(ax.get_window_extent())
    return fig
