# Aragog interior module
from __future__ import annotations  # noqa: I001

import glob
import inspect
import logging
import os
import platform
import time
from pathlib import Path
from typing import TYPE_CHECKING

import netCDF4 as nc
import numpy as np
import pandas as pd
import platformdirs
from scipy.optimize import OptimizeResult

from aragog import aragog_file_logger
from aragog.config.boundary import OPEN_PART_FIELDS
from aragog.mesh import derive_core_density_from_mesh
from aragog.solver import EntropySolver, SolverOutput
from aragog.parser import (
    Parameters,
    _BoundaryConditionsParameters,
    _EnergyParameters,
    _InitialConditionParameters,
    _MeshParameters,
    _PhaseParameters,
    _Radionuclide,
    _SolverParameters,
)
from proteus.utils.install_env import require_aragog_cvode
from proteus.accretion.common import snap_to_impact
from proteus.config._config import skin_lid_onset
from proteus.atmos_clim.common import (
    lid_flux_cap,
    LID_SLOPE_GUARD_CONSTANT,
    LID_HELD,
    LID_PREVIOUS,
    LID_SECANT,
    LID_SLOPE_DT_MIN,
    lid_response,
    lid_response_absent,
    lid_open_fields,
    lid_open_slope,
)
from proteus.interior_energetics import aragog_core, aragog_core_balance, aragog_resume
from proteus.interior_energetics.aragog_core_impact import refit_core_at_reset
from proteus.interior_energetics.aragog_phase import (
    BuoyancyMismatchError,
    build_jax_phase_params,
    build_mixed_phase_params,
    solid_rheology_kwargs,
    check_solver_buoyancy,
)
from proteus.interior_energetics.common import Interior_t, finish_snapshot
from proteus.interior_energetics.radiogenic import radiogenic_inputs
from proteus.utils.constants import FEI2021_LIQUIDUS_P_CALIB_PA, TDEP_EOS_PREFIXES
from proteus.utils.julia_env import exit_if_stopped
from proteus.interior_energetics.timestep import next_step
from proteus.interior_energetics.wrapper import get_core_density, get_core_heatcap
from proteus.utils.constants import radnuc_data, secs_per_year
from proteus.utils.data import (
    RELOCATE_HINT,
    resolve_lookup_table_dir,
    resolve_melting_curve_files,
)
from proteus.utils.helper import MissingDataError, energetics_eos_key, generates_paleos_tables
from proteus.utils.helper import (
    atomic_target,
    format_subyear_time,
    parse_subyear_time,
    snapshot_path_for_time,
)

log = logging.getLogger('fwl.' + __name__)

# Core boundary conditions for which a resume replays a pending structure update:
# the modes with a test and a run of the replay.
_REPLAY_CORE_BCS = ('energy_balance',)

# The effective step caps are fixed by the config, so record them once per
# process at INFO for provenance rather than on every per-step solve.
_effective_caps_logged = False

# Stiffness ramp of the retry ladder, (max_steps factor, rtol factor) per rung from rung 1.
_STIFF_RAMP = ((2, 2.0), (4, 5.0), (8, 10.0))
# At a base rtol of 1e-10 or below the stiff retries relax rtol to at most 2 times the base.
_TIGHT_RTOL = 1e-10
_TIGHT_RTOL_CEILING = 2.0


def _rtol_ceiling(base_rtol: float) -> float:
    """Largest factor by which a stiff retry of the ladder relaxes a base rtol.

    A base rtol of ``_TIGHT_RTOL`` (1e-10) or below asks for an accurate CMB heat history,
    and its retries relax rtol to at most 2 times the base: at 1e-9 a replayed call fails
    the CMB closure check in 1 of 4 starts (aragog issue 138). Any base above 1e-10, for
    example 2e-10 or 5e-10, keeps the factors 2, 5, 10 of ``_STIFF_RAMP``, so its retries
    can reach 1e-9 or looser. A NaN base takes the 2x ceiling.
    """
    return _STIFF_RAMP[-1][1] if base_rtol > _TIGHT_RTOL else _TIGHT_RTOL_CEILING


if TYPE_CHECKING:
    from proteus.config import Config


FWL_DATA_DIR = Path(os.environ.get('FWL_DATA', platformdirs.user_data_dir('fwl_data')))

# Aragog's built-in phase-boundary entropy margin [J/kg/K], applied when a
# config omits the knob or an installed Aragog is too old to accept it. This
# mirrors the PROTEUS schema default in config/_interior.py and Aragog's own
# _DEFAULT_PHASE_BOUNDARY_ENTROPY_MARGIN; keep the three in step so the
# omitted-key and default paths stay a no-op relative to prior behaviour.
_ARAGOG_DEFAULT_PHASE_BOUNDARY_MARGIN = 200.0


_entropy_eos_jax_cache: dict = {}


def _melting_curve_files(config, outdir):
    """Return the (solidus, liquidus) files Aragog reads for this run.

    The PALEOS-derived pair when Zalmoxis generates a PALEOS table set, else the
    curves named by interior_struct.melting_dir: the same curves as SPIDER and
    the P-S tables.

    Parameters
    ----------
    config : Config
        PROTEUS configuration.
    outdir : str
        Output directory, where the PALEOS-derived curves are written.

    Returns
    -------
    tuple
        Paths of the solidus and liquidus files.

    Raises
    ------
    ValueError
        interior_struct.melting_dir is unset and no PALEOS table set is generated.
    """
    if generates_paleos_tables(config.interior_struct):
        return _write_paleos_melting_curves(outdir, config)
    if config.interior_struct.melting_dir is None:
        raise ValueError(
            'interior_struct.melting_dir must be set unless Zalmoxis generates a PALEOS '
            'table set (a PALEOS mantle EOS under the Zalmoxis structure); the dummy '
            'structure requires it with any mantle EOS. Provide a melting curve folder '
            'name (e.g. "Monteux-600").'
        )
    return resolve_melting_curve_files(
        config.interior_struct.melting_dir, data_root=FWL_DATA_DIR
    )


def _write_paleos_melting_curves(outdir, config):
    """Write the PALEOS-derived solidus and liquidus tables for Aragog.

    The tables are rewritten on every call, so a resumed run in an existing
    output directory never reuses curves built with a different
    ``mushy_zone_factor``.

    Parameters
    ----------
    outdir : str or Path
        Run output directory; tables go to ``<outdir>/data/paleos_melting``.
    config : Config
        PROTEUS configuration; ``interior_struct.zalmoxis`` supplies the
        mantle EOS and ``mushy_zone_factor``.

    Returns
    -------
    tuple of Path
        Paths of the solidus and liquidus ``P-T`` tables.
    """
    paleos_melt_dir = Path(outdir) / 'data' / 'paleos_melting'
    paleos_melt_dir.mkdir(parents=True, exist_ok=True)
    sol_file = paleos_melt_dir / 'solidus_P-T.dat'
    liq_file = paleos_melt_dir / 'liquidus_P-T.dat'

    from proteus.interior_struct.zalmoxis import load_zalmoxis_solidus_liquidus_functions

    melt_fns = load_zalmoxis_solidus_liquidus_functions(
        config.interior_struct.zalmoxis.mantle_eos, config
    )
    if melt_fns is not None:
        s_fn, l_fn = melt_fns
    else:
        from zalmoxis.melting_curves import derive_solidus_from_liquidus
        from zalmoxis.melting_curves import get_solidus_liquidus_functions as _gslf

        _, l_fn = _gslf('Stixrude14-solidus', 'PALEOS-liquidus')
        s_fn = derive_solidus_from_liquidus(
            l_fn, config.interior_struct.zalmoxis.mushy_zone_factor
        )

    P_arr = np.logspace(8, 12, 500)
    sol_data = np.column_stack([P_arr, [s_fn(P) for P in P_arr]])
    liq_data = np.column_stack([P_arr, [l_fn(P) for P in P_arr]])
    np.savetxt(str(sol_file), sol_data, header='pressure temperature', comments='#')
    np.savetxt(str(liq_file), liq_data, header='pressure temperature', comments='#')
    log.info('Generated PALEOS melting curves for Aragog: %s', paleos_melt_dir)
    return sol_file, liq_file


def _cached_entropy_eos(eos_dir_str: str):
    """Return the shared, cached EntropyEOS for ``eos_dir_str``.

    The table load and interpolator construction is slow and the result is
    read-only, so the solver setup and the liquidus_super initial condition
    share one instance through ``common._load_entropy_eos``.
    """
    from proteus.interior_energetics.common import _load_entropy_eos

    return _load_entropy_eos(eos_dir_str)


def _cached_entropy_eos_jax(eos_dir_str: str):
    """Return the cached EntropyEOS_JAX for ``eos_dir_str``.

    The cache uses the same key as the numpy EOS
    (``common._cached_by_dir_stamp``), so the CVODE right-hand side reads the
    same table set as the solver setup and the initial condition.
    """
    from aragog.jax.eos import EntropyEOS_JAX

    from proteus.interior_energetics.common import _cached_by_dir_stamp

    return _cached_by_dir_stamp(_entropy_eos_jax_cache, eos_dir_str, EntropyEOS_JAX)


# Research-only flag. Flip to True to enable the diffrax direct-JAX
# integration path (`aragog_jax.AragogJAXRunner`). Not production-viable
# on CHILI Earth runs (kvaerno3 stalls on the first crystallization
# step). Reserved for autodiff development.
_DIFFRAX_RESEARCH_ONLY = False

# Physically plausible bulk-core density bounds [kg m^-3] used as a
# sanity check on the mesh-derived rho_core. Earth's outer core is
# ~9900 to 12100 (PREM); a 10 M_E super-Earth core can compress to
# ~16000 to 18000. Anything outside [1000, 30000] is unphysical and
# almost certainly indicates a corrupt or partially-written mesh file
# (the most likely cause is a write race during a Zalmoxis re-solve
# on a network filesystem).
_RHO_CORE_MIN = 1000.0
_RHO_CORE_MAX = 30000.0


# Minimum fraction of requested time the interior solver must advance across
# a rolling window of steps before raising an unrecoverable stall error.
_STEP_PROGRESS_MIN_SHARE = 0.01
_STEP_PROGRESS_WINDOW = 20
# Window for the steps that end at the temperature range of the lid surface: 200 of them in 1
# direction would cool the surface 12 times or warm it 3.3 times, so it goes back and forth.
_STEP_PROGRESS_LONG_WINDOW = 200
# Largest kappah_floor [m2/s] without an effect on a lid with the supply law of its base.
_LID_SUPPLY_FLOOR_MAX = 0.1


def _covered(steps: list) -> tuple[float, float, float]:
    """Time that the steps advanced and were given [yr], and the mean share per step [1]."""
    shares = [entry[0] / entry[1] for entry in steps if entry[1] > 0.0]
    advanced, requested = (sum(entry[n] for entry in steps) for n in (0, 1))
    return advanced, requested, sum(shares) / len(steps)


def _stalled_steps(window: list) -> list:
    """Return the steps of a full window that covered less than 1 % of their time, or none.

    The steps that did not end at the temperature range of the lid surface count by the sum of
    their years. In the long window each step counts alike: 1 step of 1e7 yr that a closure ends
    early does not outweigh 199 full steps of 200 yr.
    """
    others = [entry for entry in window if len(entry) == 2][-_STEP_PROGRESS_WINDOW:]
    if len(others) == _STEP_PROGRESS_WINDOW:
        advanced, requested, _ = _covered(others)
        if not requested or advanced < _STEP_PROGRESS_MIN_SHARE * requested:
            return others
    if (
        len(window) < _STEP_PROGRESS_LONG_WINDOW
        or _covered(window)[2] >= _STEP_PROGRESS_MIN_SHARE
    ):
        return []
    return window


def _resolve_step_cap(cap: float) -> float:
    """Map a configured per-call step cap to the value Aragog receives.

    Shared resolution for the melt-fraction, temperature, and entropy caps.
    Each cap is a SUNDIALS root function that returns control from the interior
    sub-solve the moment a cell's per-step change reaches the cap. On a benign
    freezing-front crossing it slices the coupled step into many small ones and
    drives the reported CMB heat flux briefly negative, so the caps are off by
    default and act as a debugging control, not a production setting.

    - The -1.0 off sentinel, and defensively any other negative, resolves to
      0.0, which Aragog reads as no cap. The config schema admits only -1.0
      among the negatives; the ``< 0.0`` guard keeps a stray negative from ever
      reaching the solver as a literal cap.
    - The schema default 0.0 resolves to 0.0 (no cap) on every interior.
    - A positive value is used verbatim on any interior.
    """
    if cap < 0.0:
        return 0.0
    return cap


def _effective_phi_step_cap(config: Config) -> float:
    """Resolve the melt-fraction step cap passed to Aragog.

    When set to a positive value, the per-cell melt-fraction cap bounds how far
    a deep cell may cross the mushy window in one call. It is off by default;
    see :func:`_resolve_step_cap` for the off-sentinel and verbatim contract
    shared by the three caps.
    """
    cap = float(config.interior_energetics.aragog.phi_step_cap)
    return _resolve_step_cap(cap)


def _effective_temperature_step_cap(config: Config) -> float:
    """Resolve the per-cell temperature step cap [K] passed to Aragog.

    When set to a positive value, this cap bounds the per-cell temperature
    change on the solid adiabat below the solidus, where the melt-fraction cap
    cannot act because a fully solid cell's melt fraction no longer moves. It is
    off by default; see :func:`_resolve_step_cap` for the shared off-sentinel
    and verbatim contract.
    """
    cap = float(config.interior_energetics.aragog.temperature_step_cap)
    return _resolve_step_cap(cap)


def _effective_entropy_step_cap(config: Config) -> float:
    """Resolve the per-cell entropy step cap [J/kg/K] passed to Aragog.

    Same role as the temperature cap in the native solver variable, without an
    EOS lookup in the root function. It is off by default; see
    :func:`_resolve_step_cap` for the shared off-sentinel and verbatim
    contract.
    """
    cap = float(config.interior_energetics.aragog.entropy_step_cap)
    return _resolve_step_cap(cap)


_OPTIONAL_ENERGY_FIELDS = frozenset(
    {
        'temperature_step_cap',
        'entropy_step_cap',
        'phase_boundary_entropy_margin',
        'phase_boundary_cap',
    }
)


def _unsupported_energy_fields() -> set[str]:
    """Return the optional energy fields the installed Aragog does not accept.

    The temperature/entropy step caps, the phase-boundary entropy margin and the
    phase-boundary cap need a paired Aragog. An older Aragog omits them from
    ``_EnergyParameters``, so ``setup_solver`` drops them and the solver degrades
    to Aragog defaults. The config snapshot calls this too, so it records a
    not-applied marker for a dropped step cap and the fixed policy for a dropped
    phase-boundary cap. The margin has no such marker, so a dropped non-default
    margin is reported through a setup warning instead.
    """
    accepted = set(inspect.signature(_EnergyParameters).parameters)
    return set(_OPTIONAL_ENERGY_FIELDS) - accepted


def _is_plausible_core_density(rho_core: float) -> bool:
    """Return True iff ``rho_core`` falls inside the physical-bounds bracket."""
    return _RHO_CORE_MIN <= float(rho_core) <= _RHO_CORE_MAX


_DIAG_ENV_LOGGED = False


def require_cvode(config: Config) -> None:
    """Refuse the fallback to Radau when Aragog must use CVODE.

    Parameters
    ----------
    config : Config
        Interior module and solver selection.

    Raises
    ------
    ImportError
        If the selected solver cannot load its binding.
    """
    if config.interior_energetics.module != 'aragog':
        return
    if config.interior_energetics.aragog.solver_method != 'cvode':
        return
    try:
        require_aragog_cvode()
    except ImportError as exc:
        raise ImportError(
            f'{exc} To select SciPy explicitly, set '
            '[interior_energetics.aragog] solver_method = "radau" or "bdf".'
        ) from exc
    log.debug('CVODE (sundials4py) is available for Aragog')


def ode_solver_name(config: Config) -> str:
    """Name the integrator Aragog runs: 'CVODE', 'BDF' or 'Radau'.

    ``require_cvode`` has already stopped the run when ``solver_method`` is
    ``'cvode'`` and CVODE cannot be imported, so the configured name is the
    one that runs; any other scipy method runs Radau.
    """
    method = str(config.interior_energetics.aragog.solver_method or '')
    return {'cvode': 'CVODE', 'bdf': 'BDF'}.get(method, 'Radau')


def _maybe_log_solver_environment(config: Config) -> None:
    """One-shot diagnostic log of the host + JAX + solver configuration.

    Active only when ``PROTEUS_CI_NIGHTLY=1``. Captures the data needed
    to attribute aragog wall-time differences across runners: machine,
    CPU count, JAX backend and version, aragog backend choice, ODE
    method, and tolerance settings. Logged once per process.
    """
    global _DIAG_ENV_LOGGED
    if _DIAG_ENV_LOGGED:
        return
    if os.environ.get('PROTEUS_CI_NIGHTLY') != '1':
        return
    _DIAG_ENV_LOGGED = True
    try:
        jax_backend = jax_devices = jax_version = '<jax-unavailable>'
        try:
            import jax

            jax_backend = jax.default_backend()
            jax_devices = repr(jax.devices())
            jax_version = jax.__version__
        except Exception as exc:
            jax_version = f'<import-failed: {exc}>'

        cfg = config.interior_energetics.aragog
        log.info(
            'aragog diag: machine=%s system=%s cpu=%s | jax=%s backend=%s devices=%s '
            'JAX_PLATFORMS=%s XLA_FLAGS=%s | aragog.backend=%s solver=%s '
            'atol_T=%s rtol=%s surface_bc=%s core_bc=%s',
            platform.machine(),
            platform.system(),
            os.cpu_count(),
            jax_version,
            jax_backend,
            jax_devices,
            os.environ.get('JAX_PLATFORMS', '<unset>'),
            os.environ.get('XLA_FLAGS', '<unset>'),
            cfg.backend,
            ode_solver_name(config),
            cfg.atol_temperature_equivalent,
            config.interior_energetics.rtol,
            config.interior_energetics.surface_bc_mode,
            cfg.core_bc,
        )
    except Exception as exc:
        log.warning('aragog diag env log failed: %s', exc)


def resolve_core_density(
    config: Config, hf_row: dict, outdir: str, mesh_file: str | None = None
) -> float:
    """Resolve self-consistent core density for the Aragog energy-balance BC.

    Echo-back semantics: when a Zalmoxis mantle mesh file is present at
    ``<outdir>/data/zalmoxis_output.dat`` and ``hf_row['M_core'] > 0``,
    recompute :math:`\\rho_\\mathrm{core} = M_\\mathrm{core} / (\\tfrac{4}{3} \\pi R_\\mathrm{cmb}^3)`
    from the mesh's first-row radius and the live core mass, and write
    the corrected value back to ``hf_row['core_density']`` so downstream
    modules see the actually-used density. Falls back to
    :func:`get_core_density` (config or stale ``hf_row['core_density']``)
    otherwise. A dummy structure returns ``hf_row['core_density']``, which it
    derives from ``M_core`` and ``R_core`` whatever the configured value.

    This mirrors the SPIDER wrapper's ``-rho_core`` re-derivation in
    ``proteus/interior_energetics/spider.py``: it survives mesh-blending
    fall-backs and stale-cache cases where ``hf_row['core_density']`` has
    drifted from the on-disk mesh state. Without this, an Aragog run
    using ``core_bc = "energy_balance"`` would silently use a stale core
    density in the basal-cell flux balance whenever a Zalmoxis re-solve
    shifts :math:`R_\\mathrm{cmb}`.

    Parameters
    ----------
    config : Config
        PROTEUS configuration object.
    hf_row : dict
        Live helpfile row. Read: ``M_core``, possibly ``core_density``.
        Written: ``core_density`` when echo-back fires.
    outdir : str
        PROTEUS output directory; without ``mesh_file`` the mesh file is
        ``<outdir>/data/zalmoxis_output.dat``.
    mesh_file : str, optional
        Mesh file to read in place of the one in ``outdir``.

    Returns
    -------
    float
        Resolved core density [kg m^-3].
    """
    rho_row = float(hf_row.get('core_density', 0.0))
    if config.interior_struct.module == 'dummy' and rho_row > 0.0:
        return rho_row  # derived from M_core; a numeric setting is not applied
    rho_core = get_core_density(config, hf_row)

    M_core = float(hf_row.get('M_core', 0.0))
    mesh_file = mesh_file or os.path.join(outdir, 'data', 'zalmoxis_output.dat')

    if M_core > 0.0 and os.path.isfile(mesh_file):
        try:
            rho_core_mesh = derive_core_density_from_mesh(mesh_file, M_core)
        except (ValueError, FileNotFoundError, OSError) as exc:
            log.debug('Aragog core_density echo-back skipped: %s', exc)
            return rho_core
        if not _is_plausible_core_density(rho_core_mesh):
            # Likely cause: file-write race during a Zalmoxis re-solve on a
            # network filesystem. The first row was readable but truncated
            # to a non-physical R_cmb. Fall back rather than feed a junk
            # density into the energy-balance core BC.
            log.warning(
                'Aragog core_density echo-back skipped: mesh-derived '
                'rho_core=%.2f kg/m^3 outside plausible range '
                '[%.0f, %.0f]; cached hf_row[core_density]=%.2f kept.',
                rho_core_mesh,
                _RHO_CORE_MIN,
                _RHO_CORE_MAX,
                rho_core,
            )
            return rho_core
        log.debug(
            'Aragog core_density echo-back: %.2f -> %.2f kg/m^3 '
            '(M_core=%.4e kg, mesh-derived R_cmb)',
            rho_core,
            rho_core_mesh,
            M_core,
        )
        hf_row['core_density'] = rho_core_mesh
        return rho_core_mesh

    return rho_core


def _lid_surface_of_row(hf_row: dict, surface_bc_mode: str, lid_on: bool) -> float | None:
    """Surface temperature [K] that the Aragog lid takes from the atmosphere, or None.

    Parameters
    ----------
    hf_row : dict
        Current helpfile row, with ``T_surf`` from the atmosphere.
    surface_bc_mode : str
        Interior surface boundary condition; only ``'flux'`` has a surface to take.
    lid_on : bool
        Whether the lid runs with its base at the solidus.

    Returns
    -------
    float or None
        ``T_surf``, or None when the lid takes the flux value or no lid runs.
    """
    T_surf = float(hf_row.get('T_surf', 0.0))
    return T_surf if lid_on and surface_bc_mode == 'flux' and T_surf > 0.0 else None


# relative gap of an explicit lid_delta_on to the skin value that warns
LID_ONSET_TOLERANCE = 0.10


def lid_delta_on_of(config) -> float:
    """Onset thickness [m] of the Aragog sub-grid lid.

    By default ``solid_cond * surface_d / surface_k``: a linear lid of the solid conductivity has
    at this thickness the conductance of the skin, so the lid joins the skin coupling at its
    onset. An explicit ``interior_energetics.aragog.lid_delta_on`` is used as given and warns
    when it differs from that value by more than ``LID_ONSET_TOLERANCE``.

    Raises
    ------
    ValueError
        For a saturation skin without an explicit value: such a skin has no fixed thickness.
        A loaded config refuses the lid on a saturation skin; this guards a config built
        without the loader.
    """
    skin = skin_lid_onset(config)
    explicit = config.interior_energetics.aragog.lid_delta_on
    if explicit is None:
        if skin is None:
            raise ValueError(
                'interior_energetics.aragog.lid_delta_on must be set for a saturation skin: '
                'the skin has no fixed thickness to derive the lid onset thickness from'
            )
        return skin
    value = float(explicit)
    # the relative tolerance 1e-12 keeps both ends of the band inside it under round-off
    if skin is not None and abs(value / skin - 1.0) > LID_ONSET_TOLERANCE * (1.0 + 1.0e-12):
        log.warning(
            'interior_energetics.aragog.lid_delta_on = %.6g m differs from the skin value '
            'solid_cond * surface_d / surface_k = %.6g m by more than %.0f %%: the lid onset '
            'does not match the conductance of the skin',
            value,
            skin,
            100.0 * LID_ONSET_TOLERANCE,
        )
    return value


def _lid_onset_out(interior_o) -> float:
    """Onset thickness [m] of the sub-grid lid in the solver, 0 without the lid or a solver."""
    solver = getattr(interior_o, 'aragog_solver', None)
    bc = getattr(getattr(solver, 'parameters', None), 'boundary_conditions', None)
    if bc is None or not getattr(bc, 'subgrid_lid', False):
        return 0.0
    return float(bc.lid_delta_on)


def _lid_supply_options(config) -> dict:
    """Aragog boundary options of the supply law of the lid base, empty with the law off.

    Raises
    ------
    ValueError
        When the law is on and the installed Aragog does not have it.
    """
    aragog = config.interior_energetics.aragog
    if not aragog.lid_base_supply:
        return {}
    options = {
        'lid_base_supply': True,
        'lid_crystal_retention': aragog.lid_crystal_retention,
    }
    if not options.keys() <= inspect.signature(_BoundaryConditionsParameters).parameters.keys():
        raise ValueError(
            'interior_energetics.aragog.lid_base_supply = true needs an fwl-aragog with the '
            'supply law of the lid base; the installed one does not have it'
        )
    return options


def _lid_out(out, name: str) -> float:
    """Lid value ``name`` of a solver output as a float, 0 where it is absent or None.

    Without a live lid NaN reads as 0 too. A NaN of a live lid stays, so that the check before
    the atmosphere call stops the run.
    """
    value = getattr(out, name, None)
    value = 0.0 if value is None else float(value)
    live = float(getattr(out, 'lid_delta', 0.0)) > 0.0
    return value if live or not np.isnan(value) else 0.0


def _surface_temperature_of_row(hf_row: dict) -> float | None:
    """Surface temperature [K] that the Aragog CMB law takes for its shell contrast.

    Parameters
    ----------
    hf_row : dict
        Current helpfile row, with ``T_surf`` from the atmosphere.

    Returns
    -------
    float or None
        ``T_surf``, or None when the row has no finite positive ``T_surf`` (Aragog then
        takes the top cell).
    """
    try:
        T_surf = float(hf_row.get('T_surf'))
    except (TypeError, ValueError):
        return None
    return T_surf if np.isfinite(T_surf) and T_surf > 0.0 else None


def _set_lid_surface(bc, hf_row: dict, slope: float | None = None) -> None:
    """Set the cap of the lid surface of the next interior step, held at the atmosphere surface.

    The held surface itself is ``surface_temperature`` (:func:`_surface_temperature_of_row`),
    which Aragog takes for the lid in flux mode with the mush base.

    Parameters
    ----------
    bc : object
        Boundary parameters of the Aragog solver; ``lid_surface_flux_cap`` and
        ``lid_surface_flux_slope`` are set on it.
    hf_row : dict
        Current helpfile row after the atmosphere step.
    slope : float or None
        Slope ``F'`` of the atmosphere flux with the surface [W m-2 K-1] for the cap; it is
        set only with a cap.
    """
    T_held = _lid_surface_of_row(
        hf_row,
        'flux' if getattr(bc, 'outer_boundary_condition', None) == 4 else 'grey_body',
        getattr(bc, 'lid_mush_base', False),
    )
    bc.lid_surface_flux_cap = lid_flux_cap(hf_row) if T_held is not None else None
    bc.lid_surface_flux_slope = slope if bc.lid_surface_flux_cap is not None else None


def _set_lid_response(bc, hf_row: dict, interior_o, hf_all, atmosphere: str | None) -> None:
    """Choose how the lid flux follows the surface in the next step, and set it on ``bc``.

    The row records the slope [W m-2 K-1], its source and its guard code. A held flux and a slope
    of an earlier column are logged once per age.
    """
    # A lid can close during a step that starts with bare melt.
    open_part = (
        getattr(bc, 'subgrid_lid', False)
        and bc.outer_boundary_condition == 4
        and bc.lid_mush_base
        and bc.surface_temperature is not None
    )
    fields, code, source, slope, limits = {}, 0, 0, None, None
    age = hf_row['Time']
    if open_part:
        restart = getattr(interior_o, '_lid_restart_age', None) == age
        slope, other, source, limits = lid_response(hf_row, hf_all, atmosphere, restart)
        fields, code = lid_open_fields(hf_row, slope, other)
        slope = fields['open_surface_slope']
        if source == LID_HELD:
            code = LID_SLOPE_GUARD_CONSTANT
        warned = getattr(interior_o, '_lid_warning_age', None) == age
        if source in (LID_HELD, LID_PREVIOUS) and not warned:
            interior_o._lid_warning_age = age
            log.warning(
                'Lid slope unavailable or invalid at %.9g yr, no usable secant. Hold the flux constant.'
                if source == LID_HELD
                else 'Lid slope unavailable at %.9g yr. Use the last valid column derivative.',
                age,
            )
    for name in OPEN_PART_FIELDS:
        setattr(bc, name, fields.get(name))
    bc.open_surface_range = limits
    _set_lid_surface(bc, hf_row, slope)
    hf_row['lid_slope_guard'] = code
    hf_row['lid_slope_source'] = source
    hf_row['lid_slope_applied'] = slope or 0.0


# relative difference of secant and tangent below which a re-solve changes nothing
LID_RESOLVE_RTOL = 1.0e-3


def lid_cap_secant(T_held: float, T_end: float, F_held: float, F_end: float) -> float:
    """Secant [W m-2 K-1] of the atmosphere flux between the held and the end surface, at least 0;
    0 where it is not finite or the end surface is not above the held one."""
    if not T_end > T_held:
        return 0.0
    secant = (F_end - F_held) / (T_end - T_held)
    return secant if np.isfinite(secant) and secant > 0.0 else 0.0


def _lid_prediction(row, temperature):
    """Predict the top flux [W m-2] at the final lid surface temperature [K]."""
    if not row.get('lid_slope_source'):
        return 0.0
    if not 0.0 < temperature < np.inf:
        raise ValueError('The lid endpoint needs a finite positive surface temperature')
    predicted = row['F_atm'] + row['lid_slope_applied'] * (temperature - row['T_surf'])
    if not np.isfinite(predicted):
        raise ValueError('Nonfinite atmosphere flux prediction')
    return predicted


def lid_resolve_skip(tangent: float, secant: float) -> bool:
    """True where the secant equals the tangent within ``LID_RESOLVE_RTOL``."""
    return abs(secant - tangent) <= LID_RESOLVE_RTOL * max(abs(secant), abs(tangent))


def _surface_of_a_range_stop(solver) -> float | None:
    """Return the surface temperature [K] at the start of the last solve if this solve ended at
    the temperature range of the lid surface, else None."""
    if not getattr(getattr(solver, '_solution', None), 'lid_surface_stop', False):
        return None
    return float(solver.parameters.boundary_conditions.surface_temperature)


def _call_start(solver, interior_o=None) -> dict:
    """State of the solver that a call starts from and a second solve of it must see again,
    with the stall window of ``interior_o`` (a second solve of the step books it once)."""
    params = getattr(getattr(solver, 'parameters', None), 'solver', None)
    window = getattr(interior_o, 'aragog_step_progress', None)
    return {
        'progress': None if window is None else list(window),
        'had_sol': hasattr(solver, '_solution'),
        'sol': getattr(solver, '_solution', None),
        'lid_init': getattr(solver, '_lid_init', None),
        'compression': getattr(solver, '_last_compression_J', None),
        'end_time': getattr(params, 'end_time', None),
    }


def _restore_call_start(solver, snap: dict, interior_o=None) -> None:
    """Put the solver back to the state of :func:`_call_start` (a solve clears a set start lid),
    and the stall window of ``interior_o``."""
    if interior_o is not None and snap.get('progress') is not None:
        interior_o.aragog_step_progress = list(snap['progress'])
    if snap['had_sol']:
        solver._solution = snap['sol']
    elif hasattr(solver, '_solution'):
        del solver._solution
    solver._lid_init = snap['lid_init']
    if snap['compression'] is not None:
        solver._last_compression_J = snap['compression']
    if snap['end_time'] is not None:
        solver.parameters.solver.end_time = snap['end_time']


def _surface_flux_of_step(
    out, hf_row: dict, surface_bc_mode: str, t_end: float | None, follows: bool = False
) -> float:
    """Surface flux [W/m^2] of a step that the row books as ``F_int``.

    Parameters
    ----------
    out : SolverOutput
        Aragog output of the step.
    hf_row : dict
        Row at the start of the step, with ``F_atm``, ``Time`` [yr] and ``lid_weight``.
    surface_bc_mode : str
        ``'grey_body'`` uses the surface node. In ``'flux'`` mode the atmosphere
        sets the initial flux.
    t_end : float or None
        End of the step [yr], or None for a state without a step.
    follows : bool
        True only for a flux that follows the melt temperature without a lid.

    Returns
    -------
    float
        For a lid or a flux that follows the melt, the mean outward flux
        ``-step_dE_F_int_J / (A dt)``. A layer can have zero cover and still
        exchange heat through exposed melt. A held flux or a non-positive interval
        gives ``F_atm`` in flux mode.
    """
    if surface_bc_mode == 'grey_body':
        return float(out.heat_flux[-1])
    dt_yr = 0.0 if t_end is None else float(t_end) - float(hf_row['Time'])
    lid = (
        _lid_out(out, 'lid_delta') > 0.0
        or _lid_out(out, 'lid_weight_max') > 0.0
        or _lid_out(out, 'lid_weight') > 0.0
        or float(hf_row.get('lid_weight', 0.0)) > 0.0
    )
    if not (lid or follows) or dt_yr <= 0.0:
        return float(hf_row['F_atm'])
    area = 4.0 * np.pi * float(out.r_basic[-1]) ** 2
    return -float(out.step_dE_F_int_J) / (area * dt_yr * secs_per_year)


def _estimate_T_pot(out) -> float:
    """Estimate potential temperature from SolverOutput.

    SPIDER criterion (spider.py:1323-1329): scan from surface toward
    the CMB; the first basic node where ``Jconv > Jcond`` marks the
    top of the well-mixed convecting interior (bottom of the
    conductive boundary layer). Report ``T_pot`` as the staggered
    temperature at that node, clamped to ``len(T_stag) - 1`` to match
    SPIDER's ``i = min(i, len(interior_o.temp) - 1)``.

    Falls back to ``T_magma`` when no crossover exists (e.g. fully
    stagnant or fully conductive profile).

    Aragog orders nodes CMB -> surface; SPIDER orders surface -> CMB.
    Same physical semantics, scan directions are reversed.
    """
    jconv = np.asarray(out.jconv_b).ravel()
    jcond = np.asarray(out.jcond_b).ravel()
    T_stag = np.asarray(out.T_stag).ravel()
    n_stag = len(T_stag)
    # Aragog ordering: CMB (index 0) to surface (index -1).
    # Scan surface -> CMB for the shallowest node with Jconv > Jcond.
    for i in range(len(jconv) - 1, -1, -1):
        if jconv[i] > jcond[i]:
            return float(T_stag[min(i, n_stag - 1)])
    return float(out.T_magma)


class InteriorStalledError(RuntimeError):
    """The interior is no longer carrying the run forward.

    Raised when step after step stops at the same phase change having advanced
    almost nothing. Distinct from the solver failures the wrapper absorbs by
    keeping the previous interior state for a step: those are transient, and
    the run is expected to step past them, while this one repeats for as long
    as the front is there. The wrapper lets it through so the run ends where
    an operator sees it, rather than continuing to write rows that go nowhere.
    """


class RetryLadderExhaustedError(RuntimeError):
    """Every attempt of the retry ladder of one Aragog call failed."""


class AragogRunner:
    def __init__(
        self,
        config: Config,
        dirs: dict,
        hf_row: dict,
        hf_all: pd.DataFrame,
        interior_o: Interior_t,
    ):
        AragogRunner.setup_logger(config, dirs)
        # Store P-S EOS directory path for entropy solver initialization
        interior_o._spider_eos_dir = dirs.get('spider_eos_dir', '')
        solver_was_none = getattr(interior_o, 'aragog_solver', None) is None
        defer_dt = (
            solver_was_none
            and getattr(interior_o, 'ic', 1) != 1
            and getattr(
                getattr(getattr(config, 'interior_energetics', None), 'aragog', None),
                'top_cell_dt_limit',
                False,
            )
            is True
        )
        # On resume with top_cell_dt_limit, compute dt once after setup populates aragog_solver.
        dt = (
            0.0
            if defer_dt
            else AragogRunner.compute_time_step(config, dirs, hf_row, hf_all, interior_o)
        )
        self.setup_or_update_solver(config, hf_row, interior_o, dt, dirs, hf_all=hf_all)
        if defer_dt and getattr(interior_o, 'aragog_solver', None) is not None:
            dt = AragogRunner.compute_time_step(config, dirs, hf_row, hf_all, interior_o)
            interior_o.aragog_solver.parameters.solver.end_time = hf_row['Time'] + dt
        self.aragog_solver = getattr(interior_o, 'aragog_solver', None)

        self._config = config

        # Diffrax direct-JAX integration is research-only (autodiff
        # development). It is NOT exposed in the user-facing schema; flip
        # the constant below to enable for development. The CHILI
        # crystallization step defeats kvaerno3, so production runs must
        # use the CVODE path via `[interior_energetics.aragog] backend`.
        self._use_jax = _DIFFRAX_RESEARCH_ONLY

        if self._use_jax:
            import warnings

            warnings.warn(
                'Aragog diffrax path enabled via _DIFFRAX_RESEARCH_ONLY; '
                'this path is not production-ready (kvaerno3 stalls on '
                'first crystallization step). Use only for autodiff '
                'development.',
                RuntimeWarning,
                stacklevel=2,
            )
            from proteus.interior_energetics.aragog_jax import AragogJAXRunner

            self._jax_runner = AragogJAXRunner(config, dirs, hf_row, hf_all, interior_o)

    @staticmethod
    def setup_logger(config: Config, dirs: dict):
        file_level = logging.getLevelName(config.params.out.logging)
        aragog_file_logger(
            console_level=logging.WARNING, file_level=file_level, log_dir=dirs['output']
        )

    @staticmethod
    def compute_time_step(
        config: Config, dirs: dict, hf_row: dict, hf_all: pd.DataFrame, interior_o: Interior_t
    ) -> float:
        if interior_o.ic == 1:
            return 0.0
        else:
            step_sf = 1.0  # dt scale factor
            return next_step(
                config,
                dirs,
                hf_row,
                hf_all,
                step_sf,
                interior_o=interior_o,
            )

    @staticmethod
    def setup_or_update_solver(
        config: Config,
        hf_row: dict,
        interior_o: Interior_t,
        dt: float,
        dirs: dict,
        hf_all: pd.DataFrame | None = None,
    ):
        hf_row['lid_struct_dP'] = hf_row['lid_struct_dF'] = 0.0
        if interior_o.aragog_solver is None:
            require_cvode(config)
            log.info('[BACKEND] aragog solver=%s', ode_solver_name(config).lower())
            _maybe_log_solver_environment(config)
            _t_setup = time.perf_counter()
            # A resume builds the solver on the structure of its snapshot; the update to
            # the structure of the row follows once the snapshot state is restored.
            pending = AragogRunner._pending_structure_update(config, hf_row, hf_all, dirs)
            if pending is None:
                AragogRunner.setup_solver(config, hf_row, interior_o, dirs['output'])
            else:
                keys = aragog_resume.STRUCTURE_ROW_KEYS
                build_row = {**hf_row, **{k: pending[0][k] for k in keys}}
                AragogRunner.setup_solver(
                    config, build_row, interior_o, dirs['output'], mesh_file=pending[1]
                )
            if config.params.resume:
                AragogRunner.update_solver(
                    dt,
                    hf_row,
                    interior_o,
                    output_dir=dirs['output'],
                    hf_all=hf_all,
                    atmosphere=config.atmos_clim.module,
                )
            _t_init = time.perf_counter()
            interior_o.aragog_solver.initialize()
            check_solver_buoyancy(config, solver=interior_o.aragog_solver)
            if config.interior_energetics.aragog.core_bc == 'core_module':
                aragog_core.freeze_core_profile(interior_o)
            _t_after_init = time.perf_counter()
            # Option Z: register the JAX CVODE callback factory when
            # the flag is on. No-op when the flag is off.
            AragogRunner._maybe_install_jax_cvode_factory(config, interior_o, dirs['output'])
            _t_after_factory = time.perf_counter()
            if os.environ.get('PROTEUS_CI_NIGHTLY') == '1':
                log.info(
                    'aragog diag: first-call phases setup=%.2fs initialize=%.2fs '
                    'jax_cvode_factory=%.2fs',
                    _t_init - _t_setup,
                    _t_after_init - _t_init,
                    _t_after_factory - _t_after_init,
                )
            S_last = getattr(interior_o, '_last_entropy', None)
            n_stag = getattr(interior_o.aragog_solver, '_n_stag', None)
            if pending is not None and (S_last is None or len(S_last) != n_stag):
                raise RuntimeError(
                    'Resume: the solver is on the structure of the interior snapshot, and the '
                    f'snapshot entropy ({None if S_last is None else len(S_last)} values) does '
                    f'not fit its {n_stag} cells. Run again from t = 0.'
                )
            if config.params.resume and getattr(interior_o, '_last_entropy', None) is not None:
                # Restore the evolved entropy field from the last NetCDF
                # snapshot. Without this, _set_entropy_ic overwrites the
                # solver with the t=0 isentrope, causing remelting.
                solver = interior_o.aragog_solver
                S_snap = interior_o._last_entropy
                n_stag = getattr(solver, '_n_stag', len(S_snap))
                aragog_resume.refuse_another_mesh(
                    dirs['output'],
                    float(hf_row['Time']),
                    solver._r_basic_flat,
                    config.interior_energetics.aragog,
                    int(config.interior_energetics.num_levels),
                    'the config of the resume',
                )

                if len(S_snap) != n_stag:
                    log.error(
                        'Entropy snapshot length %d != mesh staggered nodes %d. '
                        'The mesh changed between the original run and resume. '
                        'Falling back to fresh IC.',
                        len(S_snap),
                        n_stag,
                    )
                    AragogRunner._set_entropy_ic(config, interior_o, dirs['output'], hf_row)
                else:
                    # Restore the snapshot's energy_balance or core_module CMB entropy gradient. Else
                    # set_initial_entropy restarts it from a bottom-cell finite
                    # difference, which spikes the CMB flux on the first resumed step.
                    if config.interior_energetics.aragog.core_bc in (
                        'energy_balance',
                        'core_module',
                    ):
                        dSdr_cmb = getattr(interior_o, '_last_dSdr_cmb', None)
                        if dSdr_cmb is None:
                            log.warning(
                                'Snapshot CMB entropy gradient is %s; it restarts from '
                                'the finite difference of the restored profile.',
                                getattr(interior_o, '_last_dSdr_cmb_status', 'absent'),
                            )
                        solver.set_initial_dSdr_cmb(dSdr_cmb)
                    if config.interior_energetics.aragog.core_bc == 'core_module':
                        aragog_core.restore_core_start(hf_row, interior_o, solver)
                        # The structure of the resumed row is not always the snapshot's.
                        aragog_core.carry_core_across_update(
                            hf_row,
                            interior_o,
                            solver,
                            aragog_core.snapshot_core_state(interior_o, solver),
                        )
                    # The stored lid first: a new solver otherwise starts the phantom lid, which
                    # refuses a top cell less than 1 J/kg/K above its solidus.
                    restore_lid_start(
                        solver,
                        dirs['output'],
                        hf_row['Time'],
                        cover=hf_row.get('lid_weight'),
                        remnant=hf_row.get('lid_remnant_heat', 0.0),
                    )
                    solver.set_initial_entropy(S_snap)
                    log.info(
                        'Restored entropy IC from snapshot: S_mean=%.1f J/kg/K',
                        float(np.mean(S_snap)),
                    )
                    if pending is not None:
                        AragogRunner._replay_structure_update(
                            config, hf_row, interior_o, dt, hf_all=hf_all
                        )
            else:
                # Fresh run: set entropy IC from Zalmoxis T(r) profile
                AragogRunner._set_entropy_ic(config, interior_o, dirs['output'], hf_row)
                AragogRunner._verify_entropy_ic(
                    config,
                    interior_o,
                    dirs['output'],
                    hf_row=hf_row,
                )
        else:
            # Track how long Aragog has been integrating on a stale
            # Zalmoxis structure. The interior_o.structure_stale flag is set
            # by the wrapper's fall-back path on Zalmoxis non-convergence and
            # cleared on the next successful Zalmoxis call. Surfacing this
            # counter at INFO makes the silent-stale-mesh window visible in
            # proteus_00.log; the hard-fail policy lives in the
            # wrapper's _ZALMOXIS_MAX_CONSECUTIVE_FAILS budget.
            if interior_o.structure_stale:
                interior_o._stale_struct_steps += 1
                log.info(
                    'Aragog re-running on stale Zalmoxis structure '
                    '(consecutive stale steps = %d, R_int=%.4e m, '
                    'M_int=%.4e kg from last successful re-solve)',
                    interior_o._stale_struct_steps,
                    float(hf_row.get('R_int', 0.0)),
                    float(hf_row.get('M_int', 0.0)),
                )
            else:
                interior_o._stale_struct_steps = 0
            AragogRunner._apply_structure_update(config, hf_row, interior_o, dt, hf_all=hf_all)

    @staticmethod
    def _apply_structure_update(
        config: Config,
        hf_row: dict,
        interior_o: Interior_t,
        dt: float,
        hf_all: pd.DataFrame | None = None,
    ):
        """Move the solver to the structure of ``hf_row`` and hand it its entropy again."""
        if interior_o.ic == 1:
            AragogRunner.update_structure(config, hf_row, interior_o)
            interior_o.aragog_solver.parameters.energy.tidal_array = interior_o.tides
            # Preserve the evolved S field across equilibration resets.
            # Use entropy_staggered accessor (handles variable state
            # vector sizes depending on core BC mode).
            sol = interior_o.aragog_solver.solution
            if sol is not None and sol.y.size > 0:
                S_block = interior_o.aragog_solver.entropy_staggered
                S_last = S_block[:, -1] if S_block.ndim > 1 else S_block
                interior_o._last_entropy = S_last
        else:
            AragogRunner.update_structure(config, hf_row, interior_o)
            AragogRunner.update_solver(
                dt, hf_row, interior_o, hf_all=hf_all, atmosphere=config.atmos_clim.module
            )
        # Refresh before reset() to evaluate new mesh pressures against
        # the updated table ceiling on impact steps.
        AragogRunner._refresh_entropy_eos(config, interior_o)
        solver = interior_o.aragog_solver
        core_bc = config.interior_energetics.aragog.core_bc
        before = aragog_core.core_state(solver) if core_bc == 'core_module' else None
        if core_bc == 'energy_balance':
            heat_before = aragog_core_balance.heat_before_update(interior_o, solver)
        # A re-melt leaves no solution, from which reset() alone would book no compression work.
        remelted = (
            getattr(interior_o, 'remelt_pending_reset', False) and solver._solution is None
        )
        if remelted:
            solver._solution = state_solution(solver._S0, hf_row['Time'], hf_row)
        try:
            solver.reset()
        finally:
            if remelted:
                solver._solution = None
        if config.interior_energetics.aragog.lid_mush_base:
            hf_row['lid_struct_dP'], hf_row['lid_struct_dF'] = solver.lid_structure_change
        interior_o.remelt_pending_reset = False
        if core_bc == 'core_module':
            # An impact refit covers the structure change of its reset.
            if getattr(interior_o, '_core_refit_pending', None) is not None:
                refit_core_at_reset(hf_row, interior_o, solver)
            else:
                aragog_core.carry_core_across_update(hf_row, interior_o, solver, before)
        # Restore entropy from previous solve. Known gap: cached _last_entropy
        # is not bounds-checked against the regenerated [S_min, S_max].
        if hasattr(interior_o, '_last_entropy') and interior_o._last_entropy is not None:
            interior_o.aragog_solver.set_initial_entropy(interior_o._last_entropy)
            if core_bc == 'energy_balance':
                aragog_core_balance.book_core_across_update(interior_o, solver, heat_before)

    @staticmethod
    def _pending_structure_update(
        config: Config, hf_row: dict, hf_all: pd.DataFrame | None, dirs: dict
    ) -> tuple[dict, str] | None:
        """Earlier row and mesh file a resume must build the solver on, or None.

        None for a fresh run, a structure module other than Zalmoxis, and a snapshot
        that is already on the structure of ``hf_row``. A pending update is reported
        in the log and not replayed, so that the run is set up on its row alone, with
        a core boundary condition outside ``_REPLAY_CORE_BCS`` and when a giant
        impact landed between the snapshot structure and the row.
        """
        if not config.params.resume or hf_all is None:
            return None
        if config.interior_struct.module != 'zalmoxis':
            return None
        pending = aragog_resume.pending_structure_update(
            dirs['output'], hf_row, hf_all, int(config.interior_energetics.num_levels)
        )
        if pending is None:
            return None
        core_bc = config.interior_energetics.aragog.core_bc
        impacts = float(hf_row.get('n_impacts_applied', 0.0))
        if core_bc in _REPLAY_CORE_BCS and impacts == pending[0].get('n_impacts_applied', 0.0):
            return pending
        reason = f"core_bc = '{core_bc}'"
        if core_bc in _REPLAY_CORE_BCS:
            reason = 'a giant impact between the snapshot and the row'
        log.warning(
            'Resume: a structure update was pending at the stop. With %s the solver is '
            'built on the structure of the row and the update is not replayed from the '
            'earlier mesh: the first step records no compression work, and the entropy is '
            'carried by node and not by mass parcel.',
            reason,
        )
        return None

    @staticmethod
    def _replay_structure_update(
        config: Config,
        hf_row: dict,
        interior_o: Interior_t,
        dt: float,
        hf_all: pd.DataFrame | None = None,
    ):
        """Apply the structure update that was pending when the resumed run stopped.

        The solver is on the structure of its snapshot, with the snapshot state as
        its start vector. It moves to the structure of ``hf_row`` through the update
        a running loop makes, which carries the entropy by mass parcel from the
        earlier mesh. That update measures the compression work [J] only from a
        solution, so the start vector is handed to the solver as one for the length
        of the update. The private solver names used are ``_solution`` and ``_S0``,
        and ``_last_compression_J`` is read for the log line.
        """
        solver = interior_o.aragog_solver
        previous = getattr(solver, '_solution', None)
        try:
            solver._solution = state_solution(solver._S0, hf_row['Time'], hf_row)
            AragogRunner._apply_structure_update(config, hf_row, interior_o, dt, hf_all=hf_all)
        finally:
            solver._solution = previous
        log.info(
            'Resume: applied the structure update that was pending at the stop '
            '(compression work %.6e J).',
            solver._last_compression_J,
        )

    @staticmethod
    def setup_solver(
        config: Config,
        hf_row: dict,
        interior_o: Interior_t,
        outdir: str,
        mesh_file: str | None = None,
    ):
        rtol = float(config.interior_energetics.rtol)
        solver = _SolverParameters(
            start_time=0,
            end_time=0,
            # rtol and atol (temperature-equivalent) from config.
            # Aragog's state is entropy, but users specify temperature-
            # scale atol for intuitive tuning (default 0.01 K resolves
            # typical magma-ocean cooling rates).
            atol=float(config.interior_energetics.aragog.atol_temperature_equivalent),
            rtol=rtol,
            # an accepted state outside the EOS tables raises; the retry ladder halves the step
            # and the run stops with status 21 after the last attempt
            strict_accepted_range=True,
        )
        if rtol <= _TIGHT_RTOL:
            log.info(
                'Aragog rtol %.2e: a CV_TOO_MUCH_WORK retry relaxes rtol to at most %.2e, '
                'then halves the step.',
                rtol,
                rtol * _TIGHT_RTOL_CEILING,
            )

        # Surface boundary condition mode (matches SPIDER wrapper):
        # - 'flux' (default): outer_bc=4, consume hf_row['F_atm'] unchanged.
        # - 'grey_body': outer_bc=1, Aragog recomputes
        #   emissivity * sigma * (T_surf^4 - T_eqm^4) per CVode substep using
        #   the current top-cell T. emissivity=1 matches SPIDER's -emissivity0
        #   setting for parity runs, so both solvers follow the identical
        #   physical law.
        _aragog_outer_bc = 1 if config.interior_energetics.surface_bc_mode == 'grey_body' else 4
        # Core BC mode (modes in config._interior.Aragog); the attrs schema restricts it to the
        # five valid modes, so it is used directly, with no fallback that could swap the model.
        core_bc_str = config.interior_energetics.aragog.core_bc
        core_module_params = None
        if core_bc_str == 'core_module':
            core_module_params = aragog_core.core_module_params(
                config, hf_row, interior_o, outdir
            )

        lid_kw = {}
        if config.interior_energetics.aragog.lid_mush_base:
            lid_kw['lid_delta_on'] = lid_delta_on_of(config)
            log.info(
                'Aragog sub-grid lid onset thickness lid_delta_on = %.6g m',
                lid_kw['lid_delta_on'],
            )
            lid_kw.update(_lid_supply_options(config))
            floor = config.interior_energetics.kappah_floor
            if lid_kw.get('lid_base_supply') and floor > _LID_SUPPLY_FLOOR_MAX:
                log.warning(
                    'kappah_floor = %.3g m2/s makes a late lid too thin with lid_base_supply; '
                    'set interior_energetics.kappah_floor = 1e-6',
                    floor,
                )

        boundary_conditions = _BoundaryConditionsParameters(
            # 4 = prescribed heat flux (PROTEUS coupling mode, from hf_row['F_atm'])
            # 1 = native grey-body (emissivity * sigma * (T^4 - T_eqm^4))
            outer_boundary_condition=_aragog_outer_bc,
            # first guess surface heat flux [W/m2] (only used if outer_bc=4)
            outer_boundary_value=hf_row['F_atm'],
            # 1 = core cooling model
            # 2 = prescribed heat flux
            # 3 = prescribed temperature
            inner_boundary_condition=(1),
            # core temperature [K], if inner_boundary_condition = 3
            inner_boundary_value=(4000),
            # only used in gray body BC, outer_boundary_condition = 1
            emissivity=1,
            # only used in gray body BC, outer_boundary_condition = 1
            equilibrium_temperature=hf_row['T_eqm'],
            # used if inner_boundary_condition = 1
            core_heat_capacity=get_core_heatcap(config, hf_row),
            # core T_avg/T_cmb ratio from adiabatic gradient (Bower+2018 Table 2)
            tfac_core_avg=config.interior_energetics.core_tfac_avg,
            # ultra-thin boundary layer parameterization (Bower et al. 2018, Eq. 18)
            param_utbl=config.interior_energetics.param_utbl,
            param_utbl_const=config.interior_energetics.param_utbl_const,
            # core BC mode (the 'energy_balance' option is available)
            core_bc=core_bc_str,
            subgrid_lid=config.interior_energetics.aragog.lid_mush_base,
            lid_mush_base=config.interior_energetics.aragog.lid_mush_base,
            core_module_params=core_module_params,
            surface_temperature=_surface_temperature_of_row(hf_row),
            **lid_kw,
        )

        # Define the inner_radius for the mesh.
        # Prefer hf_row['R_core'] (set by the structure module) over
        # config.core_frac * R_int, because the dummy structure uses
        # Noack & Lasbleis 2020 scaling that gives a different R_core/R_int
        # ratio than the config core_frac. SPIDER reads R_core from the
        # mesh file (which the dummy structure writes), so Aragog must use
        # the same value to ensure both solvers operate on the same domain.
        if config.interior_struct.module in ('spider', 'dummy'):
            R_core_hf = hf_row.get('R_core', 0)
            if R_core_hf and R_core_hf > 0:
                inner_radius = R_core_hf
            else:
                inner_radius = config.interior_struct.core_frac * hf_row['R_int']
        elif config.interior_struct.module == 'zalmoxis':
            inner_radius = hf_row.get(
                'R_core', config.interior_struct.core_frac * hf_row['R_int']
            )
        else:
            raise ValueError(
                f"Aragog: unsupported interior_struct.module = '{config.interior_struct.module}'"
            )

        mesh = _MeshParameters(
            # planet radius [m]
            outer_radius=hf_row['R_int'],
            # core radius [m]
            inner_radius=inner_radius,
            # basic nodes
            number_of_nodes=config.interior_energetics.num_levels,
            mixing_length_profile=(
                'nearest_boundary'
                if config.interior_energetics.mixing_length == 'nearest'
                else 'constant'
            ),
            core_density=resolve_core_density(config, hf_row, outdir, mesh_file),
            eos_method=1,  # 1: Adams-Williamson / 2: User defined
            surface_density=config.interior_energetics.adams_williamson_rhos,
            gravitational_acceleration=hf_row['gravity'],  # [m/s-2]
            adiabatic_bulk_modulus=config.interior_energetics.adiabatic_bulk_modulus,
            adams_williamson_beta=config.interior_energetics.adams_williamson_beta,
            mass_coordinates=config.interior_energetics.aragog.mass_coordinates,
            cmb_cell_thickness=config.interior_energetics.aragog.cmb_cell_thickness,
            surface_cell_thickness=config.interior_energetics.aragog.surface_cell_thickness,
            # Upper BC of the Adams-Williamson P(r) integration, set once here
            # and not updated later: 0 in a fresh run (no atmosphere step yet);
            # a resume restores the run's value in update_solver. bar -> Pa.
            surface_pressure=float(hf_row.get('P_surf', 0.0)) * 1e5,
        )

        # Use the external mesh file when available (dummy or Zalmoxis).
        # The dummy structure writes spider_mesh.dat with uniform
        # rho_mantle from Noack & Lasbleis 2020. SPIDER reads this file
        # directly. Without eos_method=2, Aragog builds its own A-W
        # exponential profile which gives 7.5% more mass (rho varies
        # 4079-6044 vs uniform 4432). Using the same mesh file ensures
        # identical cell masses, pressure, gravity, and domain geometry.
        spider_mesh = os.path.join(outdir, 'data', 'spider_mesh.dat')
        if config.interior_struct.module in ('spider', 'dummy') and os.path.isfile(spider_mesh):
            mesh.eos_method = 2
            mesh.eos_file = spider_mesh
        elif config.interior_struct.module == 'zalmoxis':
            mesh.eos_method = 2  # User-defined EOS based on Zalmoxis
            # Zalmoxis output file with mantle parameters, or the given copy of one.
            mesh.eos_file = mesh_file or os.path.join(outdir, 'data', 'zalmoxis_output.dat')

        # Per-cell step caps: each is a SUNDIALS root function that ends the
        # interior sub-solve when a cell's per-step change reaches the cap. On a
        # benign freezing-front crossing this slices the coupled step and drives
        # the reported CMB heat flux briefly negative, so the caps are off by
        # default (schema 0.0 and the -1.0 off sentinel both resolve to no cap).
        ar = config.interior_energetics.aragog
        phi_step_cap = _effective_phi_step_cap(config)
        temperature_step_cap = _effective_temperature_step_cap(config)
        entropy_step_cap = _effective_entropy_step_cap(config)
        global _effective_caps_logged
        if not _effective_caps_logged:
            log.info(
                'Effective interior step caps: phi=%.3g, T=%.3g K, S=%.3g J/kg/K',
                phi_step_cap,
                temperature_step_cap,
                entropy_step_cap,
            )
            _effective_caps_logged = True

        energy_kwargs = dict(
            conduction=config.interior_energetics.trans_conduction,
            convection=config.interior_energetics.trans_convection,
            gravitational_separation=(config.interior_energetics.trans_grav_sep),
            mixing=config.interior_energetics.trans_mixing,
            radionuclides=config.interior_energetics.heat_radiogenic,
            tidal=config.interior_energetics.heat_tidal,
            tidal_array=interior_o.tides,
            kappah_floor=config.interior_energetics.kappah_floor,
            # The JAX path reads both eddy diffusivities from PhaseParams (aragog_phase.py).
            eddy_diffusivity_thermal=float(config.interior_energetics.eddy_diffusivity_thermal),
            eddy_diffusivity_chemical=float(
                config.interior_energetics.eddy_diffusivity_chemical
            ),
            phase_smoothing=config.interior_energetics.aragog.phase_smoothing,
            solver_method=config.interior_energetics.aragog.solver_method,
            use_jax_jacobian=(config.interior_energetics.aragog.backend == 'jax'),
            phi_step_cap=phi_step_cap,
            temperature_step_cap=temperature_step_cap,
            entropy_step_cap=entropy_step_cap,
            phase_boundary_entropy_margin=float(ar.phase_boundary_entropy_margin),
            # 'rate' is Aragog's default; passing it unset keeps its fallback notes at INFO.
            phase_boundary_cap='fixed' if ar.phase_boundary_cap == 'fixed' else None,
        )
        # The optional stepping controls need a paired Aragog. An older Aragog drops them and
        # falls back to its defaults (no caps, 200 J/kg/K margin, fixed cap); a warning names
        # each dropped step cap or margin the config sets away from that default.
        _unsupported = _unsupported_energy_fields()
        _active = {
            'temperature_step_cap': temperature_step_cap > 0.0,
            'entropy_step_cap': entropy_step_cap > 0.0,
            'phase_boundary_entropy_margin': float(ar.phase_boundary_entropy_margin)
            != _ARAGOG_DEFAULT_PHASE_BOUNDARY_MARGIN,
        }
        _dropped_active = {k for k in _unsupported if _active.get(k)}
        if _dropped_active:
            log.warning(
                'Installed Aragog does not support %s; the affected interior '
                'stepping control(s) fall back to Aragog defaults. Update '
                'Aragog to enable them.',
                ', '.join(sorted(_dropped_active)),
            )
        for _key in _unsupported:
            energy_kwargs.pop(_key, None)
        energy = _EnergyParameters(**energy_kwargs)

        # Define initial conditions for prescribing temperature profile
        if config.interior_struct.module in ('spider', 'dummy'):
            initial_condition_temperature_profile = 3
            init_file_temperature_profile = os.path.join(FWL_DATA_DIR, '')
        elif config.interior_struct.module == 'zalmoxis':
            _key = energetics_eos_key(config.interior_struct.zalmoxis.mantle_eos) or ''
            if _key.startswith(TDEP_EOS_PREFIXES):
                # When using Zalmoxis with temperature-dependent silicate EOS, set initial condition to user-defined temperature field (from file) in Aragog
                initial_condition_temperature_profile = 2
                init_file_temperature_profile = os.path.join(
                    outdir, 'data', 'zalmoxis_output_temp.txt'
                )
            elif _key.startswith('PALEOS:'):
                # IC=3 on the entropy tables; _verify_entropy_ic then compares it with an
                # independent PALEOS adiabat and logs a difference above 1%.
                initial_condition_temperature_profile = 3
                init_file_temperature_profile = ''
            else:
                # Otherwise, use the initial condition from aragog config
                initial_condition_temperature_profile = 3
                init_file_temperature_profile = os.path.join(FWL_DATA_DIR, '')
        else:
            raise ValueError(
                f"Aragog IC: unsupported interior_struct.module = '{config.interior_struct.module}'"
            )

        # When initial_thermal_state = 'self_consistent', Zalmoxis computes
        # T_surface from accretion + differentiation energy (White+Li 2025)
        # and passes it via hf_row. This overrides the config tsurf_init.
        tsurf_init = config.planet.tsurf_init
        T_surface_computed = hf_row.get('T_surface_initial', 0)
        if T_surface_computed and T_surface_computed > 0:
            log.info(
                'Overriding tsurf_init with self-consistent thermal state: %.0f K -> %.0f K',
                tsurf_init,
                T_surface_computed,
            )
            tsurf_init = T_surface_computed

        initial_condition = _InitialConditionParameters(
            # 1 = linear profile
            # 2 = user-defined profile
            # 3 = adiabatic profile
            initial_condition=initial_condition_temperature_profile,
            # initial top temperature (K)
            surface_temperature=tsurf_init,
            basal_temperature=7000.0,
            init_file=init_file_temperature_profile,
        )

        # Constant-properties mode: skip all EOS table setup. The
        # EntropyPhaseEvaluator._update_const() path uses analytical
        # formulas only, but the EntropySolver still requires an EntropyEOS
        # for mesh construction. Use the bundled SPIDER tables as a dummy.
        if config.interior_energetics.const_properties:
            spider_submod = (
                Path(__file__).resolve().parent.parent.parent
                / 'SPIDER'
                / 'lookup_data'
                / '1TPa-dK09-elec-free'
            )
            if spider_submod.is_dir():
                LOOK_UP_DIR = spider_submod
            else:
                LOOK_UP_DIR = Path(outdir) / 'data' / 'spider_eos'

        # Phase-property tables (Cp, alpha, density, entropy) from PALEOS only with a
        # generated PALEOS set, preferring PALEOS-2phase: its separate solid/liquid tables
        # avoid the unified table's artifacts at the melting curve.
        elif generates_paleos_tables(config.interior_struct):
            from proteus.interior_struct.zalmoxis import load_zalmoxis_material_dictionaries

            mat_dicts = load_zalmoxis_material_dictionaries()

            mass_tot = config.planet.mass_tot or 1.0
            # P_max for the Aragog phase-boundary + lookup table grid.
            # The grid must reach the planet's CMB pressure so the mantle
            # does not read an extrapolated phase boundary at the table
            # edge. For 5 M_Earth the actual P_cmb is ~670 GPa, so a flat
            # 200 GPa cap would leave ~70% of the mantle on an
            # extrapolated boundary. The PALEOS-2phase EOS tables extend
            # to 100 TPa (header, paleos_mgsio3_tables_pt_proteus_*.dat); the
            # Fei+2021 melting curve is fit up to ~1 TPa but the functional
            # form (Simon-Glatzel power law) extrapolates smoothly higher.
            # Cap at 10 TPa so the grid can cover very massive rocky planets
            # without hitting the table edge. Mass scaling keeps the table
            # compact for sub-Earth / Earth-mass configs.
            P_max = min(1.0e13, 150e9 * mass_tot + 200e9)
            LOOK_UP_DIR = Path(outdir) / 'data' / 'aragog_pt'

            # Try PALEOS-2phase first (separate solid/liquid tables). Pick
            # the 2-phase registry key that matches the requested EOS family
            # so PALEOS-API runs consume API-generated tables (not the
            # shipped-Zenodo ones that live under the PALEOS-2phase key).
            # The -highres variant (Zenodo 25242964, 600 pts/decade) is
            # opt-in; default is the 150-pts/decade tables.
            from proteus.interior_struct.zalmoxis import twophase_registry_key

            _twophase_key = twophase_registry_key(config.interior_struct.zalmoxis.mantle_eos)
            twophase_entry = mat_dicts.get(_twophase_key, {})
            # PALEOS-API entries carry grid metadata, not file paths. Materialise
            # cached .dat paths now so the `eos_file` lookups below find concrete
            # files. No-op for shipped PALEOS-2phase entries.
            if twophase_entry and _twophase_key.startswith('PALEOS-API'):
                from proteus.interior_struct.zalmoxis import resolve_paleos_api

                resolve_paleos_api(_twophase_key, twophase_entry)
            solid_eos = twophase_entry.get('solid_mantle', {}).get('eos_file', '')
            liquid_eos = twophase_entry.get('melted_mantle', {}).get('eos_file', '')
            has_2phase = (
                solid_eos
                and os.path.isfile(solid_eos)
                and liquid_eos
                and os.path.isfile(liquid_eos)
            )

            # Aragog's per-phase P-T property tables come from the two-phase
            # solid/liquid tables for every PALEOS mantle, also for the unified
            # "PALEOS:MgSiO3" structure; a run reuses its own aragog_pt tables.
            if (LOOK_UP_DIR / 'density_melt.dat').is_file():
                log.info('PALEOS-2phase tables already exist, skipping generation')
            elif has_2phase:
                from zalmoxis.eos_export import generate_aragog_pt_tables_2phase

                log.info('Generating phase-specific Aragog P-T tables from PALEOS-2phase')
                generate_aragog_pt_tables_2phase(
                    solid_eos_file=solid_eos,
                    liquid_eos_file=liquid_eos,
                    P_range=(1e5, P_max),
                    n_P=200,
                    n_T=200,
                    output_dir=LOOK_UP_DIR,
                )
            else:
                from proteus.interior_struct.zalmoxis import ZalmoxisMissingEOSFilesError

                missing = [
                    p or f'{phase} table (no registry path)'
                    for phase, p in (('solid', solid_eos), ('liquid', liquid_eos))
                    if not (p and os.path.isfile(p))
                ]
                raise ZalmoxisMissingEOSFilesError(
                    f'PALEOS 2-phase MgSiO3 tables {_twophase_key} not found: {", ".join(missing)}. '
                    'Download them with `proteus get interiordata --config-path <config.toml>`. '
                    f'{RELOCATE_HINT}'
                )
        else:
            # Fetched Wolf and Bower 2018 tables, used when eos_dir is None or its
            # dynamic path holds no tables (it is filled only for generated PALEOS tables).
            default_lookup = resolve_lookup_table_dir(data_root=FWL_DATA_DIR)
            if config.interior_struct.eos_dir is None:
                LOOK_UP_DIR = default_lookup
            else:
                LOOK_UP_DIR = (
                    FWL_DATA_DIR
                    / 'interior_lookup_tables'
                    / 'EOS'
                    / 'dynamic'
                    / config.interior_struct.eos_dir
                    / 'P-T'
                )
                if not (LOOK_UP_DIR / 'heat_capacity_melt.dat').is_file():
                    LOOK_UP_DIR = default_lookup
        solidus_path, liquidus_path = _melting_curve_files(config, outdir)

        # check data exist
        if not (LOOK_UP_DIR / 'heat_capacity_melt.dat').is_file():
            raise MissingDataError(
                f'Aragog lookup data not found at {LOOK_UP_DIR}. Fetch it with '
                f"'proteus get interiordata --config-path <your config>'. {RELOCATE_HINT}"
            )

        # Entropy tables (optional): enable entropy-conserving adiabatic IC.
        # Generated by Zalmoxis from the same PALEOS data as Cp/alpha/rho.
        entropy_melt = LOOK_UP_DIR / 'entropy_melt.dat'
        entropy_solid = LOOK_UP_DIR / 'entropy_solid.dat'
        entropy_melt_arg = str(entropy_melt) if entropy_melt.is_file() else ''
        entropy_solid_arg = str(entropy_solid) if entropy_solid.is_file() else ''
        if entropy_melt_arg:
            log.info('Entropy tables found: enabling entropy-conserving adiabat IC')
        else:
            log.info('No entropy tables: Aragog will use single-phase dTdPs adiabat')

        phase_liquid = _PhaseParameters(
            density=LOOK_UP_DIR / 'density_melt.dat',
            viscosity=10.0 ** float(config.interior_energetics.melt_log10visc),
            heat_capacity=LOOK_UP_DIR / 'heat_capacity_melt.dat',
            melt_fraction=1,
            thermal_conductivity=float(config.interior_energetics.melt_cond),
            thermal_expansivity=LOOK_UP_DIR / 'thermal_exp_melt.dat',
            entropy=entropy_melt_arg,
        )

        phase_solid = _PhaseParameters(
            density=LOOK_UP_DIR / 'density_solid.dat',
            viscosity=10.0 ** float(config.interior_energetics.solid_log10visc),
            heat_capacity=LOOK_UP_DIR / 'heat_capacity_solid.dat',
            melt_fraction=0,
            thermal_conductivity=float(config.interior_energetics.solid_cond),
            thermal_expansivity=LOOK_UP_DIR / 'thermal_exp_solid.dat',
            entropy=entropy_solid_arg,
            **solid_rheology_kwargs(config),
        )

        phase_mixed = build_mixed_phase_params(config, solidus_path, liquidus_path)

        radionuclides = []
        if config.interior_energetics.heat_radiogenic:
            # Inventory and its model time [yr], heating clipped at the model start
            inventory, radio_t0 = radiogenic_inputs(config)
            for _iso, _cnc, _abund in inventory:
                radionuclides.append(
                    _Radionuclide(
                        name=_iso,
                        t0_years=radio_t0,
                        abundance=_abund,
                        concentration=_cnc,
                        heat_production=radnuc_data[_iso]['heatprod'],
                        half_life_years=radnuc_data[_iso]['halflife'],
                    )
                )

        param = Parameters(
            boundary_conditions=boundary_conditions,
            energy=energy,
            initial_condition=initial_condition,
            mesh=mesh,
            phase_solid=phase_solid,
            phase_liquid=phase_liquid,
            phase_mixed=phase_mixed,
            radionuclides=radionuclides,
            solver=solver,
        )
        if mesh_file and mesh.eos_file == mesh_file:
            # The mesh arrays are loaded from the copy; every reset reads the file of the run.
            mesh.eos_file = os.path.join(outdir, 'data', 'zalmoxis_output.dat')

        # Load PALEOS P-S EOS tables for entropy solver.
        # Skip entirely in const_properties mode (no table lookups needed).
        nightly_strict = os.environ.get('PROTEUS_CI_NIGHTLY') == '1'
        _t_pre_eos = time.perf_counter()
        if config.interior_energetics.const_properties:
            entropy_eos = None
            log.info('const_properties=True: skipping EOS table loading')
        else:
            spider_eos_dir = interior_o._spider_eos_dir
            if spider_eos_dir and os.path.isdir(spider_eos_dir):
                entropy_eos = _cached_entropy_eos(str(spider_eos_dir))
            else:
                fallback_dir = Path(outdir) / 'data' / 'spider_eos'
                if fallback_dir.is_dir():
                    entropy_eos = _cached_entropy_eos(str(fallback_dir))
                else:
                    raise MissingDataError(
                        f'PALEOS P-S tables not found. Aragog entropy solver '
                        f'requires P-S tables. Checked: {spider_eos_dir}, {fallback_dir}. '
                        "Fetch them with 'proteus get interiordata --config-path "
                        f"<your config>'. {RELOCATE_HINT}"
                    )
            # Only a structure P_cmb (Zalmoxis) is checked; the tolerance absorbs rounding.
            P_cmb = hf_row.get('P_cmb')
            if P_cmb and P_cmb > float(entropy_eos.P_max) * (1.0 + 1e-9):
                log.warning(
                    'P_cmb=%.0f GPa is above the %.0f GPa edge of the P-S tables; '
                    'the deep mantle reads values at the table edge.',
                    P_cmb / 1e9,
                    entropy_eos.P_max / 1e9,
                )
        _t_post_eos = time.perf_counter()
        interior_o.aragog_solver = EntropySolver(param, entropy_eos)
        _t_post_solver = time.perf_counter()
        if nightly_strict:
            log.info(
                'aragog diag: setup_solver phases entropy_eos=%.2fs entropy_solver=%.2fs',
                _t_post_eos - _t_pre_eos,
                _t_post_solver - _t_post_eos,
            )

    @staticmethod
    def _store_profiles(interior_o: Interior_t, out) -> None:
        """Store the profiles of a solver state on ``interior_o`` for the other modules.

        Parameters
        ----------
        interior_o : Interior_t
            Interior state receiving phi, visc, density, radius, mass, temp and
            pres, and at the basic nodes the melt fraction, mixture density,
            phase-boundary densities and gravity that the trapping step drains
            the freezing front with. The blended viscosity ``visc`` is the one
            the trapping step compacts the mush with.
        out : SolverOutput
            Solver state; ``r_basic`` stays in metres, as the structure update
            compares it with the core radius in metres.
        """
        # Only the trapping step reads these, and it falls back when one is absent.
        interior_o.phi_b = getattr(out, 'phi_basic', None)
        interior_o.rho_b = getattr(out, 'rho_basic', None)
        for name in ('rho_solid_b', 'rho_melt_b', 'g_b'):
            setattr(interior_o, name, getattr(out, name, None))
        # The metal-saturation relaxation reads it (interior_chem/metal_relaxation.py).
        interior_o.eddy_diff_b = getattr(out, 'eddy_diff', None)
        interior_o.phi = out.phi_stag
        interior_o.visc = out.visc_stag
        interior_o.density = out.rho_stag
        interior_o.radius = out.r_basic
        interior_o.mass = out.mass_stag
        interior_o.temp = out.T_stag
        interior_o.pres = out.P_stag

    @staticmethod
    def _refresh_entropy_eos(config: Config, interior_o: Interior_t) -> None:
        """Point the solver at the P-S tables as they stand now.

        The solver keeps whatever table object it was built with, and the tables
        are rewritten whenever the structure solve reruns, with a pressure
        ceiling that grows with the planet. ``solver.entropy_eos`` is read live
        throughout the solve (the RHS, the per-call energy integrals, and the
        compression-work diagnostic inside ``reset()``), so a stale object
        misreports the energy budget on exactly the runs that outgrow their
        starting table. The loader is cached on file stamps, so an
        unchanged table avoids reloading.

        Parameters
        ----------
        config : Config
            PROTEUS configuration; a const-properties run carries no tables.
        interior_o : Interior_t
            Interior state holding the live Aragog solver.
        """
        if config.interior_energetics.const_properties:
            return
        solver = getattr(interior_o, 'aragog_solver', None)
        eos_dir = getattr(interior_o, '_spider_eos_dir', '')
        if solver is None or not eos_dir or not os.path.isdir(str(eos_dir)):
            return
        solver.entropy_eos = _cached_entropy_eos(str(eos_dir))

    @staticmethod
    def _maybe_install_jax_cvode_factory(
        config: Config, interior_o: Interior_t, outdir: str | None = None
    ) -> None:
        """Install a JAX CVODE callback factory on the solver (option Z).

        Activated only when ``config.interior_energetics.aragog.backend ==
        'jax'``. Builds the JAX pytrees (EOS, phase, mesh, boundary,
        heating) from PROTEUS config + the initialized solver state
        and registers a factory with the solver. The factory is called
        once per ``solver.solve()`` with the solver's nondim scales and
        returns the ``(rhs_fn, jac_fn)`` pair that CVODE consumes.

        No-op (silent) for backend='numpy'. When backend='jax' but
        JAX import or pytree construction fails, logs a warning and
        leaves the factory unset so the solver falls back to the
        default finite-difference Jacobian path, except for JAX phase parameters
        in another separation buoyancy than the config, which raise
        ``BuoyancyMismatchError``. When
        ``interior_o._spider_eos_dir`` is empty or missing, the EOS is read
        from ``outdir/data/spider_eos``, the directory ``setup_solver`` uses.
        """
        use_jax_jac = config.interior_energetics.aragog.backend == 'jax'
        if not use_jax_jac:
            return

        # Nightly CI escalates every fallback path to a hard failure so the
        # tests cannot silently pass on the FD Jacobian when they claim to
        # exercise the production JAX + analytic-Jacobian path.
        nightly_strict = os.environ.get('PROTEUS_CI_NIGHTLY') == '1'

        solver = interior_o.aragog_solver
        if solver is None:
            msg = "backend='jax' but aragog_solver is None; skipping factory install."
            if nightly_strict:
                raise RuntimeError(msg)
            log.warning(msg)
            return

        # Pre-initialise the discrimination counter so a test that fails to
        # install the factory (e.g. JAX stack missing on a non-nightly run)
        # reads 0 rather than raising AttributeError.
        solver._jax_factory_call_count = 0

        try:
            import jax.numpy as jnp
            from aragog.jax.phase import MeshArrays
            from aragog.jax.solver import BoundaryParams
            from aragog.solver.cvode_jax import build_jax_rhs_and_jacobian
            # EntropyEOS_JAX is imported lazily by _cached_entropy_eos_jax.
        except ImportError as exc:
            msg = (
                f'Option Z requested but JAX stack is not importable '
                f'({exc}); falling back to FD Jacobian.'
            )
            if nightly_strict:
                raise RuntimeError(msg) from exc
            log.warning(msg)
            return

        try:
            eos_dir = interior_o._spider_eos_dir
            if not (eos_dir and os.path.isdir(eos_dir)) and outdir is not None:
                # The same fallback directory as setup_solver.
                eos_dir = Path(outdir) / 'data' / 'spider_eos'
            _t_pre_jax_eos = time.perf_counter()
            # Build once here so an unreadable EOS directory fails the install
            # rather than the first solve. The factory reloads it per call.
            _cached_entropy_eos_jax(str(eos_dir))
            _t_post_jax_eos = time.perf_counter()
            if nightly_strict:
                log.info(
                    'aragog diag: jax_cvode_factory phases entropy_eos_jax=%.2fs',
                    _t_post_jax_eos - _t_pre_jax_eos,
                )

            params_jax = build_jax_phase_params(config)
            check_solver_buoyancy(config, jax_params=params_jax)

            if nightly_strict:
                log.info(
                    'aragog diag: jax_cvode_factory phases params_jax=%.2fs',
                    time.perf_counter() - _t_post_jax_eos,
                )

            def factory(scales, core_bc_mode):
                # Discrimination counter (set on solver before the try block).
                # Tests assert this is > 0 after a run to prove CVODE actually
                # consumed the analytic Jacobian rather than silently falling
                # back to the FD path.
                solver._jax_factory_call_count += 1
                # Rebuild the mesh from live solver state every solve() call:
                # impacts and structure re-solves replace it, and a copy taken
                # at install time would keep integrating the pre-change planet.
                mesh_jax = MeshArrays.from_numpy_mesh(solver.evaluator.mesh)
                n_stag = solver._n_stag
                live_eos_dir = getattr(interior_o, '_spider_eos_dir', None)
                if not (live_eos_dir and os.path.isdir(live_eos_dir)) and outdir is not None:
                    live_eos_dir = Path(outdir) / 'data' / 'spider_eos'
                if not live_eos_dir:
                    live_eos_dir = eos_dir
                # Reload tables from live directory to pick up regenerated
                # tables while reusing unchanged cached instances.
                eos_jax = _cached_entropy_eos_jax(str(live_eos_dir))
                # ``scales`` is an aragog.jax.nondim.NonDimScales single
                # source of truth.
                # Rebuild BoundaryParams from live solver state every
                # solve() call. PROTEUS updates outer_boundary_value
                # (F_atm), equilibrium_temperature, and inner_boundary_value
                # between coupling steps; capturing them once at factory-
                # install time would freeze the interior to the initial
                # F_atm and halt cooling (Phi_global stuck at 1.0).
                bc_cfg = solver.parameters.boundary_conditions
                bc_jax_live = BoundaryParams(
                    outer_bc_type=bc_cfg.outer_boundary_condition,
                    outer_bc_value=bc_cfg.outer_boundary_value,
                    emissivity=bc_cfg.emissivity,
                    T_eq=bc_cfg.equilibrium_temperature,
                    inner_bc_type=(
                        5
                        if solver._core_bc == 'energy_balance'
                        else bc_cfg.inner_boundary_condition
                    ),
                    inner_bc_value=bc_cfg.inner_boundary_value,
                    core_density=solver.parameters.mesh.core_density,
                    core_heat_capacity=bc_cfg.core_heat_capacity,
                    tfac_core_avg=getattr(bc_cfg, 'tfac_core_avg', 1.147),
                    cmb_area=float(getattr(solver, '_cmb_area', 0.0)),
                    core_M=float(getattr(solver, '_core_M', 0.0)),
                    cmb_dr_cmb=float(getattr(solver, '_cmb_dr_cmb', 0.0)),
                    # U1: UTBL Cardano correction. Static-flag gated;
                    # off in production CHILI configs, on for SPIDER-
                    # parity tests. Without this the JAX surface BC
                    # would diverge from the numpy/SPIDER path when
                    # param_utbl=True is set.
                    param_utbl=bool(getattr(bc_cfg, 'param_utbl', False)),
                    param_utbl_const=float(getattr(bc_cfg, 'param_utbl_const', 0.0)),
                )
                # ── A2: per-step radio + frozen tidal ──
                # The static heating array carries only the time-
                # independent contribution (tidal). Per-isotope radio
                # params are passed separately and evaluated inside the
                # JAX trace at the live integrator time, restoring
                # verify_jax_vs_numpy_rhs parity at all mid-step times.
                heating_static = jnp.zeros(n_stag)
                if config.interior_energetics.heat_tidal:
                    tidal_arr = np.asarray(solver.parameters.energy.tidal_array)
                    if tidal_arr.size == n_stag:
                        heating_static = jnp.asarray(tidal_arr)
                    elif tidal_arr.size == 1:
                        heating_static = jnp.full(n_stag, float(tidal_arr.item()))

                radionuclides = getattr(solver.parameters, 'radionuclides', [])
                if radionuclides:
                    radio_isotope_params = (
                        np.array([float(r.heat_production) for r in radionuclides]),
                        np.array([float(r.abundance) for r in radionuclides]),
                        np.array([float(r.concentration) for r in radionuclides]),
                        np.array([float(r.t0_years) for r in radionuclides]),
                        np.array([float(r.half_life_years) for r in radionuclides]),
                    )
                else:
                    radio_isotope_params = ()

                rhs_fn, jac_fn, _info = build_jax_rhs_and_jacobian(
                    eos_jax,
                    params_jax,
                    mesh_jax,
                    bc_jax_live,
                    np.asarray(heating_static),
                    scales,
                    core_bc_mode=core_bc_mode,
                    radio_isotope_params=radio_isotope_params,
                    # core_module closure: the solver's own budget, constant core
                    # source and CMB boundary-layer Ra_crit; None/0 in every other mode.
                    core_module_budget=getattr(solver, '_core_module_budget', None),
                    core_module_q_radio=float(getattr(solver, '_core_module_q_radio', 0.0)),
                    lid_params=(
                        solver.jax_lid_params() if getattr(solver, '_lid_on', False) else None
                    ),
                    core_module_ra_crit_cmb=getattr(solver, '_core_module_ra_crit_cmb', None),
                    core_module_surface_temperature=(
                        solver.cmb_shell_surface_temperature()
                        if core_bc_mode == 'core_module'
                        else None
                    ),
                )
                return rhs_fn, jac_fn

            # Read the diagnostic geometry before installing, so that the
            # install is the last thing here that can fail. Anything raising
            # after it would send a working factory into the handler below.
            r_basic = np.asarray(getattr(solver, '_r_basic_flat', [])).ravel()
            if r_basic.size > 0:
                geom = f'r_cmb={float(r_basic[0]):.6e} m, r_surf={float(r_basic[-1]):.6e} m'
            else:
                geom = 'r_cmb=unknown, r_surf=unknown'
            installed = (
                'Option Z: JAX CVODE factory installed on aragog solver '
                f'(core_bc={solver._core_bc}, n_stag={int(solver._n_stag)}, {geom}). '
                'The mesh is read from the solver on every solve, so this is the '
                'geometry at install time, not for the run.'
            )
            solver.set_jax_cvode_factory(factory)
            log.info(installed)
        except BuoyancyMismatchError:
            raise
        except Exception as exc:
            msg = f'Option Z factory install failed ({exc}); falling back to FD Jacobian.'
            if nightly_strict:
                raise RuntimeError(msg) from exc
            # Leave nothing half-installed: the solve-time check is only that a
            # factory is present, so a partial install would run this path on
            # state the failure above left incomplete.
            solver.set_jax_cvode_factory(None)
            log.warning(msg)

    @staticmethod
    def _set_entropy_ic(
        config: Config, interior_o: Interior_t, outdir: str, hf_row: dict | None = None
    ):
        """Set the entropy IC via the shared compute_initial_entropy helper.

        Delegates to ``proteus.interior_energetics.common.compute_initial_entropy``
        so that SPIDER and Aragog resolve the initial mantle entropy
        through the same code path. That helper handles:

        - ``temperature_mode = "isentropic"`` -> return
          ``planet.ini_entropy`` verbatim (no EOS lookup). This is the
          CHILI protocol path.
        - Otherwise: invert the P-S temperature table at (P=1 bar,
          tsurf_init) using the Aragog EntropyEOS on the same tables the
          solver integrates with.
        - Fallback to the PALEOS adiabat via Zalmoxis if the P-S
          inversion path is unavailable.

        After obtaining the scalar ``S_target``, build the initial
        entropy profile on the solver's staggered nodes. The baseline
        is a uniform ``S_target`` profile; add a small linear
        perturbation ``ini_dsdr * (r - r_surf)`` when
        ``config.planet.ini_dsdr`` is non-zero. This matches SPIDER's
        ``-ic_dsdr`` flag, which is the numerical perturbation SPIDER's
        BDF solver needs for stability on a uniform isentropic IC
        (the CHILI protocol sets ``ini_dsdr = -4.698e-6 J/kg/K/m``).

        Parameters
        ----------
        config : Config
            PROTEUS configuration.
        interior_o : Interior_t
            Interior object with initialized EntropySolver.
        outdir : str
            Output directory. Accepted for call-signature compatibility; unused.
        hf_row : dict, optional
            Helpfile row. Passed through to compute_initial_entropy so
            it can honour Zalmoxis's accretion-mode T_surface_initial
            override.
        """
        from proteus.interior_energetics.common import compute_initial_entropy

        solver = interior_o.aragog_solver
        spider_eos_dir = interior_o._spider_eos_dir or None

        S_target = compute_initial_entropy(
            config,
            hf_row=hf_row,
            spider_eos_dir=spider_eos_dir,
        )

        # Build the initial entropy profile. Baseline is uniform
        # S_target on all staggered nodes. When ini_dsdr is non-zero,
        # add a linear radial perturbation anchored at the surface
        # (S_init[i] = S_target + ini_dsdr * (r_stag[i] - r_surf)) so the
        # perturbation is exactly zero at the top cell and grows toward
        # the CMB. This matches SPIDER's -ic_dsdr semantic: a small
        # perturbation used purely to break degeneracy in the BDF
        # solver; the physical magnitude is negligible
        # (~ -14 J/kg/K over 3e6 m for the CHILI default of -4.698e-6).
        P_stag = solver._P_stag_flat
        N = len(P_stag)
        S_init = np.full(N, float(S_target))

        ini_dsdr = float(config.planet.ini_dsdr)
        if ini_dsdr != 0.0:
            r_basic = np.asarray(solver._r_basic_flat, dtype=float)
            # Staggered nodes sit between basic nodes; midpoints are exact
            # for uniform meshes and a good approximation for mass-
            # coordinate meshes. The perturbation magnitude is tiny so
            # any small discretisation error is irrelevant.
            r_stag = 0.5 * (r_basic[:-1] + r_basic[1:])
            if len(r_stag) == N:
                r_surf = float(r_basic[-1])
                S_init = S_init + ini_dsdr * (r_stag - r_surf)
                log.info(
                    'Applied ini_dsdr perturbation: %.3e J/kg/K/m, '
                    'amplitude %.2f J/kg/K from surface to CMB',
                    ini_dsdr,
                    float(abs(S_init[0] - S_init[-1])),
                )
            else:
                log.warning(
                    'ini_dsdr perturbation skipped: r_stag length %d != '
                    'staggered nodes %d. Using uniform S_target.',
                    len(r_stag),
                    N,
                )

        solver.set_initial_entropy(S_init)
        log.info(
            'Aragog entropy IC set from compute_initial_entropy: '
            'S_target=%.1f J/kg/K (uniform baseline, %d staggered nodes)',
            float(S_target),
            N,
        )
        # Return the staggered entropy profile just set, so a caller re-melting
        # mid-run can carry it forward without re-deriving it from the solver's
        # solution object (which still holds the pre-reset trajectory).
        return S_init

    @staticmethod
    def _verify_entropy_ic(
        config: Config,
        interior_o: Interior_t,
        outdir: str,
        hf_row: dict | None = None,
    ):
        """Verify Aragog's IC against an independent PALEOS entropy adiabat.

        After ``_set_entropy_ic`` has written the entropy profile into the
        solver, this function independently computes a PALEOS adiabat via
        ``zalmoxis.eos_export.compute_entropy_adiabat`` and compares its T(P)
        against the T(P) derived from Aragog's initialized entropy via the
        P-S EOS tables. The temperature comparison is diagnostic: a mismatch
        of 1 to 5% logs a warning; above 5%, only a liquidus_super IC with a
        cold surface beyond the Fei+2021 calibration pressure does. A solver entropy
        array whose shape differs from the pressure grid raises RuntimeError.

        Parameters
        ----------
        config : Config
            PROTEUS configuration.
        interior_o : Interior_t
            Interior object with initialized EntropySolver.
        outdir : str
            Output directory for diagnostic files.
        """
        from proteus.interior_energetics.common import InitialConditionError

        if not generates_paleos_tables(config.interior_struct):
            log.debug(
                'Entropy IC cross-check skipped: not zalmoxis+PALEOS '
                "(interior_struct.module='%s')",
                config.interior_struct.module,
            )
            return

        solver = interior_o.aragog_solver

        # Catch expected failures only. AttributeError and TypeError must
        # propagate so that future API drift fails loudly in tests.
        try:
            from zalmoxis.eos_export import compute_entropy_adiabat

            from proteus.interior_struct.zalmoxis import (
                energetics_entry,
                load_zalmoxis_material_dictionaries,
                load_zalmoxis_solidus_liquidus_functions,
                resolve_2phase_mgsio3_paths,
            )

            mat_dicts = load_zalmoxis_material_dictionaries()
            mantle_eos = config.interior_struct.zalmoxis.mantle_eos

            # Prefer 2-phase tables (clean phase-specific entropy at melting curve).
            # API-aware so PALEOS-API runs use API 2-phase tables, not shipped.
            solid_eos, liquid_eos = resolve_2phase_mgsio3_paths(
                mantle_eos, mat_dicts, required=True
            )

            # `eos_file` arg for compute_entropy_adiabat is a sentinel: any
            # valid PALEOS table works. Prefer unified eos_file when present
            # (paleos_unified mantle), else fall back to solid 2-phase path.
            eos_entry = energetics_entry(mantle_eos, mat_dicts)[1]
            paleos_eos_file = eos_entry.get('eos_file', '') or solid_eos or ''
            if not paleos_eos_file or not os.path.isfile(paleos_eos_file):
                log.debug(
                    'Entropy IC cross-check skipped: PALEOS file not found (%s)',
                    paleos_eos_file,
                )
                return

            melt_funcs = load_zalmoxis_solidus_liquidus_functions(mantle_eos, config)
            sol_func = liq_func = None
            if melt_funcs is not None:
                sol_func, liq_func = melt_funcs

            # ---- Current Aragog IC (from the entropy profile just set) ----
            #
            # The EntropySolver stores:
            #   solver._S0           : staggered entropy profile [J/kg/K]
            #   solver._P_stag_flat  : staggered pressures [Pa]
            #   solver.entropy_eos   : EntropyEOS with temperature_scalar(P, S)
            #
            # Derive T(P) on Aragog's staggered mesh by looking up the EOS.
            # Aragog stores _S0 as the full state vector. Under core_bc =
            # 'energy_balance' (default) and 'bower2018', _S0 has length
            # n_stag + 1, with _S0[n_stag] = dSdr_cmb (an entropy gradient
            # boundary state, not an entropy). 'gradient' adds two boundary
            # states (length n_stag + 2). Strip the trailing boundary states
            # so we compare entropy-on-stag against pressure-on-stag.
            P_stag = np.asarray(solver._P_stag_flat, dtype=float)
            S_full = np.asarray(solver._S0, dtype=float)
            if S_full.size < P_stag.size:
                raise RuntimeError(
                    f'Entropy IC shape mismatch: P_stag={P_stag.shape}, S_full={S_full.shape} '
                    f'(expected S_full.size >= P_stag.size)'
                )
            S_stag = S_full[: P_stag.size]
            T_stag_aragog = np.array(
                [
                    float(solver.entropy_eos.temperature_scalar(float(p), float(s)))
                    for p, s in zip(P_stag, S_stag)
                ]
            )

            # ---- Independent PALEOS adiabat ----
            # For liquidus_super, anchor the independent adiabat at the surface
            # T of the P-T adiabat that is delta_T_super above the P-T liquidus.
            # The IC is solved on the P-S tables, so the diff includes the P-T
            # vs P-S liquidus offset (tens of K at 1 M_Earth).
            if config.planet.temperature_mode == 'liquidus_super':
                from proteus.interior_struct.zalmoxis import (
                    solve_superliquidus_adiabat,
                )

                T_surf = float(solve_superliquidus_adiabat(config, hf_row)['surface_T'])
            else:
                # config.planet.tsurf_init unless hf_row carries an accretion
                # override (T_surface_initial from Zalmoxis White+Li mode).
                T_surf = float(config.planet.tsurf_init)
                if hf_row is not None:
                    T_surface_computed = hf_row.get('T_surface_initial', 0)
                    if T_surface_computed and T_surface_computed > 0:
                        T_surf = float(T_surface_computed)

            # Surface pressure: use 1 bar (same as _set_entropy_ic and
            # common.compute_initial_entropy) to keep the cross-check
            # comparing apples to apples.
            P_surf_adiabat = 1e5
            P_cmb_adiabat = float(P_stag[0])

            result = compute_entropy_adiabat(
                eos_file=paleos_eos_file,
                T_surface=T_surf,
                P_surface=P_surf_adiabat,
                P_cmb=P_cmb_adiabat,
                n_points=500,
                solidus_func=sol_func,
                liquidus_func=liq_func,
                solid_eos_file=solid_eos,
                liquid_eos_file=liquid_eos,
            )

            # Interpolate the independent adiabat onto Aragog's staggered mesh
            from scipy.interpolate import interp1d

            T_adiabat_interp = interp1d(
                result['P'],
                result['T'],
                bounds_error=False,
                fill_value='extrapolate',
            )(P_stag)

            # ---- Compare ----
            T_diff = np.abs(T_stag_aragog - T_adiabat_interp)
            T_rel_diff = T_diff / np.maximum(T_stag_aragog, 1.0) * 100.0
            max_diff = float(np.max(T_diff))
            max_rel = float(np.max(T_rel_diff))
            mean_rel = float(np.mean(T_rel_diff))

            WARN_PCT = 1.0
            FAIL_PCT = 5.0

            if max_rel <= WARN_PCT:
                verdict = 'PASS'
            elif max_rel <= FAIL_PCT:
                verdict = 'WARN'
            else:
                verdict = 'FAIL'

            log.info(
                'Entropy IC cross-check (Aragog): max T diff = %.1f K (%.2f%%), '
                'mean = %.3f%%, verdict = %s',
                max_diff,
                max_rel,
                mean_rel,
                verdict,
            )

            # Save diagnostic data on every call so post-mortem is possible
            diag_dir = Path(outdir) / 'data' / 'entropy_ic_verification'
            diag_dir.mkdir(parents=True, exist_ok=True)
            np.savez(
                diag_dir / 'entropy_ic_comparison.npz',
                P_staggered=P_stag,
                S_aragog=S_stag,
                T_aragog=T_stag_aragog,
                T_adiabat=T_adiabat_interp,
                T_diff=T_diff,
                S_target=result['S_target'],
            )

            if verdict == 'WARN':
                log.warning(
                    'Entropy IC full-profile cross-check > %.1f%% '
                    '(max %.1f K / %.2f%% at depth). Diagnostic only; '
                    'not overriding the IC. '
                    'PALEOS P-T and regenerated P-S tables disagree at '
                    'high P / high T because the table regeneration '
                    'involves bilinear interpolation across non-converged '
                    'cells. Up to ~10%% is expected at M>=2.0 Earth masses.',
                    WARN_PCT,
                    max_diff,
                    max_rel,
                )
            elif verdict == 'FAIL':
                # Two distinct regimes produce a FAIL verdict:
                #
                # (1) Benign EOS table drift: the regenerated P-S table and the
                #     direct PALEOS adiabat disagree by ~5-10% at high P (the
                #     regeneration involves bilinear interpolation across non-
                #     converged cells). The run still conserves energy and cools
                #     monotonically; the disagreement grows with mass and is
                #     diagnostic only. The 1 M_Earth case already sits at ~6%.
                # (2) A liquidus_super IC beyond the Fei+2021 calibration whose
                #     surface is far colder than the independent adiabat: a
                #     steeply inverted profile that drives a spurious CMB flux
                #     and breaks energy conservation.
                #
                # The signature that separates (2) from (1) is the COLD SURFACE,
                # not the verdict magnitude: benign drift can also exceed the
                # FAIL threshold. The IC comes from the P-S tables and the
                # reference is the P-T anchor, so (2) is reported, not raised.
                isurf = int(np.argmin(P_stag))
                surface_too_cold = T_stag_aragog[isurf] < 0.9 * T_adiabat_interp[isurf]
                is_liquidus_super = config.planet.temperature_mode == 'liquidus_super'
                if (
                    is_liquidus_super
                    and P_cmb_adiabat > FEI2021_LIQUIDUS_P_CALIB_PA
                    and surface_too_cold
                ):
                    log.warning(
                        'Entropy IC cross-check: cold-surface inversion (surface '
                        'T=%.0f K vs P-T adiabat %.0f K; max %.0f K / %.1f%%) for '
                        'liquidus_super at P_cmb=%.0f GPa, beyond the Fei+2021 '
                        'calibration (~%.0f GPa). The initial condition may unpack '
                        'to a steeply inverted, energy-non-conserving profile; '
                        'check the run or use an adiabatic (surface-anchored) '
                        'initial condition for this planet mass.',
                        T_stag_aragog[isurf],
                        T_adiabat_interp[isurf],
                        max_diff,
                        max_rel,
                        P_cmb_adiabat / 1e9,
                        FEI2021_LIQUIDUS_P_CALIB_PA / 1e9,
                    )
                log.debug(
                    'Entropy IC full-profile cross-check > %.1f%% '
                    '(max %.1f K / %.2f%% at depth). Diagnostic only; benign '
                    'PALEOS P-T vs regenerated P-S table drift, or on the Zalmoxis '
                    'route an initial entropy capped at the PALEOS anchor entropy '
                    '(P_cmb=%.0f GPa, surface T=%.0f K vs adiabat %.0f K), not a '
                    'coupling bug. '
                    'The scalar surface cross-check logged by _set_entropy_ic '
                    'is the authoritative IC sanity check.',
                    FAIL_PCT,
                    max_diff,
                    max_rel,
                    P_cmb_adiabat / 1e9,
                    T_stag_aragog[isurf],
                    T_adiabat_interp[isurf],
                )

        except (
            FileNotFoundError,
            ImportError,
            ModuleNotFoundError,
            KeyError,
            ValueError,
            InitialConditionError,
        ) as e:
            # Expected failures:
            # - InitialConditionError: no P-T anchor at this P_cmb (on the
            #   Zalmoxis + PALEOS route the initial entropy raises first)
            # - FileNotFoundError / ImportError: missing PALEOS files or Zalmoxis
            #   not installed
            # - KeyError: missing config keys
            # - ValueError: scipy brentq inside compute_entropy_adiabat raises
            #   this when the adiabat's internal root-find lands on a NaN, which
            #   happens when the integrated T(P) exceeds the PALEOS table range
            #   (T > ~4900 K at deep pressures for tsurf_init >= ~3500 K). The
            #   SPIDER twin in common.py has the same guard; without this we
            #   crash hot-initial-condition runs (e.g. earthlike_*_dry at
            #   tsurf_init = 4000 K, which reaches T ~ 8000 K at the CMB).
            log.warning('Entropy IC cross-check skipped (expected error: %s)', e)

    @staticmethod
    def update_solver(
        dt: float,
        hf_row: dict,
        interior_o: Interior_t,
        output_dir: str = None,
        hf_all: pd.DataFrame | None = None,
        *,
        atmosphere: str | None = None,
    ):
        """Set the flux and its surface derivative for the next entropy step.

        AGNI supplies a column derivative. The dummy atmosphere can use a positive
        secant over at least 1 K after the first step of a restart.
        """
        solver = interior_o.aragog_solver
        solver.parameters.solver.start_time = hf_row['Time']
        solver.parameters.solver.end_time = hf_row['Time'] + dt

        # Get entropy field from previous run. Use entropy_staggered
        # accessor to handle variable state vector sizes.
        if output_dir is not None:
            S_field = read_last_Sfield(output_dir, hf_row['Time'])
            dSdr, status = _snapshot_scalar(output_dir, hf_row['Time'], 'dSdr_cmb_state')
            interior_o._last_dSdr_cmb = dSdr
            interior_o._last_dSdr_cmb_status = status
            T_core, status_t = _snapshot_scalar(output_dir, hf_row['Time'], 'T_core_state')
            interior_o._last_T_core = T_core
            interior_o._last_T_core_status = status_t
            interior_o._last_T_shell = aragog_core.snapshot_shell(output_dir, hf_row['Time'])
            aragog_core.restore_frozen_profile(interior_o, output_dir, hf_row['Time'])
            # The run built its mesh with the surface pressure of its own setup.
            P_mesh, status = _snapshot_scalar(
                output_dir, hf_row['Time'], 'mesh_surface_pressure'
            )
            if P_mesh is None and solver.parameters.mesh.eos_method == 1:
                P_mesh = infer_mesh_surface_pressure(
                    output_dir, hf_row['Time'], solver.parameters.mesh
                )
                if P_mesh is None:
                    log.warning(
                        'Snapshot mesh surface pressure is %s and its profile gives '
                        'none; the Adams-Williamson mesh keeps %.4e Pa from the '
                        'restored row, so the run may not follow the original.',
                        status,
                        solver.parameters.mesh.surface_pressure,
                    )
                else:
                    log.warning(
                        'Snapshot mesh surface pressure is %s; the Adams-Williamson '
                        'mesh uses %.4e Pa inferred from its profile.',
                        status,
                        P_mesh,
                    )
            if P_mesh is not None:
                solver.parameters.mesh.surface_pressure = P_mesh
        else:
            sol = solver.solution
            if sol is not None and sol.y.size > 0:
                S_block = solver.entropy_staggered
                S_field = S_block[:, -1] if S_block.ndim > 1 else S_block
            else:
                S_field = None

        if S_field is not None:
            interior_o._last_entropy = S_field

        # Update boundary conditions (F_atm from atmosphere module, per total area); the lid is
        # also checked against the solver, since a resume can turn it off
        bc = solver.parameters.boundary_conditions
        bc.outer_boundary_value = hf_row['F_atm']
        bc.surface_temperature = _surface_temperature_of_row(hf_row)
        if output_dir is not None:
            interior_o._lid_restart_age = hf_row['Time']
        _set_lid_response(bc, hf_row, interior_o, hf_all, atmosphere)

        # Update equilibrium temperature (tracks stellar luminosity evolution).
        # SPIDER receives fresh T_eqm at every call via -teqm (spider.py:748).
        # Without this update, grey_body surface BC mode uses the initial T_eqm
        # for the entire run while the star evolves.
        solver.parameters.boundary_conditions.equilibrium_temperature = hf_row['T_eqm']

        # Update tidal heating
        solver.parameters.energy.tidal_array = interior_o.tides

    @staticmethod
    def update_structure(config: Config, hf_row: dict, interior_o: Interior_t):
        """Refresh the Aragog mesh with current planet structure.

        Called at every coupling timestep to keep the mesh consistent with
        the evolving planet radius, core radius, and surface gravity,
        matching SPIDER's behavior of re-reading R_int / R_core / gravity
        at each call. The EOS file (zalmoxis_output.dat for Zalmoxis,
        spider_mesh.dat for SPIDER/dummy) is re-read inside
        solver.reset(), which is called by setup_or_update_solver
        immediately after this update. Together this propagates any
        mid-run structure update (e.g. a Zalmoxis re-solve inside
        update_structure_from_interior) into Aragog before the next
        integration call.
        """
        solver = interior_o.aragog_solver
        solver.parameters.mesh.outer_radius = hf_row['R_int']
        solver.parameters.mesh.gravitational_acceleration = hf_row['gravity']

        if config.interior_struct.module in ('spider', 'dummy'):
            # Use hf_row['R_core'] from the structure module when available,
            # matching the setup_solver convention. Falls back to core_frac
            # when R_core is unset (module='spider' without dummy structure).
            R_core_hf = hf_row.get('R_core', 0)
            if R_core_hf and R_core_hf > 0:
                solver.parameters.mesh.inner_radius = R_core_hf
            else:
                solver.parameters.mesh.inner_radius = (
                    config.interior_struct.core_frac * hf_row['R_int']
                )
            # The dummy equilibration re-solves the core after setup; keep 4/3 pi R^3 rho on M_core
            if config.interior_struct.module == 'dummy':
                solver.parameters.mesh.core_density = float(hf_row['core_density'])
        elif config.interior_struct.module == 'zalmoxis':
            # Refresh inner_radius from hf_row on every coupling
            # step so Zalmoxis re-solves that shift R_core propagate into
            # the Aragog mesh. Matches the setup_solver convention
            # (aragog.py:234-237). Without this the mesh domain's inner
            # boundary stays pinned at the init-time R_core while the EOS
            # file (re-read inside solver.reset()) carries the updated
            # radial grid, producing an inconsistent mesh interpolation.
            R_core_hf = hf_row.get('R_core', 0)
            if R_core_hf and R_core_hf > 0:
                solver.parameters.mesh.inner_radius = R_core_hf
            else:
                solver.parameters.mesh.inner_radius = (
                    config.interior_struct.core_frac * hf_row['R_int']
                )

        # Echo-back: refresh core_density from the on-disk Zalmoxis mesh
        # plus the live hf_row['M_core'] so a Zalmoxis re-solve that
        # shifts R_cmb propagates into the energy_balance core BC. The
        # cached solver.parameters.mesh.core_density would otherwise stay
        # pinned at the init-time value, silently using a stale density
        # in the basal-cell flux balance after every Zalmoxis update.
        # See proteus.interior_energetics.aragog.resolve_core_density.
        eos_file = getattr(solver.parameters.mesh, 'eos_file', '') or ''
        M_core = float(hf_row.get('M_core', 0.0))
        if (
            config.interior_struct.module == 'zalmoxis'
            and M_core > 0.0
            and eos_file
            and os.path.isfile(eos_file)
        ):
            try:
                rho_core_mesh = derive_core_density_from_mesh(eos_file, M_core)
            except (ValueError, FileNotFoundError, OSError) as exc:
                log.debug('Aragog core_density echo-back skipped at update: %s', exc)
            else:
                if not _is_plausible_core_density(rho_core_mesh):
                    # File-write race during a Zalmoxis re-solve. Keep the
                    # previous live core_density and warn so the symptom
                    # is observable in proteus_00.log.
                    log.warning(
                        'Aragog core_density echo-back skipped at update: '
                        'mesh-derived rho_core=%.2f kg/m^3 outside '
                        '[%.0f, %.0f]; live solver value preserved.',
                        rho_core_mesh,
                        _RHO_CORE_MIN,
                        _RHO_CORE_MAX,
                    )
                else:
                    prev_rho = float(solver.parameters.mesh.core_density)
                    solver.parameters.mesh.core_density = rho_core_mesh
                    hf_row['core_density'] = rho_core_mesh
                    if abs(rho_core_mesh - prev_rho) > 1e-6 * max(prev_rho, 1.0):
                        log.debug(
                            'Aragog core_density echo-back at update: '
                            '%.2f -> %.2f kg/m^3 (M_core=%.4e kg)',
                            prev_rho,
                            rho_core_mesh,
                            M_core,
                        )

        # Lightweight trace so validation can check that
        # the mesh scalars track the Zalmoxis re-solve cadence. The d*
        # fields are the change since the previous update, computed from
        # cached prior values stored on solver. Oscillation in dR_int
        # across consecutive updates is the canonical signature of a
        # Zalmoxis↔Aragog fixed-point loop going unstable.
        prev = getattr(solver, '_prev_struct_log', None)
        R_int_new = float(solver.parameters.mesh.outer_radius)
        R_core_new = float(solver.parameters.mesh.inner_radius)
        g_new = float(solver.parameters.mesh.gravitational_acceleration)
        t_new = float(hf_row.get('Time', 0.0))
        if prev is not None:
            dR_int = R_int_new - prev[1]
            dR_core = R_core_new - prev[2]
            dg = g_new - prev[3]
            log.info(
                'Aragog update_structure: t=%.3e yr  R_int=%.5e m  R_core=%.5e m  '
                'g=%.4f m/s^2  dR_int=%+.3e  dR_core=%+.3e  dg=%+.4f',
                t_new,
                R_int_new,
                R_core_new,
                g_new,
                dR_int,
                dR_core,
                dg,
            )
        else:
            log.info(
                'Aragog update_structure: t=%.3e yr  R_int=%.5e m  R_core=%.5e m  '
                'g=%.4f m/s^2  (first call)',
                t_new,
                R_int_new,
                R_core_new,
                g_new,
            )
        solver._prev_struct_log = (t_new, R_int_new, R_core_new, g_new)

    def run_solver(self, hf_row, interior_o, dirs, write_data: bool = True):
        """Advance the interior by one coupling step and write its snapshot.

        On any exception the solver's solution is the state this call started from,
        and a snapshot the step wrote is removed. The profiles of the step are stored
        on ``interior_o`` only after the write.

        Returns
        -------
        tuple
            The simulation time at the end of the step [yr] and the helpfile output.
        """
        # Dispatch to JAX solver if configured
        if self._use_jax:
            return self._jax_runner.run_solver(hf_row, interior_o, dirs, write_data=write_data)

        # Run Aragog solver with retry ladder.
        #
        # CVODE can hit status=-1 ("Error test failures occurred too many
        # times or minimum step size was reached") when a long coupling
        # step lands in a stiff regime (e.g. the first crystallisation
        # transition). Retry with a halved dt from the same start state.
        # Mirrors SPIDER's _try_spider retry ladder in spider.py.
        solver = interior_o.aragog_solver
        S0_entry, written = solver._S0.copy(), None
        snap = _call_start(solver, interior_o)
        try:
            out, outside = self._solve_in_lid_range(hf_row, interior_o, S0_entry, snap)

            # The actual integration endpoint, not the requested end_time (dt_actual is
            # shorter when the solver exits early); a step aimed at an impact ends on it,
            # so the snapshot is named like the row.
            sim_time = snap_to_impact(
                hf_row['Time'] + out.dt_actual, getattr(interior_o, 't_next_impact', np.inf)
            )

            # Build PROTEUS helpfile output from SolverOutput
            output = self._build_helpfile_output(
                out,
                hf_row,
                interior_o=interior_o,
                surface_d=hf_row['boundary_layer_thickness'],
                surface_bc_mode=self._config.interior_energetics.surface_bc_mode,
                t_end=sim_time,
            )

            output['lid_range_heat'] = 0.0
            if outside:
                area = 4.0 * np.pi * float(out.r_basic[-1]) ** 2
                seconds = (sim_time - hf_row['Time']) * secs_per_year
                output['lid_range_heat'] = output['lid_F_diff'] * area * seconds

            core_bc = self._config.interior_energetics.aragog.core_bc
            if core_bc == 'core_module':
                aragog_core.write_core_columns(self, output, out, interior_o)
            elif core_bc == 'energy_balance':
                aragog_core_balance.write_core_columns(output, interior_o)

            # Write output to a file (skipped when dt_write suppresses this step)
            if write_data:
                written = sim_time
                self._write_output_ncdf(
                    dirs['output'],
                    sim_time,
                    out,
                    write_diagnostics=getattr(
                        self._config.interior_energetics, 'write_flux_diagnostics', False
                    ),
                    T_surf_coupled=hf_row.get('T_surf'),
                    dSdr_cmb=cmb_gradient_state(solver, core_bc),
                    T_core=aragog_core.core_temperature_state(solver, core_bc),
                    mesh_surface_pressure=mesh_surface_pressure_state(interior_o.aragog_solver),
                    core_profile=aragog_core.frozen_profile(interior_o),
                )
        except Exception:
            # The row of this step is skipped or the run stops: the solver holds the state
            # the call started from, and a snapshot of the end state does not stay on disk.
            solver._solution = state_solution(S0_entry, hf_row['Time'], hf_row)
            if snap['progress'] is not None:  # a row that is not written books no stall entry
                interior_o.aragog_step_progress = list(snap['progress'])
            if written is not None:
                discard_snapshot(dirs['output'], written)
            raise
        # The core ledger state and the stored profiles move with a call that returned.
        if core_bc == 'core_module':
            aragog_core.commit_core_call(interior_o, out)
        elif core_bc == 'energy_balance':
            aragog_core_balance.commit_core_call(interior_o)
        self._store_profiles(interior_o, out)
        interior_o.lid_started_outside = outside

        return sim_time, output

    def _solve_in_lid_range(self, hf_row, interior_o, S0_entry, snap):
        """Solve the call within the temperature range of the lid surface around its column.

        A surface that starts outside the range, for example after a jump, runs the shortest step
        of the run without the range, so that the next atmosphere is solved at the new surface. A
        second such start in a row is an error, which counts as a failed call.

        Returns
        -------
        out : SolverOutput
            Output of the solve, or of the short step.
        outside : bool
            True for a short step without the range.
        """
        from aragog.solver.entropy_solver import LidRangeError

        try:
            out = self._solve_with_retry(hf_row, interior_o, S0_entry)
            return self._correct_lid_cap(hf_row, interior_o, S0_entry, out, snap), False
        except LidRangeError as error:
            if interior_o.lid_started_outside:
                raise
            reason = str(error)
        params, dt = interior_o.aragog_solver.parameters, self._config.params.dt
        shortest = dt.minimum + dt.minimum_rel * hf_row['Time']  # [yr]
        _restore_call_start(interior_o.aragog_solver, snap, interior_o)
        params.solver.end_time = min(snap['end_time'], hf_row['Time'] + shortest)
        params.boundary_conditions.open_surface_range = None
        log.warning(
            'Lid step at %.9g yr runs %.4g yr without its temperature range: %s',
            hf_row['Time'],
            params.solver.end_time - hf_row['Time'],
            reason,
        )
        given = snap['end_time'] - hf_row['Time']
        return self._solve_with_retry(hf_row, interior_o, S0_entry, outside_dt=given), True

    def _correct_lid_cap(self, hf_row, interior_o, S0_entry, out, snap):
        """Solve the call once more with the secant slope where the cap acted at its end.

        The cap acts at the end where the lid surface ends above the held one. The secant of the
        atmosphere flux between the held and the end surface (``self._lid_flux_at``), cut by
        ``lid_open_slope`` where the step has an open part, replaces the slope of the call for
        the lid part and the open part, and the call runs again from its start; a secant of 0
        (unusable), a cut secant equal to the slope of the call (:func:`lid_resolve_skip`) or no
        flux provider keeps the first solve. The count and the wall time of the re-solves are
        kept on ``interior_o``.

        Returns
        -------
        SolverOutput
            ``out`` or the output of the re-solve.
        """
        flux_at = getattr(self, '_lid_flux_at', None)
        if flux_at is None:
            return out
        solver = interior_o.aragog_solver
        bc = solver.parameters.boundary_conditions
        cap = getattr(bc, 'lid_surface_flux_cap', None)
        T_held = getattr(bc, 'surface_temperature', None) if cap is not None else None
        T_end = float(getattr(out, 'lid_T_surface', float('nan')))
        if (
            T_held is None
            or cap is None
            or hf_row.get('lid_slope_source') == LID_PREVIOUS
            or not lid_response_absent(hf_row)
            or not T_end - T_held >= LID_SLOPE_DT_MIN
            or getattr(interior_o, '_lid_restart_age', np.nan) == hf_row.get('Time')
        ):
            return out
        tangent = float(bc.lid_surface_flux_slope or 0.0)
        secant = lid_cap_secant(T_held, T_end, float(hf_row['F_atm']), float(flux_at(T_end)))
        if secant == 0.0:
            log.info(
                'Lid cap re-solve skipped: no usable secant from the held surface %.3f K to the '
                'end %.3f K; the first solve with slope %.4g W/m2/K stands',
                T_held,
                T_end,
                tangent,
            )
            return out
        code = None
        if getattr(bc, 'open_surface_slope', None) is not None:
            # the open part and the cap take one slope: the secant with its guard cut
            secant, code = lid_open_slope(hf_row, secant, T_end)
        if lid_resolve_skip(tangent, secant):
            return out
        t0 = time.perf_counter()
        _restore_call_start(solver, snap, interior_o)
        bc.lid_surface_flux_slope = secant
        if code is not None:
            bc.open_surface_slope, hf_row['lid_slope_guard'] = secant, code
            hf_row['lid_slope_source'] = LID_SECANT
            hf_row['lid_slope_applied'] = secant
        out2 = self._solve_with_retry(hf_row, interior_o, S0_entry)
        wall = time.perf_counter() - t0
        interior_o.lid_cap_resolves = getattr(interior_o, 'lid_cap_resolves', 0) + 1
        interior_o.lid_cap_resolve_wall = (
            getattr(interior_o, 'lid_cap_resolve_wall', 0.0) + wall
        )
        log.info(
            'Lid cap re-solve %d: held surface %.3f K, end %.3f K, slope %.4g -> secant %.4g W/m2/K, '
            '%.1f s (%.1f s in all)',
            interior_o.lid_cap_resolves,
            T_held,
            T_end,
            tangent,
            secant,
            wall,
            interior_o.lid_cap_resolve_wall,
        )
        return out2

    def _solve_with_retry(
        self, hf_row, interior_o, S0_entry=None, *, outside_dt: float | None = None
    ) -> SolverOutput:
        """Run aragog_solver.solve() with a failure-mode-branched retry ladder.

        On CVODE failure the recovery lever depends on the failure mode.
        A CV_TOO_MUCH_WORK stall (cvode_flag == -1) is a stiffness /
        step-budget problem, so recovery first raises the CVODE step
        budget (max_steps), then relaxes rtol (bounded), and only then
        halves the integration interval, over up to eight attempts. Every
        other failure keeps the dt-halving plus atol-scaling ladder over
        six attempts. Each retry starts again from the state the call
        started from (``S0_entry``, the state vector of the solver) and
        keeps the compression work of the structure re-solve before the
        call, which a reset on an unchanged mesh sets to 0. On final failure
        this raises RetryLadderExhaustedError so the caller can apply its
        skip-step fallback.

        Parameters
        ----------
        hf_row : dict
            Current helpfile row (for logging context).
        interior_o : Interior_t
            Interior state object; its EOS tables are refreshed and its step
            progress is tracked.
        S0_entry : np.ndarray, optional
            State vector of the solver at the start of the call; the solver's
            ``_S0`` when not given.
        outside_dt : float, optional
            Requested interval [yr] before a start outside the lid range shortens the solve.
            The stall check counts this call as a range step over that interval.

        Returns
        -------
        SolverOutput
            Solver state from the first successful attempt.

        Raises
        ------
        RetryLadderExhaustedError
            When every attempt of the ladder failed.
        AcceptedStateRangeError
            When the last attempt still leaves the EOS tables at an accepted state; earlier
            such attempts count as failures of the dt-halving branch.

        Notes
        -----
        The attempt budget is a monotonic ratchet: the first CV_TOO_MUCH_WORK
        failure widens max_attempts from six to eight for the rest of the call
        and it never narrows. A later non-stiff failure in the same call is
        still part of the stiff recovery, so it keeps the wider budget rather
        than reverting to six. At a base rtol of 1e-10 or below the stiff rungs relax rtol
        to at most 2 times the base (`_rtol_ceiling`), so rungs 2 and 3 raise only the step
        budget. The stiffness ramp is indexed by stiff_seen, the
        running count of CV_TOO_MUCH_WORK attempts, so a late or intermittent
        stiff switch still climbs the ramp from its first rung; the non-stiff
        ramp is indexed by the symmetric other_seen count.

        Per attempt the guard checks only that T_core is finite and that its
        jump is plausible. Energy conservation is recorded in the coupler-level
        ``E_residual_cons_frac`` diagnostic column, which is not asserted per
        run; the rtol relaxation was spot-checked once to move it from 1.46e-4
        to 1.53e-4 at 10x rtol (about 65x below its ~1% scale), not verified
        automatically every run. A field-level bounds check on the mush entropy
        and melt fraction (melt fraction in [0, 1], T > 0) is a possible
        follow-up; the relaxation is measured-safe on this recovery path and the
        guard only fires on a stall.
        """
        from aragog.solver.entropy_solver import AcceptedStateRangeError

        solver = self.aragog_solver
        max_attempts = 6
        # A CV_TOO_MUCH_WORK stall front-loads three non-dt attempts (raise
        # max_steps, then relax rtol) before dt-halving starts, so its ladder
        # runs longer than the other-mode ladder.
        max_attempts_stiff = 8
        atol_sf_max = 5.0  # cap on atol scaling; tested 125x corrupted T_core
        # Scale the T_core-jump sanity threshold with planet mass, with a floor.
        # The early-evolution transient in T_core grows with planet mass because
        # core heat extraction scales with CMB gravity and core-mantle area
        # (g_cmb^2 * R_core^2); the product (g_cmb * M_core * C_p_core) rises
        # roughly linearly with planet mass, so the first-step dT_core/dt tracks
        # it. A 5 M_Earth run shows an O(2-3 kK) transient, so the linear term
        # gives a 7500 K ceiling there (about 2.5x headroom over the observed
        # 2700 K). The transient is sub-linear at the low-mass end rather than
        # the O(100 K) the linear term alone implies: with the super-liquidus
        # initial condition a 1 M_Earth run settles its core by about 1700 K on
        # the early steps, above the bare 1500 K linear value, which froze T_cmb
        # and exhausted the retry ladder. The floor gives the low-mass runs
        # headroom over that transient while the guard still rejects the much
        # larger jumps from a corrupted solve (an over-relaxed atol returns
        # T_core errors of many thousands of K).
        mass_tot = float(getattr(self._config.planet, 'mass_tot', 1.0) or 1.0)
        sanity_dT_core = max(
            3000.0, 1500.0 * mass_tot
        )  # max plausible T_core change per retry [K]

        # Immediately before the solve, so the state-heat integral this step
        # books is taken against the tables the step actually runs on.
        AragogRunner._refresh_entropy_eos(self._config, interior_o)

        # Capture IC for restoration on retry, and pre-call T_core for
        # the sanity check on retry success.
        t_start = float(solver.parameters.solver.start_time)
        t_end = float(solver.parameters.solver.end_time)
        dt_requested = t_end - t_start
        # The state vector this call starts from and the compression work of the re-solve
        # before it; every retry starts from them again.
        if S0_entry is None:
            S0_entry = solver._S0.copy()
        compression = solver._last_compression_J
        # Pre-rename helpfiles store this column as T_core; fall back so
        # resumed runs keep the jump guard on their first step.
        T_core_pre = float(hf_row.get('T_cmb', hf_row.get('T_core', 0.0)))

        # Reset atol scale to 1.0 at the start of each coupling step
        # (cleared regardless of retry outcome at end of method)
        solver._atol_sf = 1.0

        # Base CVODE controls captured before the first attempt and restored
        # in the finally block. rtol is re-read inside solve() every call, so
        # a per-attempt override on parameters.solver.rtol takes effect. The
        # step budget is cached at solver construction and reset() does not
        # re-read it, so the effective value is set on solver._max_steps
        # directly.
        base_rtol = float(solver.parameters.solver.rtol)
        base_max_steps = int(getattr(solver, '_max_steps', solver.parameters.solver.max_steps))
        # Rungs on the ramp raise the step budget and relax rtol up to the ceiling; rungs past
        # the last one hold both caps and halve dt. The caps and the rung count derive from these.
        stiff_ramp = _STIFF_RAMP
        rtol_ceiling = _rtol_ceiling(base_rtol)
        n_ramp_rungs = len(stiff_ramp)
        max_steps_cap = base_max_steps * stiff_ramp[-1][0]
        # At the 10x ceiling rtol moved E_residual_cons_frac from 1.46e-4 to 1.53e-4 and
        # Phi_global by ~3e-8 on a recovered mush step, with T_core unchanged; not asserted per run.
        rtol_cap = base_rtol * rtol_ceiling

        out = None
        # Running counts of CV_TOO_MUCH_WORK and other-mode attempts. stiff_seen
        # indexes the stiffness ramp so it climbs from rung 1 whenever stiffness
        # first appears; other_seen indexes the non-stiff atol/dt ramp so a
        # switch back to non-stiff does not jump straight to the atol cap.
        stiff_seen = 0
        other_seen = 0
        _diag_on = os.environ.get('PROTEUS_CI_NIGHTLY') == '1'
        try:
            # Range over the widest ladder. max_attempts holds the active
            # budget (6, widened to max_attempts_stiff on a stiff failure)
            # and drives the exhaustion check below.
            for attempt in range(1, max_attempts_stiff + 1):
                exit_if_stopped()
                _t0 = time.perf_counter()
                try:
                    solver.solve()
                except AcceptedStateRangeError as exc:
                    # An accepted state outside the EOS tables: never accept it; retry with
                    # half the step, and on the last attempt pass the error up (status 21).
                    if attempt >= max_attempts:
                        log.error(
                            'Aragog left the EOS tables at an accepted state on every attempt '
                            '(%d); stopping. %s',
                            attempt,
                            str(exc)[:200],
                        )
                        raise
                    other_seen += 1
                    dt_new = min(
                        dt_requested * (0.5**other_seen),
                        float(solver.parameters.solver.end_time) - t_start,
                    )
                    log.warning(
                        'Aragog attempt %d/%d left the EOS tables at an accepted state (%s). '
                        'Retrying with dt=%.3e yr.',
                        attempt,
                        max_attempts,
                        str(exc)[:200],
                        dt_new,
                    )
                    # a shorter step at the base controls, not looser ones of an earlier attempt
                    solver.parameters.solver.rtol = base_rtol
                    if hasattr(solver, '_max_steps'):
                        solver._max_steps = base_max_steps
                    solver._atol_sf = 1.0
                    solver.parameters.solver.start_time = t_start
                    solver.parameters.solver.end_time = t_start + dt_new
                    solver.reset()
                    solver._S0, solver._last_compression_J = S0_entry.copy(), compression
                    continue
                _solve_wall = time.perf_counter() - _t0
                out = solver.get_state()
                if _diag_on:
                    log.info(
                        'aragog diag: solve() attempt=%d dt=%.3e yr wall=%.2fs '
                        'status=%d t=%.3e yr',
                        attempt,
                        float(solver.parameters.solver.end_time) - t_start,
                        _solve_wall,
                        int(out.status),
                        float(hf_row.get('Time', 0.0)),
                    )

                # Accept full steps (status 0) and terminal events with advance
                # (status 1 with dt_actual > 0). Zero-advance events stall the
                # loop and are rejected.
                stopped_on_event = out.status == 1 and float(out.dt_actual) > 0.0
                if out.status == 0 or stopped_on_event:
                    # Post-solve sanity guard on the CMB temperature. It must
                    # pass to accept the step; a trip falls through to the retry
                    # ladder. sanity_reject_reason names the trip for the
                    # exhaustion message.
                    sanity_reject_reason = None

                    # Reject non-finite CMB temperatures and implausibly large jumps.
                    # The jump-magnitude check is inactive when T_core_pre <= 0.
                    tcore_endpoint = float(out.T_core)
                    # tcore_change_max is the intra-solve maximum change,
                    # >= the endpoint change by construction; on an older
                    # aragog it is absent and the endpoint change is used.
                    tcore_change_max = getattr(out, 'tcore_change_max', None)
                    finite_ok = np.isfinite(tcore_endpoint)
                    if tcore_change_max is not None:
                        finite_ok = finite_ok and np.isfinite(float(tcore_change_max))
                    if not finite_ok:
                        sanity_reject_reason = 'T_core is non-finite'
                    elif T_core_pre > 0:
                        dT = (
                            float(tcore_change_max)
                            if tcore_change_max is not None
                            else abs(tcore_endpoint - T_core_pre)
                        )
                        if dT > sanity_dT_core:
                            sanity_reject_reason = (
                                f'T_core jumped by up to {dT:.1f} K '
                                f'(>{sanity_dT_core:.0f} K sanity threshold)'
                            )

                    if sanity_reject_reason is not None:
                        log.warning(
                            'Aragog attempt %d (status=%d) rejected: %s. '
                            'Treating as failure and continuing retry ladder.',
                            attempt,
                            out.status,
                            sanity_reject_reason,
                        )
                        # Fall through to the retry/exhaustion branch below
                    else:
                        attempted_dt = float(solver.parameters.solver.end_time) - t_start
                        if stopped_on_event:
                            log.info(
                                'Aragog stopped on its terminal event after '
                                '%.3e yr of the %.3e yr step: the state is '
                                'valid up to the event, so the coupling '
                                'continues from there.',
                                float(out.dt_actual),
                                attempted_dt,
                            )
                        surface = _surface_of_a_range_stop(solver)
                        if outside_dt is not None:
                            surface = float(
                                solver.parameters.boundary_conditions.surface_temperature
                            )
                        self._track_step_progress(
                            interior_o,
                            float(out.dt_actual),
                            dt_requested if outside_dt is None else outside_dt,
                            hf_row,
                            surface,
                        )
                        if attempt > 1:
                            log.info(
                                'Aragog retry succeeded on attempt %d '
                                '(dt=%.3e yr, atol_sf=%.1fx; '
                                'was dt=%.3e yr, atol_sf=1.0x at attempt 1)',
                                attempt,
                                float(solver.parameters.solver.end_time) - t_start,
                                float(solver._atol_sf),
                                dt_requested,
                            )
                        return out

                # Determine the failure mode from the raw CVODE flag. status
                # stays scipy-compatible -1 for every CVODE failure, so it
                # cannot separate a step-budget exhaustion (recover by more
                # steps / looser rtol) from other failures (recover by a
                # smaller dt). cvode_flag == -1 is the authoritative predicate;
                # the name is the readable label. A status=0 result maps from
                # cvode_flag in {0, 2} (ROOT_RETURN), so a guard trip routes to
                # the dt-halving branch.
                cvode_flag = int(getattr(out, 'cvode_flag', 0) or 0)
                flag_name = str(getattr(out, 'cvode_flag_name', '') or '')
                is_too_much_work = cvode_flag == -1 or flag_name == 'TOO_MUCH_WORK'
                if is_too_much_work:
                    max_attempts = max_attempts_stiff
                    stiff_seen += 1
                else:
                    other_seen += 1

                if attempt >= max_attempts:
                    # status==0 here means the solver accepted every step but
                    # a post-solve sanity guard rejected each result, so report
                    # the guard that tripped rather than the misleading status=0.
                    if out.status == 0:
                        reason = f'status=0 but {sanity_reject_reason} on every attempt'
                    elif out.status == 1 and float(out.dt_actual) > 0.0:
                        # The step advanced, so what rejected it on every
                        # attempt was the core-temperature guard above, not
                        # the terminal event itself.
                        reason = (
                            'the solver stopped on its terminal event and '
                            f'{sanity_reject_reason} on every attempt'
                        )
                    elif out.status == 1:
                        # Accepted above whenever it advanced the state, so
                        # reaching here means the terminal event fired at the
                        # start of every attempt and the step never moved.
                        reason = (
                            'the solver stopped on its terminal event without '
                            'advancing the state on any attempt'
                        )
                    else:
                        reason = f'{ode_solver_name(self._config)} status={out.status}'
                        if flag_name:
                            reason += f' (cvode_flag={cvode_flag}, {flag_name})'
                    log.error(
                        'Aragog solver failed after %d attempts (%s). '
                        'Raising RetryLadderExhaustedError; the wrapper skips the step.',
                        attempt,
                        reason,
                    )
                    raise RetryLadderExhaustedError(
                        f'Aragog retry ladder exhausted: {reason} '
                        f'after {attempt} attempts at t={hf_row.get("Time", 0.0):.3e} yr'
                    )

                # dt of the attempt that just failed. A retry must never run
                # coarser than it, so clamp the scheduled dt below.
                dt_current = float(solver.parameters.solver.end_time) - t_start
                if is_too_much_work:
                    # Stiffness recovery, indexed by stiff_seen so it climbs
                    # from rung 1 whenever stiffness first appears. Raise the
                    # step budget first (wall-time cost only, no accuracy loss),
                    # relax rtol second (bounded), halve dt last. Ramp rungs hold
                    # dt and raise max_steps and rtol to the ceiling; rungs past
                    # the ramp hold the ceiling and halve the just-failed dt.
                    # atol_sf stays at 1.0 so the ramp relaxes rtol alone.
                    rung = stiff_seen
                    atol_sf_new = 1.0
                    if rung <= n_ramp_rungs:
                        ms_factor, rtol_factor = stiff_ramp[rung - 1]
                        max_steps_new = base_max_steps * ms_factor
                        rtol_new = base_rtol * min(rtol_factor, rtol_ceiling)
                        # Hold dt, but never run coarser than the failed attempt.
                        dt_new = min(dt_requested, dt_current)
                    else:
                        max_steps_new = max_steps_cap
                        rtol_new = rtol_cap
                        # Halve the just-failed dt so a stiff dt attempt is
                        # always strictly smaller than the attempt it retries,
                        # even after prior non-stiff dt shrinking.
                        dt_new = dt_current * 0.5
                    if hasattr(solver, '_max_steps'):
                        solver._max_steps = int(max_steps_new)
                    solver.parameters.solver.rtol = rtol_new
                    log.warning(
                        'Aragog CV_TOO_MUCH_WORK at t=%.3e yr (attempt %d/%d). '
                        'Retrying with max_steps=%d, rtol=%.2e, dt=%.3e yr, '
                        'atol_sf=%.1fx (was dt=%.3e yr).',
                        hf_row.get('Time', 0.0),
                        attempt,
                        max_attempts,
                        int(max_steps_new),
                        rtol_new,
                        dt_new,
                        atol_sf_new,
                        dt_requested,
                    )
                else:
                    # Other failure modes: halve dt so additional attempts gain
                    # resolution, not looser tolerance. Ramp atol_sf here only,
                    # indexed by other_seen so a switch back from the stiff
                    # branch does not jump straight to the atol cap. Restore base
                    # rtol and step budget in case a prior attempt was stiff.
                    atol_sf_new = min(
                        atol_sf_max, 1.0 + (atol_sf_max - 1.0) * (other_seen / 2.0)
                    )
                    dt_new = min(dt_requested * (0.5**other_seen), dt_current)
                    solver.parameters.solver.rtol = base_rtol
                    if hasattr(solver, '_max_steps'):
                        solver._max_steps = base_max_steps
                    log.warning(
                        'Aragog solver failed at t=%.3e yr (status=%d, attempt %d/%d). '
                        'Retrying with dt=%.3e yr, atol_sf=%.1fx (was dt=%.3e yr).',
                        hf_row.get('Time', 0.0),
                        out.status,
                        attempt,
                        max_attempts,
                        dt_new,
                        atol_sf_new,
                        dt_requested,
                    )
                solver.parameters.solver.start_time = t_start
                solver.parameters.solver.end_time = t_start + dt_new
                solver._atol_sf = atol_sf_new
                solver.reset()
                solver._S0, solver._last_compression_J = S0_entry.copy(), compression
        finally:
            # Always reset atol_sf so subsequent coupling steps start at 1.0x
            solver._atol_sf = 1.0
            # Restore the base CVODE controls the stiffness branch may have
            # raised, so the next coupling step starts from the configured
            # rtol and step budget.
            solver.parameters.solver.rtol = base_rtol
            if hasattr(solver, '_max_steps'):
                solver._max_steps = base_max_steps
            # Release the set starts: the next step takes them from the solution.
            solver.set_initial_dSdr_cmb(None)
            if self._config.interior_energetics.aragog.core_bc == 'core_module':
                solver.set_initial_core_temperature(None)
                solver.set_initial_shell_temperature(None)

        return out

    def _track_step_progress(
        self, interior_o, dt_actual, dt_attempted, hf_row, lid_surface=None
    ) -> None:
        """Refuse to keep taking steps that leave the run where it started.

        A step the terminal event cuts short is a valid solve, and one of them
        is nothing to worry about: the interior meets the phase change, stops
        at it, and the next step carries on from there. A run that covers
        almost none of the time it asks for is a different matter. Every solve
        still reports success, so nothing marks it as a failure, and the
        endpoint is a night of wall time spent a few years into the evolution.

        Judged as the ground covered over the last
        :data:`_STEP_PROGRESS_WINDOW` steps rather than step by step, and over
        a run of steps rather than consecutive ones. A run can alternate
        between stopping at the front and stepping normally and still be going
        nowhere, so counting only unbroken runs of short steps would let
        exactly that pattern through. Full steps enter the window on the same
        terms, which is what lets a stiff patch the interior works through
        leave nothing behind.

        A step that ends at the temperature range of the lid surface is left
        out of that window, however short it is: the next atmosphere starts at
        the new surface, which is progress as long as the surface moves on. All
        steps count in a second window of :data:`_STEP_PROGRESS_LONG_WINDOW`
        steps, which ends a run whose surface goes back and forth.

        The wrapper absorbs an ordinary solver failure by keeping the previous
        interior state for that step, on the expectation that the run steps
        past whatever caused it. A stall is not that: it repeats for as long
        as the front is there, and each absorbed one resets the failure streak
        that would otherwise end the run. This is raised as its own type for
        that reason, and the wrapper lets it through.

        Parameters
        ----------
        interior_o : Interior_t
            Interior state, whose progress window is updated in place.
        dt_actual : float
            Interval the step advanced [yr].
        dt_attempted : float
            Interval the coupling asked this step to cover [yr], before any
            shortening the retry ladder applied.
        hf_row : dict
            Current helpfile row, read for the time to report.
        lid_surface : float, optional
            Surface temperature at the start of the step [K], for a step that
            ended at the temperature range of the lid surface.

        Raises
        ------
        InteriorStalledError
            When a window is full and its steps covered less than
            :data:`_STEP_PROGRESS_MIN_SHARE` of their time (:func:`_stalled_steps`).
        """
        window = getattr(interior_o, 'aragog_step_progress', None)
        if window is None:
            window = []
            interior_o.aragog_step_progress = window
        at_range = () if lid_surface is None else (float(lid_surface),)
        window.append((float(dt_actual), float(dt_attempted), *at_range))
        del window[:-_STEP_PROGRESS_LONG_WINDOW]

        share = dt_actual / dt_attempted if dt_attempted > 0.0 else 0.0
        if share < _STEP_PROGRESS_MIN_SHARE and not at_range:
            log.warning(
                '    that is %.2f%% of the interval this step asked for',
                100.0 * share,
            )

        steps = _stalled_steps(window)
        if not steps:
            return

        # Cleared so a resumed run starts its own window rather than
        # inheriting a verdict it cannot check.
        interior_o.aragog_step_progress = []
        advanced, requested, mean = _covered(steps)
        percent = 100.0 * advanced / requested if requested else 0.0
        surfaces = [entry[2] for entry in steps if len(entry) == 3]
        raise InteriorStalledError(
            f'Over its last {len(steps)} steps the interior advanced '
            f'{advanced:.3e} yr of the {requested:.3e} yr those steps were given '
            f'({percent:.3f}%, on average {100.0 * mean:.3f}% of a step), '
            f'reaching t={hf_row.get("Time", 0.0):.3e} yr. '
            + (
                f'{len(surfaces)} of them ended at the temperature range of the lid surface, '
                f'which stayed between {min(surfaces):.1f} and {max(surfaces):.1f} K: the '
                'atmosphere moves the surface back.'
                if 2 * len(surfaces) > len(steps)
                else 'The run is not crossing the phase change, it is stopping at it. '
                + self._stall_remedy()
            )
        )

    def _stall_remedy(self) -> str:
        """Name the selected integrator. Setup rejects CVODE if its binding cannot load."""
        if self._config.interior_energetics.aragog.solver_method != 'cvode':
            return (
                'The scipy integrator does this where SUNDIALS CVODE integrates '
                'through: check `proteus doctor` for the CVODE solver and install '
                'it with `bash tools/get_cvode.sh` if it is missing.'
            )
        return (
            'CVODE is the integrator here and it loads, so a missing solver is '
            'not the cause. Every step is being cut short at a phase boundary: '
            'the melt-fraction, temperature and entropy step caps and the '
            'liquidus crossing at the bottom cell each stop the integration, and '
            'the run log records which one fired. Where the melt fraction '
            'collapses across less than one radial cell at the solidus, adding '
            'radial levels does not thin the front.'
        )

    @staticmethod
    def _build_helpfile_output(
        out: SolverOutput,
        hf_row: dict,
        interior_o=None,
        surface_d: float = 0.0,
        surface_bc_mode: str = 'flux',
        t_end: float | None = None,
        follows: bool = False,
    ) -> dict:
        """Build the PROTEUS helpfile dict from SolverOutput.

        Parameters
        ----------
        out : SolverOutput
            Aragog solver output.
        hf_row : dict
            Current helpfile row.
        interior_o : Interior_t, optional
            Interior object with the solver settings for the lid onset thickness.
        surface_d : float, optional
            Surface depth offset passed through to the output dict.
        surface_bc_mode : str, optional
            See :func:`_surface_flux_of_step` for ``F_int`` [W/m²].
            Only flux mode can give a non-zero ``lid_F_diff``.
        t_end : float, optional
            End of the step [yr]. Omit for a state without a step.
        follows : bool, optional
            True only for a flux that follows the melt temperature without a lid.
        """
        log.info(
            'Aragog entropy: T_surf=%.0f K, T_cmb=%.0f K, Phi=%.3f, status=%d',
            out.T_magma,
            out.T_core,
            out.Phi_global,
            out.status,
        )

        area_surf = 4.0 * np.pi * float(out.r_basic[-1]) ** 2
        F_radio = out.Q_radio_total / area_surf
        F_tidal = out.Q_tidal_total / area_surf
        F_int = _surface_flux_of_step(out, hf_row, surface_bc_mode, t_end, follows)
        lid_can_act = surface_bc_mode == 'flux' and not follows
        # a lid that is handed over to the mesh has no surface of its own
        live = lid_can_act and _lid_out(out, 'lid_delta') > 0.0

        return {
            'M_mantle': out.M_mantle,
            'M_core': hf_row.get('M_core', 0.0),
            'T_magma': out.T_magma,
            'lid_weight': _lid_out(out, 'lid_weight'),
            'lid_conductance': _lid_out(out, 'lid_conductance'),
            'lid_delta': _lid_out(out, 'lid_delta'),
            'lid_delta_on': _lid_onset_out(interior_o),
            'lid_T_surface': _lid_out(out, 'lid_T_surface'),
            'lid_T_base': _lid_out(out, 'lid_T_base'),
            'lid_T_node': float(out.T_basic[-1]),
            # NaN without an energy replay of the step
            'lid_weight_max': float(np.nan_to_num(_lid_out(out, 'lid_weight_max'))),
            'lid_remnant_time': _lid_out(out, 'lid_remnant_time'),
            'lid_remnant_heat': _lid_out(out, 'lid_remnant_heat'),
            'lid_lost': _lid_out(out, 'lid_lost'),
            'lid_lost_heat': _lid_out(out, 'lid_lost_heat'),
            'lid_stop_with_melt': _lid_out(out, 'lid_stop_with_melt'),
            'lid_F_diff': F_int - hf_row['F_atm'] if lid_can_act else 0.0,
            'lid_F_predicted': _lid_prediction(hf_row, out.lid_T_surface) if live else 0.0,
            'lid_slope_source': hf_row.get('lid_slope_source', 0) if live else 0,
            'Phi_global': out.Phi_global,
            'RF_depth': out.RF_depth,
            # The interior and atmosphere both count outward flux as positive [W/m²].
            'F_int': F_int,
            'M_mantle_liquid': out.M_mantle_liquid,
            'M_mantle_solid': out.M_mantle_solid,
            'Phi_global_vol': out.Phi_global_vol,
            # T_pot estimate: SPIDER uses the first node where Jconv > Jcond
            # (spider.py:1321-1327). Aragog SolverOutput doesn't split fluxes,
            # so approximate with the shallowest node where eddy diffusivity
            # exceeds a minimal threshold (indicates active convection). Falls
            # back to T_magma when the entire mantle is convective.
            'T_pot': _estimate_T_pot(out),
            'T_cmb': out.T_core,
            'T_cmb_node': float(out.T_basic[0]),
            'E_th_mantle': out.E_th,
            'Cp_eff': out.Cp_eff,
            'F_radio': F_radio,
            'F_tidal': F_tidal,
            # E_state_J and E_state_cons_J are diagnostic enthalpy snapshots;
            # do not build a residual on either.
            'E_state_J': out.E_state,
            'E_state_cons_J': out.E_state_cons,
            'F_cmb': out.F_cmb,
            'Q_radio_W': out.Q_radio_total,
            'Q_tidal_W': out.Q_tidal_total,
            # Per-call energy increments [J] integrated over the CVODE trajectory.
            'step_dE_F_int_J': out.step_dE_F_int_J,
            'step_dE_F_cmb_J': out.step_dE_F_cmb_J,
            'step_dE_Q_radio_J': out.step_dE_Q_radio_J,
            'step_dE_Q_tidal_J': out.step_dE_Q_tidal_J,
            # Equal to the 2 columns above; not summed into the conservation residual.
            'step_dE_Q_radio_cons_J': out.step_dE_Q_radio_cons_J,
            'step_dE_Q_tidal_cons_J': out.step_dE_Q_tidal_cons_J,
            # Per-call entropy-equation residual [J]. Telescoping discrete flux
            # divergence makes this machine-zero by construction.
            'step_solver_residual_J': out.step_solver_residual_J,
            # Per-call adiabatic compression work [J] from the structure
            # re-solve that preceded this step. Informational only: the
            # conservation residual is built from the entropy-transported
            # heat below, not from an enthalpy-plus-compression prediction.
            'step_dE_compression_J': out.step_dE_compression_J,
            # Per-call heat content change [J], cell mass times the integral of T dS:
            # the state side of the residual in coupler._populate_energy_residual.
            'step_dE_state_heat_J': out.step_dE_state_heat_J,
            # Giant-impact re-melt heat [J]. Initialized to zero and populated
            # by the accretion handler on impact iterations.
            'step_dE_impact_J': 0.0,
            # Boundary layer thickness, taken straight from the atmosphere
            # config. Surfaced here so the helpfile carries a single
            # backend-agnostic field for downstream tooling that has to
            # compare Aragog and Boundary runs side by side.
            'boundary_layer_thickness': surface_d,
        }

    @staticmethod
    def _write_output_ncdf(
        output_dir: str,
        time: float,
        out: SolverOutput,
        write_diagnostics: bool = False,
        T_surf_coupled: float | None = None,
        dSdr_cmb: float | None = None,
        T_core: float | None = None,
        mesh_surface_pressure: float | None = None,
        core_profile: dict | None = None,
    ):
        """Write entropy solver output to NetCDF using SolverOutput.

        A stratified ``core_module`` core also writes its shell temperatures as
        ``core_T_shell_state`` so a resume restarts the stable layer.

        Parameters
        ----------
        write_diagnostics : bool
            When True, append per-component flux decomposition and
            basic-node state to the NetCDF. See
            ``config.interior_energetics.write_flux_diagnostics``.
        T_surf_coupled : float or None
            PROTEUS-coupled surface temperature T_surf (the top of the
            conductive skin when AGNI runs with surf_state='skin'), stored
            alongside Aragog's adiabatic temp_s as a diagnostic (an in-loop
            snapshot holds the value from the previous coupling step); a
            resume reads T_surf from the helpfile.
        dSdr_cmb : float or None
            CMB entropy gradient state of the ``energy_balance`` or
            ``core_module`` core boundary condition at ``time``
            [J kg-1 K-1 m-1], written as ``dSdr_cmb_state`` so a resume
            restarts the boundary state where it was. None writes nothing.
        T_core : float or None
            Core temperature state of the ``core_module`` core boundary
            condition at ``time`` [K], written as
            ``T_core_state`` so a resume restarts the core temperature. None
            writes nothing.
        mesh_surface_pressure : float or None
            Surface pressure of the solver's Adams-Williamson mesh [Pa], the
            value fixed at solver setup; a resume rebuilds the same mesh from
            it. None writes nothing.
        """
        final = os.path.join(output_dir, 'data', format_subyear_time(time) + '_int.nc')
        with atomic_target(final) as fpath, nc.Dataset(fpath, mode='w') as ds:
            ds.description = 'Aragog entropy solver output'

            n_stag = len(out.S_final)
            n_basic = len(out.r_basic)
            ds.createDimension('staggered', n_stag)
            ds.createDimension('basic', n_basic)

            def _add(name, data, dim, units=''):
                v = ds.createVariable(name, np.float64, (dim,))
                v[:] = data
                v.units = units

            _add('entropy_s', out.S_final, 'staggered', 'J/kg/K')
            _add('temp_s', out.T_stag, 'staggered', 'K')
            _add('phi_s', out.phi_stag, 'staggered', '')
            _add('radius_s', out.r_stag / 1e3, 'staggered', 'km')
            _add('pres_s', out.P_stag / 1e9, 'staggered', 'GPa')
            _add('radius_b', out.r_basic / 1e3, 'basic', 'km')
            _add('log10visc_s', np.log10(np.maximum(out.visc_stag, 1e-10)), 'staggered', 'Pa s')
            visc_solid = getattr(out, 'visc_solid_stag', None)
            if visc_solid is not None:
                log10_solid = np.log10(np.maximum(visc_solid, 1e-10))
                _add('log10visc_solid_s', log10_solid, 'staggered', 'Pa s')
            _add('density_s', out.rho_stag, 'staggered', 'kg m-3')
            _add('Ftotal_b', out.heat_flux, 'basic', 'W m-2')
            _add('Htotal_s', out.heating, 'staggered', 'W kg-1')
            _add('mass_s', out.mass_stag, 'staggered', 'kg')
            # Diagnostic: per-component fluxes and basic-node state.
            # Gated by config.interior_energetics.write_flux_diagnostics.
            if write_diagnostics:
                _add('Jcond_b', out.jcond_b, 'basic', 'W m-2')
                _add('Jconv_b', out.jconv_b, 'basic', 'W m-2')
                _add('Jgrav_b', out.jgrav_b, 'basic', 'W m-2')
                _add('Jmix_b', out.jmix_b, 'basic', 'W m-2')
                _add('dSdr_b', out.dSdr_b, 'basic', 'J kg-1 K-1 m-1')
                _add('eddy_diff_b', out.eddy_diff, 'basic', 'm2 s-1')
                _add('phi_basic_b', out.phi_basic, 'basic', '')
                _add('T_basic_b', out.T_basic, 'basic', 'K')
                _add('cp_basic_b', out.cp_basic, 'basic', 'J kg-1 K-1')
                _add('rho_basic_b', out.rho_basic, 'basic', 'kg m-3')

            ds.createVariable('time', np.float64)
            ds['time'][...] = float(time)
            ds['time'].units = 'yr'

            ds.createVariable('phi_global', np.float64)
            ds['phi_global'][...] = out.Phi_global

            for name, value, units in (
                ('T_surf_coupled', T_surf_coupled, 'K'),
                ('dSdr_cmb_state', dSdr_cmb, 'J kg-1 K-1 m-1'),
                ('T_core_state', T_core, 'K'),
                ('mesh_surface_pressure', mesh_surface_pressure, 'Pa'),
                *lid_snapshot_fields(out),
                *aragog_core.frozen_profile_fields(core_profile),
            ):
                if value is None:
                    continue
                value = float(value)
                if not np.isfinite(value) and name != 'T_surf_coupled':
                    # A resume would restore it; leave it out so the reader falls back.
                    log.warning(
                        'Not writing non-finite %s (%s) at t=%.6g yr', name, value, time
                    )
                    continue
                ds.createVariable(name, np.float64)
                ds[name][...] = value
                ds[name].units = units

            t_shell = getattr(out, 'core_T_shell', None)
            if t_shell is not None and np.all(np.isfinite(t_shell)):
                ds.createDimension('shell', len(t_shell))
                _add('core_T_shell_state', t_shell, 'shell', 'K')


def earlier_snapshot_exists(output_dir: str, time: float) -> bool:
    """Whether an interior snapshot older than a simulation time is on disk.

    Used before discarding a snapshot, to check that the run keeps one to fall
    back on rather than being left with none.

    Parameters
    ----------
    output_dir : str
        Run output directory (contains ``data/``).
    time : float
        Simulation time to compare against [yr].

    Returns
    -------
    bool
        Whether at least one older snapshot exists.
    """
    # Compared against the stems on disk, so the cutoff rounds like the writer.
    cutoff = parse_subyear_time(format_subyear_time(time))
    for fpath in glob.glob(os.path.join(output_dir, 'data', '*_int.nc')):
        stem = os.path.basename(fpath).split('_int.nc')[0]
        try:
            snap_time = float(stem.replace('p', '.'))
            if snap_time < cutoff:
                return True
        except ValueError:
            continue
    return False


def discard_snapshot(output_dir: str, time: float) -> bool:
    """Delete the interior snapshot written for a simulation time.

    Used when a snapshot no longer describes the state the run ended the step
    in, so that a resume walks back to the last snapshot that does rather than
    loading one the helpfile has already moved past.

    Parameters
    ----------
    output_dir : str
        Run output directory (contains ``data/``).
    time : float
        Simulation time the snapshot is keyed on [yr].

    Returns
    -------
    bool
        Whether a snapshot was found and removed.
    """
    fpath = snapshot_path_for_time(os.path.join(output_dir, 'data'), time, '_int.nc')
    if not os.path.exists(fpath):
        return False
    os.remove(fpath)
    return True


def state_solution(state: np.ndarray, time: float, row: dict | None = None) -> OptimizeResult:
    """A one-column Aragog solution that holds a solver state vector at ``time`` [yr].

    Aragog reads its solution by attribute and by ``.get``, as on an OptimizeResult.
    ``y`` shares its memory with a float64 ``state``. ``row`` is the helpfile row of the state:
    its ``lid_weight`` [1] is the lid cover, and a cold remnant goes on from its
    ``lid_remnant_heat`` [J m-2]. Aragog takes a live lid without a cover as closed.
    """
    row = row or {}
    known = {'lid_remnant_heat': float(row.get('lid_remnant_heat', 0.0))}
    if 'lid_weight' in row:
        known['lid_cover'] = float(row['lid_weight'])
    return OptimizeResult(
        **known,
        y=np.asarray(state, dtype=float).reshape(-1, 1),
        t=np.array([float(time)]),
        status=0,
        cvode_flag=0,
        cvode_flag_name='SUCCESS',
        message='',
    )


def read_last_Sfield(output_dir: str, time: float):
    """Read the entropy field from the previous Aragog NetCDF output."""
    fpath = snapshot_path_for_time(os.path.join(output_dir, 'data'), time, '_int.nc')
    ds = nc.Dataset(fpath)
    try:
        S_stag = np.array(ds['entropy_s'][:])
    except (KeyError, IndexError):
        # Fallback: older output format without entropy; read T and convert
        log.warning('No entropy_s in %s; falling back to temp_s', fpath)
        S_stag = np.array(ds.get('temp_s', ds.get('temp_b', [3200.0]))[:])
    ds.close()
    return S_stag


def cmb_gradient_state(solver, core_bc: str) -> float | None:
    """CMB entropy gradient state of an ``energy_balance`` or ``core_module`` solve.

    ``get_current_dSdr_cmb`` identifies the slot by the state-vector length
    alone, which ``bower2018`` shares (its extra slot holds T_core), so the
    boundary condition is checked here.

    Parameters
    ----------
    solver : EntropySolver
        Aragog solver after at least one solve.
    core_bc : str
        ``interior_energetics.aragog.core_bc``.

    Returns
    -------
    float or None
        dSdr_cmb [J kg-1 K-1 m-1] for ``energy_balance`` or ``core_module``, else None.
    """
    if core_bc not in ('energy_balance', 'core_module') or not hasattr(
        solver, 'get_current_dSdr_cmb'
    ):
        return None
    return solver.get_current_dSdr_cmb()


def mesh_surface_pressure_state(solver) -> float | None:
    """Surface pressure of the solver's Adams-Williamson mesh [Pa].

    The value is set once at solver setup from the helpfile ``P_surf`` and is
    not updated by later coupling steps, so a resume must rebuild the mesh
    from the stored value, not from the ``P_surf`` of the restored row.

    Parameters
    ----------
    solver : EntropySolver
        Aragog solver.

    Returns
    -------
    float or None
        ``parameters.mesh.surface_pressure`` [Pa], or None when the solver
        does not expose it.
    """
    try:
        return float(solver.parameters.mesh.surface_pressure)
    except (AttributeError, TypeError, ValueError):
        return None


def write_final_snapshot(config: Config, interior_o: Interior_t, dirs: dict, hf_row: dict):
    """Write the Aragog state at the end of a run so a resume can find it.

    The file name comes from ``hf_row['Time']``, so this rewrites the last
    in-loop snapshot and must carry the same CMB gradient state. Nothing is
    written on the research-only diffrax path: this solver is not advanced
    there, and that runner writes snapshots only on its written steps, so a
    final time that is not a written step has no snapshot to resume from.

    Parameters
    ----------
    config : Config
        PROTEUS configuration.
    interior_o : Interior_t
        Interior object holding the Aragog solver.
    dirs : dict
        Run directories; ``dirs['output']`` is the run output directory.
    hf_row : dict
        Final helpfile row.
    """
    interior_o.trap_snapshot = None
    if _DIFFRAX_RESEARCH_ONLY:
        # The diffrax runner writes its own snapshots; the numpy solver is stale.
        return
    solver = interior_o.aragog_solver
    AragogRunner._write_output_ncdf(
        dirs['output'],
        hf_row['Time'],
        solver.get_state(),
        write_diagnostics=getattr(config.interior_energetics, 'write_flux_diagnostics', False),
        T_surf_coupled=hf_row.get('T_surf'),
        dSdr_cmb=cmb_gradient_state(solver, config.interior_energetics.aragog.core_bc),
        T_core=aragog_core.core_temperature_state(
            solver, config.interior_energetics.aragog.core_bc
        ),
        mesh_surface_pressure=mesh_surface_pressure_state(solver),
        core_profile=aragog_core.frozen_profile(interior_o),
    )
    # The rewrite above replaces the file, so restore the fO2 profile that
    # the in-loop step appended to it.
    finish_snapshot(config, dirs, hf_row['Time'], interior_o, hf_row)


def infer_mesh_surface_pressure(output_dir: str, time: float, mesh) -> float | None:
    """Adams-Williamson mesh surface pressure implied by a snapshot [Pa].

    For a snapshot without ``mesh_surface_pressure``: each staggered cell
    stores P = rho_s g / beta (exp(beta (R - r)) - 1) + P_surface, so
    P_surface follows from its pressure, its radius and the mesh parameters.
    It is taken from the top cell and accepted only if every cell gives the
    same value within 1e-9 of the largest pressure plus 1 Pa, which covers the
    float round trip of the stored profile and the rounding of g and R in an
    11-digit helpfile. A value within that tolerance of 0 is returned as
    exactly 0.

    Parameters
    ----------
    output_dir : str
        Run output directory.
    time : float
        Snapshot time [yr].
    mesh : object
        Aragog mesh parameters (``surface_density``,
        ``gravitational_acceleration``, ``adams_williamson_beta``,
        ``outer_radius``).

    Returns
    -------
    float or None
        Surface pressure [Pa], or None when the snapshot lacks the profile, holds
        unwritten (masked) or mismatched pressure and radius arrays, the result
        is not finite, or the profile does not follow this mesh.
    """
    fpath = snapshot_path_for_time(os.path.join(output_dir, 'data'), time, '_int.nc')
    with nc.Dataset(fpath) as ds:
        if 'pres_s' not in ds.variables or 'radius_s' not in ds.variables:
            return None
        P_raw, r_raw = ds['pres_s'][:], ds['radius_s'][:]
        if np.ma.is_masked(P_raw) or np.ma.is_masked(r_raw):
            return None
        P = np.asarray(P_raw, dtype=float).ravel() * 1e9
        r = np.asarray(r_raw, dtype=float).ravel() * 1e3
    if P.size == 0 or P.size != r.size:
        return None
    rho_s = float(mesh.surface_density)
    g = float(mesh.gravitational_acceleration)
    beta = float(mesh.adams_williamson_beta)
    P_surf_cells = P - rho_s * g / beta * np.expm1(beta * (float(mesh.outer_radius) - r))
    if not np.all(np.isfinite(P_surf_cells)):
        return None
    value = float(P_surf_cells[-1])
    tol = 1e-9 * float(np.max(np.abs(P))) + 1.0
    if np.max(np.abs(P_surf_cells - value)) > tol or value < -tol:
        return None
    return 0.0 if abs(value) <= tol else value


def _snapshot_scalar(output_dir: str, time: float, name: str) -> tuple[float | None, str]:
    """Scalar ``name`` from the snapshot at ``time`` and its status.

    Returns ``(value, 'ok')`` for a finite value, else ``(None, status)`` with
    status ``'absent'`` (not in the file, never assigned, or not one value) or
    ``'not finite'``.
    """
    fpath = snapshot_path_for_time(os.path.join(output_dir, 'data'), time, '_int.nc')
    with nc.Dataset(fpath) as ds:
        if name not in ds.variables:
            return None, 'absent'
        raw = ds[name][:]
        if np.size(raw) != 1 or np.ma.is_masked(raw):
            return None, 'absent'
        value = float(np.asarray(raw).item())
    return (value, 'ok') if np.isfinite(value) else (None, 'not finite')


def lid_snapshot_fields(out) -> list[tuple[str, float, str]]:
    """Sub-grid lid state of a solver output as snapshot scalars.

    Parameters
    ----------
    out : SolverOutput
        Aragog output; ``lid_delta`` is NaN with the lid off and 0 for a lid
        handed over to the mesh.

    Returns
    -------
    list of (name, value, units)
        ``lid_delta_state`` [m] and ``lid_E_state`` [J m-2], with
        ``lid_handover_time_state`` [yr] when the hand-over time is known;
        empty with the lid off.
    """
    delta = float(getattr(out, 'lid_delta', float('nan')))
    if np.isnan(delta):
        return []
    fields = [
        ('lid_delta_state', delta, 'm'),
        ('lid_E_state', float(getattr(out, 'lid_E', float('nan'))), 'J m-2'),
    ]
    t_ho = float(getattr(out, 'lid_handover_time', float('nan')))
    if np.isfinite(t_ho):
        fields.append(('lid_handover_time_state', t_ho, 'yr'))
    return fields


def _snapshot_top_cell(output_dir: str, time: float) -> tuple[float, float] | None:
    """Density [kg/m3] and surface area [m2] of the top cell of the snapshot at ``time``, or None
    where it holds no cell masses or radii."""
    fpath = snapshot_path_for_time(os.path.join(output_dir, 'data'), time, '_int.nc')
    with nc.Dataset(fpath) as ds:
        if 'mass_s' not in ds.variables or 'radius_b' not in ds.variables:
            return None
        mass, r = float(ds['mass_s'][-1]), np.asarray(ds['radius_b'][-2:], dtype=float) * 1e3
    volume = 4.0 / 3.0 * np.pi * (r[1] ** 3 - r[0] ** 3)
    return mass / volume, 4.0 * np.pi * r[1] ** 2


def restore_lid_start(
    solver, output_dir: str, time: float, *, cover: float | None = None, remnant: float = 0.0
) -> None:
    """Hand the sub-grid lid of the snapshot at ``time`` to the solver on resume.

    A solver with the lid off takes nothing. A snapshot without a finite lid
    thickness and energy starts the phantom lid at ``lid_delta_lo`` and says
    so at WARNING. Call it before ``set_initial_entropy``, which builds the
    lid start of a new solver from the set lid. On another structure than that
    of the snapshot the lid keeps its total mass and heat, as in an update
    inside a run.

    Parameters
    ----------
    solver : EntropySolver
        Aragog solver of the resumed run.
    output_dir : str
        Run output directory.
    time : float
        Time of the snapshot [yr].
    cover : float or None
        Final lid area fraction [0, 1] from the matching row. This selects the
        stable surface of a live lid when the balance has two stable roots.
        Without it a live lid is closed.
    remnant : float
        ``lid_remnant_heat`` [J m-2] of the matching row. A cold remnant in the snapshot goes on
        from it; with 0 it counts as a lid that is lost now.

    Raises
    ------
    ValueError
        For a stored lid that ``set_initial_lid`` refuses: a thickness at or
        below 0 other than the handed-over ``(0, 0)``, a negative hand-over
        time, a hand-over time with a live lid, an invalid area fraction or a
        remnant heat that is not finite and >= 0; and for a mass of the top cell
        that is not finite and above 0.
    """
    if not getattr(solver, '_n_lid', 0):
        return
    delta, status_d = _snapshot_scalar(output_dir, time, 'lid_delta_state')
    E_lid, status_e = _snapshot_scalar(output_dir, time, 'lid_E_state')
    if delta is None or E_lid is None:
        log.warning(
            'Snapshot lid thickness is %s and lid energy is %s; the sub-grid lid '
            'restarts as the phantom lid at lid_delta_lo.',
            status_d,
            status_e,
        )
        return
    cell = _snapshot_top_cell(output_dir, time)
    if cell is None:
        log.warning('The snapshot holds no mass of the top cell; the lid keeps its thickness.')
    t_ho, _ = _snapshot_scalar(output_dir, time, 'lid_handover_time_state')
    try:
        solver.set_initial_lid(
            delta,
            E_lid,
            float('nan') if t_ho is None else t_ho,
            cover=cover,
            cell=cell,
            remnant=remnant,
        )
    except ValueError as e:
        raise ValueError(
            f'Resume: the lid of the snapshot at t = {time} yr is refused: {e}'
        ) from e


def get_all_output_times(output_dir: str):
    files = glob.glob(output_dir + '/data/*_int.nc')
    years = [parse_subyear_time(f.split('/')[-1].split('_int')[0]) for f in files]
    mask = np.argsort(years)

    return [years[i] for i in mask]


def read_ncdf(fpath: str):
    out = {}
    ds = nc.Dataset(fpath)

    for key in ds.variables.keys():
        out[key] = ds.variables[key][:]

    ds.close()
    return out


def read_ncdfs(output_dir: str, times: list):
    return [
        read_ncdf(snapshot_path_for_time(os.path.join(output_dir, 'data'), t, '_int.nc'))
        for t in times
    ]
