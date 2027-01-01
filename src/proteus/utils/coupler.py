# Functions used to help run PROTEUS which are mostly module agnostic.

# Import utils-specific modules
from __future__ import annotations

import functools
import glob
import inspect
import io
import json
import logging
import math
import os
import signal
import subprocess
import sys
from datetime import datetime
from typing import TYPE_CHECKING

import matplotlib as mpl  # noqa

mpl.use('Agg')  # noqa
from string import ascii_letters

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from proteus.outgas.melt_oxygen import melt_silicate_oxygen
from proteus.utils import archive, julia_env
from proteus.utils.constants import (
    condensate_density,
    const_G,
    element_list,
    gas_list,
    noble_gases,
    secs_per_hour,
    secs_per_minute,
    soluble_gases,
    vol_element_list,
    vol_gas_list,
    vol_list,
)
from proteus.utils.helper import (
    NETCDF_DIGEST,
    UpdateStatusfile,
    format_subyear_time,
    get_proteus_dir,
    netcdf_digest,
    parse_subyear_time,
    safe_rm,
    spectrum_files,
)
from proteus.utils.plot import profile_sample_tmin, sample_times

if TYPE_CHECKING:
    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)

LOCKFILE_NAME = 'keepalive'
AGNI_MIN_VERSION = '1.15.0'
OBLIQUA_MIN_VERSION = '0.1.0'


def _get_current_time():
    """
    Get the current system time as a formatted string.
    """
    return str(datetime.now().strftime('%Y-%m-%d %H:%M:%S %Z'))


def _get_git_revision(dir: str) -> str:
    """Git hash of the repository in `dir`, or 'unknown'. Leaves the working directory
    alone, so a process whose own working directory is gone still gets the hash."""
    try:
        out = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=dir, stderr=subprocess.DEVNULL, timeout=5
        )
    except Exception:
        return 'unknown'
    return out.decode('ascii').strip()


def _get_socrates_version():
    """
    Get the installed SOCRATES version.
    """
    RAD_DIR = os.environ.get('RAD_DIR')
    if RAD_DIR is None:
        raise EnvironmentError('RAD_DIR environment variable is not set.')

    verpath = os.path.join(RAD_DIR, 'version')
    with open(verpath, 'r') as hdl:
        ver = hdl.read().replace('\n', '')
    return str(ver)


def _get_spider_version():
    """
    Get the installed SPIDER version.
    """

    # This is the only one that we use, and it won't be updated in the future.
    return '0.2.0'


def _get_petsc_version():
    """
    Get the installed PETSc version.
    """

    # Like SPIDER, this is the only one that we use
    return '1.3.19.0'


def _get_agni_version(dirs: dict):
    """
    Get the installed AGNI version
    """
    from tomllib import load as tomlload

    with open(os.path.join(dirs['agni'], 'Project.toml'), 'rb') as hdl:
        agni_meta = tomlload(hdl)
    return agni_meta['version']


def _get_obliqua_version(dirs: dict):
    """
    Get the installed Obliqua version
    """
    from tomllib import load as tomlload

    with open(os.path.join(dirs['obliqua'], 'Project.toml'), 'rb') as hdl:
        obliqua_meta = tomlload(hdl)
    return obliqua_meta['version']


def _get_julia_version() -> str:
    """Return the version of the Julia that PROTEUS uses.

    That is ``PYTHON_JULIAPKG_EXE`` when it is set, else the ``julia`` on
    ``PATH``; juliacall does not fall back to ``PATH`` from a set variable.

    Returns
    -------
    str
        The version, for example ``1.13.1``, or a note that no Julia was found,
        that ``PYTHON_JULIAPKG_EXE`` names no executable file, or that the
        binary reported no version (it failed, printed nothing or could not run).
    """
    from proteus.utils.helper import proteus_julia_exe

    raw = os.environ.get('PYTHON_JULIAPKG_EXE')
    exe = proteus_julia_exe()
    if raw and exe is None:
        return f'unknown (PYTHON_JULIAPKG_EXE={raw} is not an executable file)'
    exe = exe or 'julia'
    try:
        return subprocess.check_output([exe, '--version']).decode('utf-8').split()[-1]
    except FileNotFoundError:
        return 'unknown (julia not installed)'
    except (subprocess.CalledProcessError, IndexError, OSError):
        return f'unknown ({exe} --version reported no version)'


def _get_lavatmos_version() -> str:
    """
    Get the installed LavAtmos version.
    """
    LAVA_DIR = os.environ.get('LAVA_DIR')
    if LAVA_DIR is None:
        return 'unknown (LAVA_DIR not set)'
    return _get_git_revision(LAVA_DIR)


def _get_thermoengine_version() -> str:
    """
    Get the installed ThermoEngine version.

    This is a python module but is optional, so might not be installed.
    """

    try:
        import thermoengine
    except ImportError:
        return 'unknown (thermoengine not installed)'
    return thermoengine.__version__


def _get_petitradtrans_version() -> str:
    """
    Get the installed petitRADTRANS version.

    Reads package metadata instead of importing petitRADTRANS directly: the
    editable meson-python install re-runs its build step on first import in
    each new process, which races between parallel runs sharing the install.
    """

    from importlib.metadata import PackageNotFoundError, version

    try:
        return version('petitRADTRANS')
    except PackageNotFoundError:
        return 'unknown (petitRADTRANS not installed)'


def vulcan_problem(config: Config) -> str | None:
    """Return what is wrong with VULCAN and its fix, when the config uses VULCAN.

    The check is the doctor's: VULCAN missing, or below the ``fwl-vulcan`` floor in
    ``pyproject.toml``. A VULCAN without the network files of its git clone (the PyPI
    wheel) fails too. It holds in every ``atmos_chem.mode``, since ``proteus offchem`` runs
    VULCAN whatever the mode is; ``validate_module_versions`` calls it only when the run does.
    """
    if config.atmos_chem.module != 'vulcan':
        return None
    from proteus.doctor import PASS, _dependency_specs, check_python_package

    vulcan = check_python_package('fwl-vulcan', _dependency_specs().get('fwl-vulcan'))
    if vulcan.status != PASS:
        return (
            f'VULCAN module is missing or out of date: {vulcan.message}. Fix: {vulcan.fix_cmd}'
        )
    from vulcan.paths import THERMO_DIR

    network = os.path.join(THERMO_DIR, 'CHO_photo_network.txt')
    if not os.path.isfile(network):
        return (
            f'VULCAN network file not found: {network}. VULCAN reads its data from its git '
            'clone. Fix: bash tools/get_vulcan.sh'
        )
    return None


def fwl_io_problem() -> str | None:
    """Return why the installed fwl-io is below ``FWL_IO_FLOOR``, with the fix, or None.

    Every run reads its datasets through fwl-io, so the check holds for every config.
    A version string that does not parse is no evidence of an old fwl-io: it only warns.
    """
    from importlib.metadata import PackageNotFoundError, version

    from packaging.version import InvalidVersion, Version

    from proteus.data import FWL_IO_FLOOR

    installed = None
    try:
        installed = version('fwl-io')
        if Version(installed) >= Version(FWL_IO_FLOOR):
            return None
    except PackageNotFoundError:
        return f'fwl-io is not installed. Fix: pip install "fwl-io>={FWL_IO_FLOOR}"'
    except (InvalidVersion, TypeError, KeyError):  # TypeError, KeyError: no version field
        log.warning(
            f'cannot parse the installed fwl-io version {installed!r}; '
            f'PROTEUS needs fwl-io>={FWL_IO_FLOOR}'
        )
        return None
    fix = f'pip install -U "fwl-io>={FWL_IO_FLOOR}"'
    try:  # the doctor's fix knows an editable checkout; it is advice, so a failure keeps pip
        from packaging.requirements import Requirement

        from proteus.doctor import check_python_package

        fix = (
            check_python_package('fwl-io', Requirement(f'fwl-io>={FWL_IO_FLOOR}')).fix_cmd
            or fix
        )
    except Exception as exc:
        log.warning(f'the doctor could not build the fwl-io fix: {exc}')
    return f'fwl-io {installed} is below the version PROTEUS needs ({FWL_IO_FLOOR}). Fix: {fix}'


def validate_module_versions(dirs: dict, config: Config):
    """Raise if module versions are incompatible."""

    log.info('Validating module versions')

    # Read PROTEUS dependencies
    from importlib.metadata import requires

    deps_raw = requires('fwl-proteus')

    # Get minimum required version for a module (return None if no version specified)
    def _get_expver(mod):
        for v in deps_raw:
            if '=' not in v:
                continue
            vmod = v.split('=')[0].strip('>')  # get name of module
            vver = v.split('=')[1]  # get req version of module
            if mod == vmod:
                return vver
        return None

    # Split version string into major/minor/patch components
    def _split_ver(vver):
        # ignore 'alpha' part and remove leading letters
        vver = vver.split('-')[0].strip(ascii_letters)

        # split into version parts
        s = vver.split('.')
        major = int(s[0])
        minor = int(s[1])
        try:
            patch = int(s[2])
        except Exception:
            patch = 0
        return major, minor, patch

    def _valid_ver(act_str: str, exp_str: str, name: str) -> bool:
        """Check if found version is compatible with expected version.

        Parameters
        -----------
        - act_str:str
            Actual module version found installed
        - exp_str:str
            Expected or required version of the module
        - name:str
            Module name

        Returns
        ----------
        - bool
            Version is compatible
        """

        # return True if expected is None
        if exp_str is None:
            return True

        # convert from string to m/m/p format (or y/m/d format)
        vact = _split_ver(act_str)
        vexp = _split_ver(exp_str)

        log.debug(f'Parsed {name:10s} version as {vact}. Requires>={vexp}')

        # Lexicographic tuple comparison (correct semver ordering)
        if vact >= vexp:
            return True

        log.error(f'{name} module is out of date: installed {act_str} < expected {exp_str}')
        return False

    # Loop through required modules...
    valid = True

    # Interior module
    match config.interior_energetics.module:
        case 'spider':
            # do not validate SPIDER version
            pass
        case 'aragog':
            from aragog import __version__ as aragog_version

            valid &= _valid_ver(aragog_version, _get_expver('fwl-aragog'), 'Aragog')

    # Struct module
    if config.interior_struct.module == 'zalmoxis':
        from zalmoxis import __version__ as zalmoxis_version

        valid &= _valid_ver(zalmoxis_version, _get_expver('fwl-zalmoxis'), 'Zalmoxis')

    # Atmosphere module
    match config.atmos_clim.module:
        case 'janus':
            from janus import __version__ as janus_version

            valid &= _valid_ver(janus_version, _get_expver('fwl-janus'), 'JANUS')
        case 'agni':
            valid &= _valid_ver(_get_agni_version(dirs), AGNI_MIN_VERSION, 'AGNI')

    # Outgassing module
    if config.outgas.module == 'calliope':
        from calliope import __version__ as calliope_version

        valid &= _valid_ver(calliope_version, _get_expver('fwl-calliope'), 'CALLIOPE')

    # Escape module
    match config.escape.module:
        case 'zephyrus':
            from zephyrus import __version__ as zephyrus_version

            valid &= _valid_ver(zephyrus_version, _get_expver('fwl-zephyrus'), 'ZEPHYRUS')
        case 'boreas':
            from boreas import __version__ as boreas_version

            valid &= _valid_ver(boreas_version, _get_expver('boreas'), 'BOREAS')

    # Star module
    if config.star.module == 'mors':
        from mors import __version__ as mors_version

        valid &= _valid_ver(mors_version, _get_expver('fwl-mors'), 'MORS')

    # Orbit module
    if config.orbit.module == 'obliqua':
        valid &= _valid_ver(_get_obliqua_version(dirs), OBLIQUA_MIN_VERSION, 'Obliqua')

    # Data layer: every dataset is read through fwl-io
    if problem := fwl_io_problem():
        log.error(problem)
        valid = False

    # Atmospheric chemistry module, when mode runs it: its floor sits in an extra, which
    # _get_expver misreads
    if config.atmos_chem.mode == 'offline' and (problem := vulcan_problem(config)):
        log.error(problem)
        valid = False

    # Exit
    if not valid:
        UpdateStatusfile(dirs, 20)
        raise EnvironmentError(
            'Out-of-date modules detected. Refer to the Troubleshooting guide:\n'
            'https://proteus-framework.org/proteus/troubleshooting.html'
        )
    log.info(' ')


def print_system_configuration(dirs: dict):
    """
    Print the current system configuration.
    """
    import platform
    import pwd
    import sys

    # Try to get the login name using os.getlogin()
    try:
        username = os.getlogin()
    except OSError:
        username = pwd.getpwuid(os.getuid()).pw_name

    log.info('Current time      ' + _get_current_time())
    log.info('Python version    ' + sys.version.split(' ')[0])
    log.info('Julia version     ' + _get_julia_version())
    if julia_env.JULIA_THREADS_NOTE:
        log.info(julia_env.JULIA_THREADS_NOTE)
    if julia_env.JULIA_EXIT_NOTE:
        log.info(julia_env.JULIA_EXIT_NOTE)
    log.info('System hostname   ' + str(os.uname()[1]))
    log.info('System username   ' + str(username))
    log.info('Platform type     ' + str(platform.system()))
    log.info('FWL data path     ' + dirs['fwl'])
    log.info(' ')


def print_module_configuration(dirs: dict, config: Config, config_path: str):
    """
    Print the current module configuration, with versions.
    """

    # PROTEUS
    from proteus import __version__ as proteus_version

    log.info('PROTEUS version   ' + proteus_version)
    log.info('PROTEUS location  ' + dirs['proteus'])
    log.info('PROTEUS git hash  ' + _get_git_revision(dirs['proteus']))
    log.info(' ')

    log.info('Config file       ' + str(config_path))
    log.info('Output path       ' + dirs['output'])
    log.info('Temporary path    ' + dirs['temp'])
    log.info(' ')

    # Interior module
    write = 'Interior module   %s' % config.interior_energetics.module
    match config.interior_energetics.module:
        case 'spider':
            write += ' version ' + _get_spider_version()
        case 'aragog':
            from aragog import __version__ as aragog_version

            write += ' version ' + aragog_version
    log.info(write)
    if config.interior_energetics.module == 'spider':
        log.info('  - PETSc         version ' + _get_petsc_version())

    # Atmosphere module
    write = 'Atmos_clim module %s' % config.atmos_clim.module
    match config.atmos_clim.module:
        case 'janus':
            from janus import __version__ as janus_version

            write += ' version ' + janus_version
        case 'agni':
            write += ' version ' + _get_agni_version(dirs)
    log.info(write)
    if config.atmos_clim.module in ['janus', 'agni']:
        log.info('  - SOCRATES      version %s at %s' % (_get_socrates_version(), dirs['rad']))

    # Outgassing module
    write = 'Outgas module     %s' % config.outgas.module
    match config.outgas.module:
        case 'calliope':
            from calliope import __version__ as calliope_version

            write += ' version ' + calliope_version
        case 'atmodeller':
            from atmodeller import __version__ as atmodeller_version

            write += ' version ' + atmodeller_version

    log.info(write)
    if config.outgas.vapourise:
        log.info('  - LavAtmos      version ' + _get_lavatmos_version())
        log.info('  - ThermoEngine  version ' + _get_thermoengine_version())

    # Escape module
    write = 'Escape module     %s' % config.escape.module
    match config.escape.module:
        case 'zephyrus':
            from zephyrus import __version__ as zephyrus_version

            write += ' version ' + zephyrus_version
        case 'boreas':
            from boreas import __version__ as boreas_version

            write += ' version ' + boreas_version
    log.info(write)

    # Star module
    write = 'Star module       %s' % config.star.module
    if config.star.module == 'mors':
        from mors import __version__ as mors_version

        write += ' version ' + mors_version
    log.info(write)

    # Orbit module
    write = 'Orbit module      %s' % config.orbit.module
    if config.orbit.module == 'obliqua':
        write += ' version ' + _get_obliqua_version(dirs)
    log.info(write)
    if config.orbit.module in ['lovepy', 'obliqua']:
        log.info('  - Julia         version ' + _get_julia_version())

    # Accretion module
    log.info('Accretion module  %s' % config.accretion.module)

    # Atmospheric chemistry module
    write = 'Atmos_chem module %s' % config.atmos_chem.module
    match config.atmos_chem.module:
        case 'vulcan':
            from vulcan import __version__ as vulcan_version

            write += ' version ' + vulcan_version
    log.info(write)

    # Observations synthesis module
    write = 'Observe module    %s' % config.observe.module
    if config.observe.module == 'petitRADTRANS':
        write += ' version ' + _get_petitradtrans_version()

    log.info(write)

    # End spacer
    log.info(' ')


def print_citation(config: Config):
    """
    Print information on which papers should be cited.
    """

    log.info('If you use these results in a publication, please cite:')

    def _cite(key: str, url: str):
        log.info('  - ' + key + ', ' + url)

    # Core PROTEUS papers
    _cite('Lichtenberg et al. (2021)', 'https://doi.org/10.1029/2020JE006711')
    _cite('Nicholls et al. (2024)', 'https://doi.org/10.1029/2024JE008576')

    # Atmosphere module
    match config.atmos_clim.module:
        case 'janus':
            _cite('Graham et al. (2021)', 'https://doi.org/10.3847/PSJ/ac214c')
        case 'agni':
            _cite('Nicholls et al. (2025)', 'https://doi.org/10.1093/mnras/stae2772')
        case _:
            pass

    # Interior module
    match config.interior_energetics.module:
        case 'spider':
            _cite('Bower et al. (2021)', 'https://doi.org/10.3847/PSJ/ac5fb1')
        case 'aragog':
            # _cite("Bower et al. (2025)", "in prep")
            pass
        case _:
            pass

    # Outgassing module
    match config.outgas.module:
        case 'calliope':
            # Covered by Nicholls et al. (2024, 2025)
            pass
        case 'atmodeller':
            # _cite("Bower et al. (2025)", "in prep")
            pass
        case _:
            pass

    # Escape module
    match config.escape.module:
        case 'zephyrus':
            # _cite("Postolec et al. (2025)", "in prep")
            pass
        case _:
            pass

    # Star module
    match config.star.module:
        case 'mors':
            _cite('Johnstone et al. (2021)', 'https://doi.org/10.1051/0004-6361/202038407')
        case _:
            pass

    # Orbit module
    match config.orbit.module:
        case 'lovepy':
            _cite('Hay & Matsuyama (2019)', 'https://doi.org/10.3847/1538-4357/ab0c21')
        case _:
            pass

    # Accretion module
    match config.accretion.module:
        case 'morrigan':
            _cite('Kimura et al. (2025)', 'https://doi.org/10.3847/1538-4357/ade992')
        case _:
            pass

    # Observations synthesis module
    match config.observe.module:
        case 'petitRADTRANS':
            _cite('Mollière et al. (2019)', 'https://doi.org/10.1051/0004-6361/201935470')
        case _:
            pass

    # Atmospheric chemistry module
    match config.atmos_chem.module:
        case 'vulcan':
            _cite('Tsai et al. (2021)', 'https://doi.org/10.3847/1538-4357/ac29bc')
        case _:
            pass


def print_header():
    log.info(':::::::::::::::::::::::::::::::::::::::::::::::::::::::')
    log.info('                   PROTEUS framework                   ')
    log.info('            Copyright (C) %4d Forming Worlds          ' % (datetime.now().year))
    log.info(':::::::::::::::::::::::::::::::::::::::::::::::::::::::')
    log.info(' ')


def print_stoptime(start_time):
    end_time = datetime.now()
    log.info('Simulation stopped at: ' + _get_current_time())

    run_time = end_time - start_time
    run_time = run_time.total_seconds()
    if run_time > secs_per_hour:
        log.info('Total runtime: %.2f hours' % (run_time / secs_per_hour))
    elif run_time > secs_per_minute:
        log.info('Total runtime: %.2f minutes' % (run_time / secs_per_minute))
    else:
        log.info('Total runtime: %.2f seconds' % run_time)

    log.info(' ')


def assert_mass_conservation(
    hf_row: dict,
    atol_frac: float = 1e-6,
    *,
    require_atm_le_planet: bool = True,
    check_element_closure: bool = False,
    derived_elements: tuple[str, ...] = (),
    closure_rtol: float | None = None,
    closure_atol_kg: float = 1.0,
) -> None:
    """Runtime invariant: the per-species kg_atm sum matches M_vol_atm, no element
    holds more condensed mass than its total, and M_atm <= M_planet unless the
    caller disables that half.

    A condensate takes its mass from the element budget, so a condensed mass above
    the total means a solve wrote a non-solution, which a layer held by
    ``outgas.prevent_desaturation`` would then keep. That bound is checked on every
    row, with the tolerances of the per-element closure.

    Issue #677 invariant. M_atm sums atmospheric oxygen (over gas_list of
    *_kg_atm, including the O atoms in H2O / CO2 / SO2), and M_planet =
    M_int - M_dissolved_target + M_ele counts the same oxygen in M_ele, so
    whole-planet O accounting keeps the two sides symmetric and M_atm <=
    M_planet holds by construction (M_dissolved_target is part of M_int).
    This assertion catches any regression that re-introduces an asymmetry by
    dropping O from one side.

    Rock vapourisation (``outgas.vapourise``) moves vapourised rock mass into
    M_atm without debiting it from the interior, so M_planet does not track it
    and M_atm <= M_planet no longer holds.

    Parameters
    ----------
    hf_row : dict
        Helpfile row at the end of an iteration, after run_outgassing
        and update_planet_mass have written M_atm and M_planet.
    atol_frac : float
        Relative tolerance for invariants. Default 1e-6 admits
        accumulated float-rounding from the per-species sum but not
        any physically meaningful drift.
    require_atm_le_planet : bool
        Whether to enforce M_atm <= M_planet. Ignored when the row carries no
        vapour column: rock vapour is the only mass the relaxation excuses, so
        with M_vaps == 0 the invariant is enforced either way.
    check_element_closure : bool
        Whether to also require that each element's ``_kg_total`` equals the
        sum of its atmospheric, liquid and solid reservoirs. The main loop sets
        it when solid-phase trapping is on, which is the bookkeeping it
        guards; without trapping, desiccation empties the reservoirs and keeps
        the totals, so the closure does not hold and is not asked for.
    derived_elements : tuple of str
        Elements whose total is not the sum of their reservoirs (a total the
        chemistry derives, or the dummy oxygen), so the per-element reservoir
        closure does not apply to them. Supplied by
        ``outgas.trapping.derived_total_elements``.
    closure_rtol : float or None
        Relative tolerance for the per-element reservoir closure and the
        condensed-mass bound only. The
        atmospheric and liquid reservoirs come out of a nonlinear chemistry
        solve that converges to its own relative tolerance, while the total is
        carried forward from the escape chain, so the two can agree no more
        tightly than the solver does. The closure is therefore checked against
        ``max(atol_frac, closure_rtol)``; the main loop supplies
        ``config.outgas.solver_rtol``. ``atol_frac`` itself, and with it the
        atmosphere-mass and species-sum invariants, is unchanged. For oxygen the
        tolerance is relative to the total plus the O that the silicate melt gave
        up (``outgas.calliope.melt_oxygen``), the scale on which the solver balances O.
    closure_atol_kg : float
        Absolute tolerance of the per-element closure and the condensed-mass bound
        [kg]: a mismatch is
        refused once it exceeds both this and the relative tolerance times the
        total. It admits the trace melt mass the chemistry can leave of an
        element the run does not carry, a few hundredths of a kilogram, and
        nothing a bookkeeping error produces.

    Raises
    ------
    RuntimeError
        If the per-species kg_atm sum over vol_gas_list disagrees with
        M_vol_atm by more than ``atol_frac``, or if an element's condensed mass
        exceeds its total or is not finite. When ``require_atm_le_planet``,
        raises if M_atm relatively exceeds M_planet. When
        ``check_element_closure``, raises if an element's reservoirs do not sum
        to its total.
    """
    M_atm = float(hf_row.get('M_atm', 0.0))
    M_planet = float(hf_row.get('M_planet', 0.0))
    M_vol_atm = float(hf_row.get('M_vol_atm', 0.0))

    # A non-finite mass slips past every comparison below, because both
    # `nan <= 0.0` and `nan > nan` are False, so neither the short-circuit nor
    # the breach test fires and the row reports clean. Refuse it here instead of
    # returning a verdict on a row this cannot actually check.
    for name, value in (
        ('M_atm', M_atm),
        ('M_planet', M_planet),
        ('M_vol_atm', M_vol_atm),
    ):
        if not np.isfinite(value):
            raise RuntimeError(
                f'Mass conservation cannot be checked: {name}={value} is not '
                f'finite. An upstream step wrote a non-finite mass, so the '
                f'reservoir it came from needs checking before the run goes on.'
            )

    # Pre-IC short-circuit: M_planet == 0 means the structure solve has
    # not yet populated the hf_row. The invariants are not meaningful
    # before update_planet_mass has run, so we skip silently. The runtime
    # call site fires this AFTER update_planet_mass so M_planet > 0 in
    # normal operation; this branch only protects against direct invocation
    # in tests or in odd resume paths.
    if M_planet <= 0.0:
        return

    M_vaps = float(hf_row.get('M_vaps', 0.0))
    breached = M_atm > M_planet * (1.0 + atol_frac)

    # Invariant 1: atmosphere mass <= total planet mass.
    if require_atm_le_planet or M_vaps <= 0.0:
        if breached:
            raise RuntimeError(
                f'Mass conservation violation (issue #677 regression?): '
                f'M_atm={M_atm:.3e} kg exceeds M_planet={M_planet:.3e} kg '
                f'(relative excess {(M_atm / M_planet - 1) * 100:.3f}%). '
                f'Likely cause: an aggregation site re-introduced the '
                f'"if e == \'O\': continue" skip. Check update_planet_mass, '
                f'calc_target_elemental_inventories, and load_zalmoxis_configuration.'
            )
    else:
        # Vapourised rock can cause the atmosphere mass to exceed past
        # the planet mass, so an excess larger than M_vaps is not explained by
        # vapourisation and should raise a warning here.
        if M_atm - M_planet > M_vaps + M_planet * atol_frac:
            log.warning(
                'Atmosphere mass exceeds planet mass by %.3e kg, more than the '
                '%.3e kg of vapourised rock that accounts for the difference. '
                'The imbalance is larger than vapourisation explains.',
                M_atm - M_planet,
                M_vaps,
            )

    # Invariant 2: M_vol_atm stays in sync with the per-species kg_atm fields
    # it is summed from. This guards against a future reordering that mutates
    # a species kg_atm after M_vol_atm is computed without refreshing it.
    # The sum runs over vol_gas_list (gas_list minus the rock vapours), which
    # is the documented definition of M_vol_atm: volatiles and noble gases in
    # the atmosphere, rock vapour excluded. Summing over vol_list alone would
    # drop the noble gases and fire spuriously on any run that carries a
    # noble inventory; summing over the full gas_list would pull in the rock
    # vapour that M_vol_atm deliberately excludes.
    summed = sum(float(hf_row.get(s + '_kg_atm', 0.0)) for s in vol_gas_list)
    scale = max(M_vol_atm, summed)
    if scale > 0.0:
        rel = abs(summed - M_vol_atm) / scale
        if rel > atol_frac:
            raise RuntimeError(
                f'M_vol_atm bookkeeping inconsistency: M_vol_atm='
                f'{M_vol_atm:.3e} kg but sum_s(s_kg_atm)={summed:.3e} kg '
                f'(relative difference {rel * 100:.3f}%). One of the '
                f'gas-species kg_atm fields is stale or the M_vol_atm sum '
                f'loop is missing a species.'
            )

    # Invariant 3, on every row: no element holds more condensed mass than its
    # total. A non-finite condensed mass is refused; a non-finite total is the
    # closure's to judge.
    closure_tol = max(atol_frac, float(closure_rtol)) if closure_rtol else atol_frac
    for e in vol_element_list:
        condensed = float(hf_row.get(f'{e}_kg_condensed', 0.0))
        total = float(hf_row.get(f'{e}_kg_total', 0.0))
        if not np.isfinite(condensed):
            raise RuntimeError(
                f'Condensed mass of {e} cannot be checked: {e}_kg_condensed='
                f'{condensed} is not finite.'
            )
        if condensed > total + max(closure_atol_kg, closure_tol * abs(total)):
            raise RuntimeError(
                f'Condensed mass of {e} exceeds its total: {e}_kg_condensed='
                f'{condensed:.6e} kg but {e}_kg_total={total:.6e} kg. A condensate '
                f'takes its mass from the element budget, so the chemistry wrote a '
                f'non-solution or a held layer was credited twice.'
            )

    # Invariant 4, with trapping on: each element total equals the sum of its
    # reservoirs, so a debit without its credit fails here. Elements the run
    # never carried are skipped; the tolerance is set out in the docstring.
    if not check_element_closure:
        return
    for e in element_list:
        if e in derived_elements:
            # A total the chemistry recomputes is not a conserved budget.
            continue
        total = float(hf_row.get(f'{e}_kg_total', 0.0))
        if not np.isfinite(total) or total <= 0.0:
            continue
        parts = sum(
            float(hf_row.get(f'{e}_kg_{r}', 0.0))
            for r in ('atm', 'liquid', 'solid', 'condensed', 'sealed')
        )
        if not np.isfinite(parts):
            continue
        rel = abs(parts - total) / total
        scale = total + (melt_silicate_oxygen(hf_row) if e == 'O' else 0.0)
        if abs(parts - total) > max(closure_atol_kg, closure_tol * scale):
            raise RuntimeError(
                f'Per-element reservoir closure failed for {e}: '
                f'{e}_kg_total={total:.6e} kg but atm+liquid+solid+condensed+sealed='
                f'{parts:.6e} kg (relative difference {rel * 100:.4f}%). '
                f'atm={float(hf_row.get(f"{e}_kg_atm", 0.0)):.3e}, '
                f'liquid={float(hf_row.get(f"{e}_kg_liquid", 0.0)):.3e}, '
                f'solid={float(hf_row.get(f"{e}_kg_solid", 0.0)):.3e}, '
                f'condensed={float(hf_row.get(f"{e}_kg_condensed", 0.0)):.3e}, '
                f'sealed={float(hf_row.get(f"{e}_kg_sealed", 0.0)):.3e} kg. '
                f'A reservoir was debited without the matching credit.'
            )


def assert_surface_pressure_consistency(
    config: Config, hf_row: dict, atol_frac: float = 1e-6
) -> None:
    """Runtime invariant: P_surf == P_vol + P_vap, and P_vap == 0 when rock
    vapourisation is disabled.

    P_vol is the volatile-only surface pressure (CALLIOPE/atmodeller/dummy
    output) and P_vap is the rock-vapour contribution added by LavAtmos
    (`outgas.vapourise = True`). P_surf is the total the atmosphere modules
    use as their lower boundary condition, so the two partial pressures must
    always sum back to it.

    Parameters
    ----------
    hf_row : dict
        Helpfile row at the end of an outgassing call (run_outgassing,
        run_vapourisation, run_desiccated, or run_crystallized).
    atol_frac : float
        Relative tolerance against max(|P_surf|, |P_vol + P_vap|).

    Raises
    ------
    RuntimeError
        If P_vap is nonzero while `outgas.vapourise` is False, or if
        P_surf disagrees with P_vol + P_vap by more than `atol_frac`.
    """

    P_surf = float(hf_row.get('P_surf', 0.0))
    P_vol = float(hf_row.get('P_vol', 0.0))
    P_vap = float(hf_row.get('P_vap', 0.0))

    if not config.outgas.vapourise and P_vap != 0.0:
        raise RuntimeError(
            f'P_vap={P_vap:.3e} bar is nonzero but outgas.vapourise=False: '
            'rock-vapour pressure must stay at zero when vapourisation is '
            'disabled. Check that the code path that set P_vap is gated on '
            'config.outgas.vapourise.'
        )

    total = P_vol + P_vap
    scale = max(abs(P_surf), abs(total))
    if scale <= 0.0:
        # Pre-IC / no atmosphere yet: nothing meaningful to compare.
        return

    rel = abs(P_surf - total) / scale
    if rel > atol_frac:
        raise RuntimeError(
            f'Surface pressure inconsistency: P_surf={P_surf:.6e} bar but '
            f'P_vol+P_vap={total:.6e} bar (P_vol={P_vol:.6e}, '
            f'P_vap={P_vap:.6e}, relative difference {rel * 100:.3f}%). '
            'One of the outgassing code paths updated P_surf without '
            'keeping P_vol/P_vap in sync.'
        )


def assert_gravity_follows_mass(hf_row: dict, rtol: float = 1e-9) -> None:
    """Runtime invariant: the surface gravity column is G M_int / R_int^2.

    The atmosphere and outgassing modules read ``gravity`` [m s-2], so it must follow
    every change of ``M_int`` [kg] and ``R_int`` [m]. The check compares
    ``gravity * R_int^2`` with ``G * M_int`` and does not divide, so:

    - a row with ``M_int = R_int = 0`` passes for any finite gravity (the all-zero row
      before the initial condition);
    - a zero ``R_int`` with a non-zero ``M_int``, a NaN or infinite value in any of the
      three columns, a flipped sign of gravity or mass, and a zero gravity with a
      non-zero mass raise RuntimeError;
    - a negative ``R_int`` passes when ``gravity`` follows ``M_int / R_int^2``;
    - a missing column raises KeyError, and a value that ``float()`` rejects (None)
      raises TypeError or ValueError.

    Parameters
    ----------
    hf_row : dict
        Helpfile row with the columns ``gravity``, ``M_int`` and ``R_int``.
    rtol : float
        Largest accepted difference of the two sides, relative to the larger one.

    Raises
    ------
    RuntimeError
        If the two sides differ by more than ``rtol`` of the larger one, or a side is
        not finite.
    KeyError, TypeError, ValueError
        If a column is missing or does not convert to float.
    """
    lhs = float(hf_row['gravity']) * float(hf_row['R_int']) ** 2
    rhs = const_G * float(hf_row['M_int'])
    if not (math.isfinite(lhs) and math.isclose(lhs, rhs, rel_tol=rtol)):
        raise RuntimeError(
            f'gravity={hf_row["gravity"]!r} m s-2 is not G M_int / R_int^2 for '
            f'M_int={hf_row["M_int"]!r} kg, R_int={hf_row["R_int"]!r} m: a code path '
            'changed the interior mass or radius without update_gravity.'
        )


def PrintCurrentState(hf_row: dict):
    """
    Print the current state of the model to the logger
    """
    log.info('Runtime info...')
    log.info('    Wall time  = %s  ' % _get_current_time())
    log.info('    Model time = %.2e   yr' % float(hf_row['Time']))
    log.info('    T_surf     = %8.3f   K' % float(hf_row['T_surf']))
    log.info('    T_magma    = %8.3f   K' % float(hf_row['T_magma']))
    log.info('    P_surf     = %.2e   bar' % float(hf_row['P_surf']))

    # Rock vapour breaks the whole-planet mass balance by design, so a run
    # carrying a vapour column reports its budget alongside the totals every
    # iteration. This makes drift visible while the run is going rather than
    # at post-processing. Runs without rock vapour keep the shorter output.
    M_vaps = float(hf_row.get('M_vaps', 0.0))
    if M_vaps > 0.0:
        log.info('    P_vol      = %.2e   bar' % float(hf_row.get('P_vol', 0.0)))
        log.info('    P_vap      = %.2e   bar' % float(hf_row.get('P_vap', 0.0)))
        log.info('    M_atm      = %.2e   kg' % float(hf_row.get('M_atm', 0.0)))
        log.info('    M_vaps     = %.2e   kg' % M_vaps)

    log.info('    Phi_global = %.2e   ' % float(hf_row['Phi_global']))
    log.info('    F_atm      = %.2e   W m-2' % float(hf_row['F_atm']))
    log.info('    F_int      = %.2e   W m-2' % float(hf_row['F_int']))


def CreateLockFile(output_dir: str):
    """
    Create a lock file which, if removed, will signal for the simulation to stop.
    """
    keepalive_file = os.path.join(output_dir, LOCKFILE_NAME)
    safe_rm(keepalive_file)
    with open(keepalive_file, 'w') as fp:
        fp.write(
            'Removing this file will be interpreted by PROTEUS as a request to stop the simulation loop\n'
        )
    return keepalive_file


# Schema columns a resumed run may read as zero when its helpfile predates them.
# Other columns carry physical state, where zero is invalid; see ReadHelpfileFromCSV.
RESUMABLE_ZERO_FILL_KEYS = frozenset(
    {
        # zero is a row with the fluxes of its own solve
        'atm_fluxes_carried',
        # the gas mass of the shell: zero is no column yet, which reads as the factor 1
        'atm_extended',
        'atm_mass_factor',
        'atm_mass_factor_used',
        'atm_mass_passes',
        'atm_mass_unsettled',
        # zero is no column since the last converged solve that could not set the energy balance
        'atm_nonphysical_iters',
        'boundary_layer_conductivity',
        # zero is a row that no melt level of the lowest cell cut
        'cmb_cut_step_end',
        'dt_hysteresis_remaining',
        'escape_dt_limit',
        # zero is a held flux; the law 'follow' then starts with the slope of a black body
        'F_atm_slope',
        'F_atm_T_magma',
        # the escape dispatcher: zero is a row it did not set
        'esc_base_clamp_dex',
        'esc_efficiency',
        'esc_energy_ratio',
        'esc_f_ion_exo',
        'esc_flags',
        'esc_graphite_kg',
        'esc_kg_cumulative',
        'esc_kn_sonic',
        'esc_lambda',
        'esc_profile_source',
        'esc_rate_branch',
        'esc_regime',
        'esc_T_esc_neutral',
        'esc_T_esc_plasma',
        'esc_T_exo',
        'esc_T_wind',
        'f_remelt',
        # zero is a planet with volatiles, which the next step checks
        'desiccated',
        'gas_melt_exchange_ended',
        # outcomes of the solves: zero is no record
        'interior_converged',
        'outgas_converged',
        'struct_converged',
        # fO2 start mode: zero is no uncertainty computed
        'fO2_shift_uncertainty',
        # zero is a gas and a melt apart; each outgassing solve writes it
        'H2_miscible',
        # the escape-floor ledger: zero is no mass the floor removed
        'H_kg_floor_deleted',
        'O_kg_floor_deleted',
        'C_kg_floor_deleted',
        'N_kg_floor_deleted',
        'S_kg_floor_deleted',
        'esc_kg_floor_deleted',
        # the Aragog lid: zero is no lid, and the interior writes them at every step
        'lid_conductance',
        'lid_delta',
        'lid_delta_on',
        'lid_F_diff',
        'lid_F_open',
        'lid_F_resid',
        'lid_slope_guard',
        'lid_T_base',
        'lid_T_node',
        'lid_T_surface',
        'lid_weight',
        'lid_weight_max',
        'M_accreted_rock',
        'M_core_solve',
        'M_core_target',
        'M_desiccated',
        'M_dissolved_target',
        'M_int_struct',
        'M_volatile_change',
        'n_impacts_applied',
        # fO2 start mode: zero is no seed yet
        'O_kg_seed',
        'O_kg_seed_from_silicate',
        'T_O_seed',
        # O from the silicate: a run without these columns has the setting 'none', where they are 0
        'O_kg_from_silicate',
        'O_kg_from_silicate_trapped',
        'N_kg_nitride',
        'N_kg_nitride_trapped',
        'S_ppmw_melt',
        'S_ppmw_limit',
        'N_ppmw_melt',
        'N_ppmw_limit',
        'melt_overfull',
        # zero reads as no outgassing call: a row of an older run never blocks a buffer warning
        'outgas_called',
        # last stellar updates: zero, as in a run that predates them, makes the resume compute a new spectrum
        'star_inst_time',
        'star_spec_age',
        'star_spec_dist',
        'star_spec_temp',
        'star_spec_time',
        'step_dE_impact_J',
        # structure-solve flags: zero is no core temperature table, as in a run that predates it
        'struct_core_T_excess',
        'struct_core_T_used',
        # structure-trigger references: zero, as in a run that predates them, makes the resume start from its row
        'struct_ref_Phi',
        'struct_ref_T_magma',
        'struct_ref_time',
        'struct_ref_w_H2_liquid',
        'struct_ref_w_H2O_liquid',
        'T_magma_clipped',
        # Melt-redox offset: rewritten by update_melt_redox every step before the
        # outgassing reads it, so a stored value is never read back.
        'fO2_shift_IW_mantle',
    }
)

# Escape diagnostics that use -1 for "not evaluated". A run starts with them at -1, and a
# resumed run whose helpfile predates them reads them as -1. Must match the keys that
# escape.dispatcher._no_escape sets to -1.
ESCAPE_NOT_EVALUATED_KEYS = frozenset(
    {
        'esc_efficiency',
        'esc_f_ion_exo',
        'esc_kn_sonic',
        'esc_lambda',
        'esc_T_esc_neutral',
        'esc_T_esc_plasma',
        'esc_T_exo',
        'esc_T_wind',
    }
)


def GetHelpfileKeys():
    """

    Variables to be held in the helpfile.

    All dimensional quantites should be stored in SI units, except those noted below.
    * Pressure is in units of [bar].
    * Time is in units of [years].

    """

    # fmt: off
    # Basic keys
    keys = [
        # Model tracking
        'Time',  # [yr]
        'dt_hysteresis_remaining',  # accepted speed-up requests still limited by hysteresis_sfinc after this step [1]
        'cmb_cut_step_end',  # end time of the step that a melt level of the lowest mantle cell cut at this row, the time the next step aims at; 0 on a row at the end of a full step [yr]
        'escape_dt_limit',  # upper limit on the next step from escape before the timestep floor, zero after a step without a loss [yr]

        # Orbital and spin parameters of planet
        'semimajorax',      # semi-major axis [m]
        'sma_dot_planet',   # semi-major axis derivative [m s-1]
        'separation',       # time-averaged separation [m]
        'perihelion',       # lowest point in orbit [m]
        'orbital_period',   # orbital duration [s]
        'eccentricity',     # orbital eccentricity [1]
        'ecc_dot_planet',   # eccentricity derivative [1 s-1]
        'dEdt_orb',         # orbital energy rate of a prescribed track [W]
        'plan_star_am',     # angular momentum of star+planet [kg m2 s-1]
        'axial_period',     # day length of planet around its axis [s]

        'Imk2',             # Imaginary part of k2 Love Number [1]

        'longitude',        # column longitude relative to substellar point [deg]
        'latitude',         # column latitude relative to substellar point [deg]

        # Satellite system
        'semimajorax_sat',  # semi-major axis [m]
        'sma_dot_sat',      # semi-major axis derivative [m s-1]
        'separation_sat',   # time-averaged separation [m]
        'perigee',          # lowest point in orbit [m]
        'orbital_period_sat', # orbital duration [s]
        'eccentricity_sat', # orbital eccentricity of satellite [1]
        'ecc_dot_sat',      # eccentricity derivative [1 s-1]
        'plan_sat_am',      # angular momentum of satellite+planet [kg m2 s-1]
        'axial_period_sat', # day length of satellite around its axis [s]

        'R_sat',            # radius of satellite [m]
        'M_sat',            # mass of satellite [kg]
        'C_sat',            # principal moment of inertia of satellite [kg m2]

        'evection_angle',   # evection angle [rad]
        'evection_dt_cap_yr', # next macro-step dt cap, rate + growth limiter folded in [yr]

        # Planet structure
        'R_int',            # interior radius [m]
        'M_int',            # interior mass [kg]
        'M_planet',         # total planet wet+dry mass [kg]
        'M_vaps',           # vapourised rock mass, including the vapourised oxygen [kg]
        'R_core',           # core radius [m]
        'C_int',            # principal moment of inertia of planet [kg m2]
        'R_solvus',         # solvus radius for global_miscibility mode [m]
        'P_solvus',         # solvus pressure for global_miscibility mode [Pa]
        'T_solvus',         # solvus temperature for global_miscibility mode [K]
        'P_center',         # central pressure from Zalmoxis structure [Pa]; 0 for SPIDER, which models the mantle only
        'P_cmb',            # core-mantle boundary pressure, from Zalmoxis structure or SPIDER's basic-node pressure profile [Pa]
        'core_density',     # core density from structure solver [kg m-3]
        'core_heatcap',     # core heat capacity [J kg-1 K-1]
        'X_H2_int',         # H2 mass fraction in interior (sub-Neptune mode) [1]
        'struct_mass_desync_frac',  # |trapezoid - ODE accumulator| / accumulator structure mass self-consistency [1]
        'struct_core_T_used',       # 1 when the last Zalmoxis solve set its core temperature from the core temperature table, else 0 [1]
        'struct_core_T_excess',     # largest distance of a core node of that solve beyond the core temperature table, as a fraction of its pressure range [1]
        'struct_ref_time',          # time of the last structure update, the reference of the structure triggers; before the first, the time of the initial condition [yr]
        'struct_ref_T_magma',       # T_magma at the last structure update, the reference of the dT/T trigger; before the first, T_magma after the initial condition [K]
        'struct_ref_Phi',           # Phi_global at the last structure update, the reference of the dPhi trigger; before the first, Phi_global after the initial condition [1]
        'struct_ref_w_H2O_liquid',  # dissolved H2O mass fraction of the mantle at the last structure update, the reference of the composition trigger [1]
        'struct_ref_w_H2_liquid',   # dissolved H2 mass fraction of the mantle at the last structure update, the reference of the composition trigger [1]

        # Temperatures
        'T_surf',           # global surface temperature [K]
        'T_magma',          # global outgassing temperature [K]
        'lid_weight',       # weight of the Aragog sub-grid lid [1]
        'lid_conductance',  # conductance of the Aragog sub-grid lid [W m-2 K-1]
        'lid_delta',        # thickness of the Aragog sub-grid lid; 0 without the lid, read with lid_weight [m]
        'lid_delta_on',     # onset thickness of the Aragog sub-grid lid; 0 without the lid [m]
        'lid_T_surface',    # surface temperature of the Aragog sub-grid lid [K]
        'lid_T_base',       # base temperature of the Aragog sub-grid lid [K]
        'lid_T_node',       # top basic node of the Aragog mesh [K]
        'lid_F_open',       # start flux of the open part 1 - w, per open area [W m-2]
        'lid_F_resid',      # residual F_atm - B of the atmosphere solve against the skin balance B of the call, per total area; 0 without a lid; a call with a size above 1 W m-2 or not finite logs a warning [W m-2]
        'lid_F_diff',       # F_int of the step minus the F_atm it started from; 0 in grey_body mode and with surface_flux_law = 'follow' [W m-2]
        'lid_weight_max',   # largest weight of the Aragog sub-grid lid over the accepted states of the step [1]
        'lid_slope_guard',  # slope guard of the lid slope (cap and open part) in the step that ends at this row: 0 none, 2 slope cut at the grey secant of the 2 rows, 3 a live lid took the newest usable earlier secant, 4 a live lid took the grey tangent (no usable secant in the run), 5 as 3 with that secant cut at the grey tangent; a cap re-solve records the code of its own secant [1]
        'T_magma_clipped',  # 1 where the step clipped a rise of T_magma, else 0 [1]
        'T_cmb',           # core temperature: the bottom mantle cell, or the core state with core_bc = core_module or bower2018 [K]
        'T_cmb_node',      # mantle temperature at the core-mantle boundary basic node; with core_bc = core_module the temperature of the bottom-cell entropy at the pressure of that node in the interior step: P_cmb of the structure at the start of the step, moved by the gas since its solve with interior_struct.zalmoxis.gas_pressure = follow; on the row of a giant impact, P_cmb of the grown structure. The CMB contrast is T_cmb - T_cmb_node, or core_T_top - T_cmb_node with stratification or a solid iron layer [K]
        'T_cmb_liquidus',   # liquidus temperature at the pressure of the core-mantle boundary; Aragog only, 0 otherwise [K]
        'T_cmb_solidus',    # solidus temperature at the pressure of the core-mantle boundary; Aragog only, 0 otherwise [K]
        'T_eqm',            # grey radiative equilibrium temperature [K]
        'T_skin',           # grey radiative skin temperature [K]
        'T_surface_initial',  # self-consistent T_surf from accretion mode [K]
        'T_surf_accr',      # surface temperature from accretion energy balance [K]
        'DeltaT_accretion',  # accretion-energy DeltaT contribution [K]
        'DeltaT_adiabat',   # adiabatic DeltaT contribution [K]
        'DeltaT_differentiation',  # core-mantle differentiation DeltaT contribution [K]
        'U_grav_diff',      # gravitational binding energy (differentiated) [J]
        'U_grav_undiff',    # gravitational binding energy (undifferentiated) [J]

        # Planet energy fluxes
        'F_int',            # flux from top of interior, the mean over the step with surface_flux_law = 'follow' [W m-2]
        'F_atm',            # flux from top of atmosphere [W m-2]
        'F_atm_slope',      # change of F_atm per kelvin of T_magma, for surface_flux_law = 'follow'; 0 with the held flux [W m-2 K-1]
        'F_atm_T_magma',    # T_magma of the atmosphere solve that gave F_atm and F_atm_slope; 0 with the held flux [K]
        'F_net',            # flux difference F_int-F_atm; with surface_flux_law = 'follow' F_int is a step mean, so this also holds the change of the flux inside the step [W m-2]
        'F_olr',            # outgoing longwave radiation [W m-2]
        'F_sct',            # outgoing shortwave radiation [W m-2]
        'F_ins',            # incoming instellation flux [W m-2]
        'F_xuv',            # incoming XUV radiation flux [W m-2]
        'bol_scale',        # bolometric scaling factor [1]
        'tau_atm_TOA',      # optical depth at TOA, at ref wavelength [1]
        'tau_atm_surface',  # optical depth at surface, at ref wavelength [1]
        'atm_Ra_max',      # maximum Rayleigh number across levels [1]
        'atm_t_conv_over_t_rad',  # convective vs radiative timescale ratio [1]
        'interior_converged',  # interior solve outcome: +1 solved, -1 failed: the old state is kept (a skipped step) or, in the boundary interior, the step ends early, 0 no record [1]
        'struct_converged',  # outcome of the structure updates: +1 solved, -1 or -2 for 1 or 2 failures with the old structure kept, 0 no update, a rejected radius increase or no record [1]
        'atm_converged',    # atmosphere solve outcome: +1 converged, -1 rejected or unusable column, 0 no solve [1]
        'atm_levels_stale',  # consecutive iterations without a converged solve of this run [1]
        'atm_nonphysical_iters',  # columns that could not set the energy balance since the last converged solve [1]
        'atm_fluxes_carried',  # 1 when F_atm, F_olr, F_sct and the albedo come from the last converged solve [1]
        'F_tidal',          # tidal power per unit area at the top of the mantle [W m-2]
        'F_radio',          # radiogenic power per unit area at the top of the mantle [W m-2]
        'F_cmb',             # heat flux at the CMB (signed, +out-of-core) [W m-2]

        # Planet interior properties
        'gravity',          # surface gravity [m s-2]
        'Phi_global',       # mantle melt mass-fraction [1]
        'Phi_global_vol',   # mantle melt volume-fraction [1]
        'RF_depth',         # depth of rheological front [1]
        'phi_cmb',          # melt mass fraction of the lowest mantle cell; Aragog only, 0 otherwise [1]
        'cmb_bed_thickness',  # thickness of the layer above the core in which every cell holds less melt than interior_energetics.rfront_loc; Aragog only, 0 otherwise [m]
        'M_core',           # dry mass of core; with Zalmoxis the core mass of the solve, the mass inside R_core [kg]
        'M_mantle',         # mass of mantle, with the dissolved volatiles where the structure includes them (dry_mantle = false) [kg]
        'M_core_target',    # core mass target of the Zalmoxis structure; 0 with another structure module [kg]
        'M_core_solve',     # core mass of the last accepted Zalmoxis solve, equal to M_core; 0 with another structure module [kg]
        'M_int_struct',     # interior mass of the last secant or post-init impact solve of the dummy structure; 0 with another structure module [kg]
        'M_dissolved_target',  # dissolved volatile and noble-gas element mass less O_kg_from_silicate inside the target of the last accepted Zalmoxis solve (0 with zalmoxis.dry_mantle = true or another structure module) [kg]
        'M_mantle_solid',   # dry mass of solid-phase mantle [kg]
        'M_mantle_liquid',  # dry mass of liquid-phase mantle [kg]
        'T_pot',            # characteristic mantle potential temperature [K]
        'boundary_layer_thickness',  # conductive skin thickness given to the atmosphere, written by the skin step over any interior value; 0 for a fixed surface under 'saturation' [m]
        'boundary_layer_conductivity',  # conductive skin conductivity given to the atmosphere, 0 for a fixed surface under 'saturation' [W m-1 K-1]

        # Core evolution diagnostic keys for core_module mode
        'core_r_icb',           # inner-core boundary radius; computed only with core_bc = core_module, 0 otherwise [m]
        'core_C_eff',           # core effective heat capacity incl. nucleation terms with core_bc = core_module, core_heatcap * tfac_core_avg * M_core of the solver with core_bc = energy_balance, 0 otherwise [J K-1]
        'core_dynamo_margin',   # entropy margin for dynamo action; computed only with core_bc = core_module, 0 otherwise [W K-1]
        'core_B_rms',           # rms field (CHR09; superadiabatic reference flux, 0 when subadiabatic); computed only with core_bc = core_module, 0 otherwise [T]
        'core_regime',          # crystallisation code: 0 fully liquid, 1 freezing from the centre outwards, 4 fully frozen; 2 (from the top) and 3 (snow) do not appear, Aragog ends the run at such a state; computed only with core_bc = core_module, 0 otherwise [1]
        'core_strat_depth',     # thermally stratified layer depth below the CMB; computed only with core_bc = core_module, 0 otherwise [m]
        'core_T_top',           # temperature at the top of the core, the top shell cell with stratification, the iron surface above a solid layer (solid_creep), else T_cmb; computed only with core_bc = core_module, 0 otherwise [K]

        # Energy-conservation columns: cumulative integrals of entropy-transported
        # heat against boundary-flux and source predictions with the cell masses of the solver mesh.
        # Booked impact heat is symmetric on both sides, not closed by residual.
        'E_th_mantle',      # thermal-energy proxy [J] (do not use for conservation)
        'E_state_J',         # mantle enthalpy, the sum of cell mass times specific enthalpy, without the colder crust of a live lid [J] (diagnostic only)
        'E_state_cons_J',    # equal to E_state_J [J] (diagnostic only)
        'Q_radio_W',         # instantaneous radiogenic power summed over heated cells [W]
        'Q_tidal_W',         # instantaneous tidal power summed over heated cells [W]
        'step_dE_F_int_J',   # per-call ∫ -F_int*A_int dt [J]
        'step_dE_F_cmb_J',   # per-call ∫ +F_cmb*A_cmb dt [J]
        'step_dE_Q_radio_J', # per-call ∫ +Q_radio dt [J] (predicted side)
        'step_dE_Q_tidal_J', # per-call ∫ +Q_tidal dt [J] (predicted side)
        'step_dE_Q_radio_cons_J',  # equal to step_dE_Q_radio_J [J] (diagnostic)
        'step_dE_Q_tidal_cons_J',  # equal to step_dE_Q_tidal_J [J] (diagnostic)
        'step_solver_residual_J',  # per-call entropy-ODE LHS-RHS [J]
        'step_dE_compression_J',  # mantle enthalpy change [J] at fixed entropy from a structure solve or, with gas_pressure = 'follow', a change in gas pressure (diagnostic). A skipped interior step records zero with no later entry for that change, and a restart without replay can omit the enthalpy of a pending structure or gas pressure change.
        'step_dE_state_heat_J',  # per-call entropy-transported heat content change [J]
        'step_dE_impact_J',  # giant-impact re-melt heat injection [J] (both residual sides)
        'step_dE_impact_core_J',  # giant-impact core heat on the first kept row after the impact: with core_bc = core_module the T_core lift under the refitted profile; with core_bc = energy_balance the change of core_C_eff * T_cmb_node from the end of the landing step to the start of the next call, the structure update of that call included; 0 otherwise [J]
        'step_dE_impact_core_refit_J',  # giant-impact core refit content change at the pre-impact T_core (the added iron's heat from the profile reference), on the first kept row after the impact; computed only with core_bc = core_module, 0 otherwise [J]
        'step_dE_struct_core_J',  # change of the core heat content across the structure updates since the last kept interior call, positive when the heat content rises; with core_bc = core_module the core keeps its mass and total entropy, and as the rule keeps entropy and the heat content is an energy, with an inner core the term also holds the latent and gravitational energy of the mass that freezes or melts at the update, which the rule does not put into the core, and the change of the reference from which each budget counts that energy; with core_bc = energy_balance the change of core_C_eff * T_cmb_node, except at the update after an impact (step_dE_impact_core_J); 0 otherwise [J]
        'E_state_heat_cons_J',  # cumulative sum of step_dE_state_heat_J across rows [J]
        'dE_predicted_cons_J',  # cumulative sum of boundary fluxes + step_dE_Q_*_J [J]
        'E_residual_cons_J',    # E_state_heat_cons_J - dE_predicted_cons_J [J]
        'E_residual_cons_frac', # E_residual_cons_J / max(|E_state_heat_cons_J|, 1 J) [1]
        'solver_residual_J',    # cumulative entropy-ODE LHS-RHS residual [J]
        'step_dE_core_J',       # core heat change over the call net of its internal source, plus the jump of the heat content since the last kept call; computed only with core_bc = core_module or energy_balance, 0 otherwise [J]
        'E_core_residual_J',    # cumulative core ledger: sum(step_dE_core_J + step_dE_F_cmb_J - step_dE_impact_core_J - step_dE_impact_core_refit_J - step_dE_struct_core_J); computed only with core_bc = core_module or energy_balance, 0 otherwise [J]
        'E_core_residual_frac', # E_core_residual_J / max(sum(|step_dE_F_cmb_J| + |the 3 booked terms|), 1 J); a booked term equals the jump it explains by construction, so the fraction checks the bookkeeping of those terms and the solver's core heat against its CMB flux; computed only with core_bc = core_module or energy_balance, 0 otherwise [1]
        'Cp_eff',           # mean specific heat (Aragog divides the sum of cell heat capacities by the sum of cell masses. The direct JAX runner uses the same mass sum with a lower limit of 1 kg.) [J kg-1 K-1]

        # Host star properties
        'M_star',           # mass of star [kg]
        'R_star',           # photospheric radius [m]
        'age_star',         # age relative to deuterium fusion 'stellar birthline' [yr]
        'T_star',           # photospheric temperature [K]
        'star_inst_time',   # time of the last update of the stellar radius, temperature and fluxes [yr]
        'star_spec_time',   # time of the last update of the stellar spectrum [yr]
        'star_spec_age',    # star age of that spectrum [yr]
        'star_spec_dist',   # flux-weighted star-planet distance that spectrum is scaled to; 0 before the first [m]
        'star_spec_temp',   # photospheric temperature of the star at that spectrum; 0 before the first [K]

        # Planet observational properties
        'p_obs',            # transit pressure level [bar]
        'R_obs',            # transit radius [m]
        'T_obs',            # transit temperature [K]
        'g_obs',            # transit gravity [m s-2]
        'rho_obs',          # transit bulk density [kg m-3]
        'transit_depth',    # primary transit light curve depth [1]
        'eclipse_depth',    # secondary eclipse light curve depth [1]
        'albedo_pl',        # INPUT bond albedo from config: constant value (0 to 1) [1]
        'bond_albedo',      # OUTPUT calculated bond albedo from radtrans: SW_UP/SW_DN, zero if no scattering [1]

        # Atmospheric composition from outgassing
        'M_ele',            # mass of the volatile and noble elements less the O from the silicate, so it can be below 0; rock vapour excluded [kg]
        'M_atm',            # total mass of atmosphere [kg]
        'P_surf',           # total surface pressure [bar]
        'P_vap',            # rock vapour surface pressure [bar]
        'P_vol',            # volatiles surface pressure [bar]
        'atm_kg_per_mol',   # outgassed atmosphere MMW [kg mol-1]
        'atm_extended',     # 1 when the gas mass of the last usable AGNI column depends on where it ends, here or at the pressures without this flag [1]
        'atm_mass_factor',  # gas mass of the last usable AGNI column over the flat mass 4 pi R_int^2 P_surf/gravity, P_surf in Pa; 0 while no AGNI column has converged [1]
        'atm_mass_factor_used',  # factor c between gas mass and pressure in this row, M_atm = 4 pi R_int^2 c P_surf/gravity; 1 for a flat layer [1]
        'atm_mass_passes',  # repeats of the outgassing and the AGNI column in this row that converged [1]
        'atm_mass_unsettled',  # 1 when the gas mass of this row is more than 0.5 % off the shell that its column needs [1]
        'M_vol_atm',        # atmospheric mass of volatiles and noble gases; rock vapour excluded [kg]

        # IW offset (from CALLIOPE's Hirschmann 2021 IW; atmodeller user_constant below 1000 K
        # differs from the input) and O residual. Rock-vapour columns: LavAtmos, IW of
        # outgas.lavatmos.fO2_buffer_model (O'Neill & Eggins 2002); 0 without vapourisation.
        'fO2_shift_IW_derived',  # offset of the fO2 from the CALLIOPE IW buffer [dex]
        'fO2_shift_uncertainty',  # derived IW offset change inside the solver tolerance, 0 if not computed [dex]
        'fO2_vapourise_derived',         # rock-vapour fO2 [log10 bar]
        'fO2_vapourise_shift_IW_derived',  # rock-vapour IW offset [dex]
        'O_kg_seed',             # O of the volatiles at the start offset, fO2 start mode [kg]
        'O_kg_seed_from_silicate',  # O that dissolved S and nitride N set free from the silicate at the start offset, fO2 start mode [kg]
        'O_res',                 # O mass-balance residual [kg]

        # O that dissolved sulfide and nitride replace in the silicate melt, and the S and N of the
        # melt against their limits (outgas.calliope.melt_oxygen); 0 with another outgassing module.
        # A closed planet conserves O_kg_total - O_kg_from_silicate.
        'O_kg_from_silicate',    # O that the S and nitride N of the melt and the trapped melt set free from the silicate; above O_kg_total where the budget is below 0 [kg]
        'O_kg_from_silicate_trapped',  # part of O_kg_from_silicate that belongs to the trapped S and nitride N [kg]
        'N_kg_nitride',          # N of the melt that is nitride [kg]
        'N_kg_nitride_trapped',  # N of the trapped N2 that is nitride [kg]
        'S_ppmw_melt',           # S of the melt at the last CALLIOPE solve [ppmw]
        'S_ppmw_limit',          # S at which that melt would form a separate sulfide [ppmw]
        'N_ppmw_melt',           # N of the melt at the last CALLIOPE solve [ppmw]
        'N_ppmw_limit',          # highest measured N of a melt at nitride saturation [ppmw]
        'gas_melt_exchange_ended',  # 1 after the last ocean melt froze without a gas solution, until a layer step writes an ocean or an impact melts rock or changes the volatiles; the gas then exchanges no mass with the mantle [1]
        'melt_overfull',         # 1 if the S or the N of the melt is above its limit, else 0 [1]

        'H2_miscible',           # 1 if the CALLIOPE solve of this row dissolves H2 with 'basalt_gilmore26' and finds that H2 and melt mix in any proportion, so the gas-melt split is a convention; else 0, also without a solve. The rule leaves out rock vapour and reads the higher of T_magma and outgas.T_floor [1]
        'O_vapourised_kg',         # oxygen released by rock vapourisation (LavAtmos) [kg]
        'T_O_seed',              # temperature of the O seed, fO2 start mode; 0 before it [K]

        # Columns of the melt Fe3+/Fe2+ redox tracker, 0 unless fO2_source is
        # from_mantle_redox; a_fe_max_cell_mantle is -1 when no cell was tested.
        'a_fe_max_mantle',  # Fe-metal activity of the tested cell (base or largest) [1]
        'a_fe_max_cell_mantle',  # index of the tested cell (-1: none tested) [1]
        'fO2_shift_IW_mantle',  # tracked-melt-redox surface Delta-IW [dex]
        'fe_metal_kg_mantle',  # cumulative Fe metal formed in the mantle [kg]
        'ferric_frac_mantle',  # global melt Fe3+/FeT from the tracker [1]
        'n_fe_metal_mantle',  # cumulative Fe metal formed in the mantle [mol]
        'n_fe_metal_step_mantle',  # Fe metal formed on this step [mol]
        'tau_metal_mantle',  # convective delivery time to the metal cell (-1: not evaluated) [yr]

        # Desiccation escape-balance baseline (M_vol_initial) and cumulative
        # loss ledger (esc_kg_cumulative) across escape and impact stripping.
        'M_vol_initial',    # bulk volatile inventory baseline [kg]
        'esc_kg_cumulative', # cumulative mass lost to space by escape and impact stripping, floor-deleted mass excluded [kg]
        'M_desiccated',     # element mass removed at desiccation without escape [kg]
        'H_kg_floor_deleted',  # cumulative H the escape floor removed beyond escape [kg]
        'O_kg_floor_deleted',  # cumulative O the escape floor removed beyond escape; 0 where CALLIOPE or atmodeller derive the O total from the fO2 (fO2_source 'user_constant' or 'from_mantle_redox'), with the dummy outgassing, with atmodeller under 'from_O_budget' while H, C, N or S is above the mass threshold in the mass the next solve sees, and with CALLIOPE while the melt holds sulfide and nitride whose O from the silicate is above the threshold [kg]
        'C_kg_floor_deleted',  # cumulative C the escape floor removed beyond escape [kg]
        'N_kg_floor_deleted',  # cumulative N the escape floor removed beyond escape [kg]
        'S_kg_floor_deleted',  # cumulative S the escape floor removed beyond escape [kg]
        'esc_kg_floor_deleted',  # cumulative mass the escape floor removed beyond escape, every element; O counts except where CALLIOPE or atmodeller derive the O total from the fO2 (fO2_source 'user_constant' or 'from_mantle_redox') [kg]

        # Loss the bulk rate asked for on this step, as a fraction of the
        # reservoir escape draws from. Values above the per-step cap mark a
        # step whose loss was limited, so a limited trajectory stays
        # distinguishable from one that ran down on its own.
        'esc_clamp_frac',   # requested per-step loss / escapable reservoir [1]
        'esc_step_kg',      # mass escape took on this step, after the cap, floor-deleted mass excluded [kg]

        # Solid-phase volatile trapping
        'trap_dM_RM',       # mantle mass crystallised this step, negative when it remelted [kg]
        'trap_F_tl',        # melt mass fraction the mantle that solidified this step keeps [1]
        'trap_kg_step',     # net volatile mass moved from the melt into the solid this step, negative when trapping returned more than it took [kg]
        'trap_kg_cumulative',  # net volatile mass trapped since the run began [kg]
        'trap_branch',      # diagnostic regime code: 0 no front and no node drained (a freezing step still traps by crystal partitioning), 1 Darcy, 2 matrix, 3 no-drainage bound, 6 no interior profiles, 7 return by remelting [1]
        'trap_tau_D',       # percolation time at the top of the freezing front, the thickest mush layer in the layer scheme [yr]
        'trap_tau_s',       # matrix deformation time of the freezing front, the thickest mush layer in the layer scheme [yr]
        'trap_t_res',       # residence time in the mush of the melt that reached the porosity floor [yr]
        'trap_n_front',     # nodes of the freezing front, the thickest mush layer in the layer scheme [1]
        'trap_L_front',     # thickness of the freezing front, the thickest mush layer in the layer scheme [m]
        'trap_v_front',     # front speed from the mass crystallised, at the base of the front or of the thickest mush layer [m s-1]
        'trap_front_courant',  # front advance over one step, in front thicknesses [1]
        'trap_w_matrix_over_vf',  # matrix speed at the top of the front over the front speed, 0 in the layer scheme [1]
        'trap_n_exited',    # mush nodes that reached the porosity floor this step, layer scheme [1]
        'trap_frac_bound',  # mass share of those nodes that reached it on the no-drainage bound, including nodes that drained before they were sealed [1]
        'trap_n_substeps',  # drainage attempts this step, including rejected sub-steps [1]
        'trap_n_mush',      # mush nodes of the whole mesh, layer scheme; 0 in the front scheme [1]
        'trap_kg_returned',  # volatile mass trapping returned to the melt this step, by remelting, drainage or mixing [kg]
        'trap_Phi_ocean',   # melt of the liquid nodes over the mantle mass, the melt the chemistry dissolves into in the layer scheme; 0 when no layer step set it [1]

        # Giant-impact accretion ledger: cumulative rock mass added to interior
        # mass anchor to enable reconstruction on resume.
        'M_accreted_rock',  # cumulative rock mass added by giant impacts [kg]
        'n_impacts_applied',  # count of giant impacts applied [1]
        'f_remelt',  # largest melt mass fraction a giant impact re-melted on this row, 0 without one [1]

        # Element mass the whole-planet target adds to mass_tot (Zalmoxis and dummy structures).
        'M_volatile_change',  # cumulative element mass added to the Zalmoxis or dummy target: delivered (rock O and init-stage impacts excluded) minus stripped minus escaped (rock vapour and sub-threshold zeroing included) minus removed at desiccation [kg]
    ]

    # Condensates from atmodeller; zero when a condensate was not solved for
    for c in condensate_density.keys():
        keys.append(c + '_cd_activity')  # activity of the condensate in the solved inventory; 1 = saturated, and below 1 beside a layer held by prevent_desaturation [1]
        keys.append(c + '_cd_kg')        # condensed mass [kg]

    # Share of the solid-mantle reservoir that trapping owns. CALLIOPE and
    # atmodeller write no solid mass of their own; atmodeller's condensates go to
    # `_kg_condensed`.
    for s in vol_list:
        keys.append(s + '_kg_trapped')  # mass trapped in the solid mantle [kg]
    for e in vol_element_list:
        keys.append(e + '_kg_trapped')  # mass trapped in the solid mantle [kg]
    for s in noble_gases:
        keys.append(s + '_kg_trapped')  # mass trapped in the solid mantle [kg]

    # gases from outgassing
    for s in gas_list:
        keys.append(s + '_mol_atm')     # number outgassed to atmosphere [mol]
        keys.append(s + '_mol_solid')   # number in solid mantle [mol]
        keys.append(s + '_mol_liquid')  # number in liquid mantle [mol]
        keys.append(s + '_mol_total')   # number in whole planet [mol]
        keys.append(s + '_kg_atm')      # mass outgassed to atmosphere [kg]
        keys.append(s + '_kg_solid')    # mass in solid mantle [kg]
        keys.append(s + '_kg_liquid')   # mass in liquid mantle [kg]
        keys.append(s + '_kg_total')    # mass in whole planet [kg]
        keys.append(s + '_vmr')         # outgassed volume mixing ratio [1]
        keys.append(s + '_bar')         # partial surface pressure [bar]
        keys.append(s + '_vmr_xuv')     # volume mixing ratio at XUV level [1]

    # quantities for each element. Some elements are also gas species in
    # their own right (all noble gases, plus rock-forming elements)
    for e in element_list:
        if e in gas_list:
            continue
        keys.append(e + '_kg_atm')      # mass outgassed to atmosphere [kg]
        keys.append(e + '_kg_solid')    # mass in solid mantle [kg]
        keys.append(e + '_kg_liquid')   # mass in liquid mantle [kg]
        keys.append(e + '_kg_total')    # mass in whole planet [kg]

    # Element mass held in outgassing condensates (e.g. graphite), apart from the mantle
    for e in vol_element_list:
        keys.append(e + '_kg_condensed')  # mass in condensed phases at the surface [kg]

    # Outgassing call of the step
    keys.append('desiccated')  # 1 if the planet was desiccated in the step, else 0; a resumed run starts from it [1]
    keys.append('outgas_called')  # 1 if an outgassing solve ran in the step, else 0 [1]
    keys.append('outgas_converged')  # outgassing outcome: +1 solved, -1 fallback accepted, 0 no solve or no record [1]

    # Lid seal: melt inventory held under a closed crust, and its leak
    keys.append('seal_active')       # whether the lid seal holds the melt inventory [1]
    keys.append('seal_path')         # crust a closed seal reads: 0 open, 1 mesh crust, 2 sub-grid lid [1]
    keys.append('seal_t_close')      # time the seal last closed [yr]
    keys.append('seal_Tmagma_close')  # T_magma of the closing chemistry solve [K]
    keys.append('seal_phi_close')  # global melt fraction of the closing step [1]
    keys.append('seal_xtal_kg')  # crystals formed since closure, under front trapping [kg]
    keys.append('seal_tl_kg')    # melt trapped in those crystals [kg]
    keys.append('seal_delta')        # crust thickness the seal reads [m]
    keys.append('seal_phi_top')      # melt fraction of the top mesh cell [1]
    keys.append('seal_crust_rate')   # melt mass reaching the crust over the step [kg yr-1]
    keys.append('seal_volc_capped')  # whether crust_rate dt was cut to the melt mass [1]
    keys.append('seal_open_kg')      # sealed mass returned to the melt on an opening step [kg]
    keys.append('seal_leak_kg_cum')  # mass leaked to the atmosphere since the run began [kg]
    for s in vol_list:
        keys.append(s + '_kg_sealed')   # mass held under the closed crust [kg]
        keys.append(s + '_mol_sealed')  # number held under the closed crust [mol]
    for s in noble_gases:
        keys.append(s + '_kg_sealed')   # mass held under the closed crust [kg]
        keys.append(s + '_mol_sealed')  # number held under the closed crust [mol]
    for s in soluble_gases:
        keys.append(s + '_kg_eq')  # dissolved equilibrium of the sealed reservoir [kg]
    for e in vol_element_list:
        keys.append(e + '_kg_sealed')     # mass held under the closed crust [kg]
        keys.append(e + '_kg_leak_tau')   # sealed mass leaked by relaxation over the step [kg]
        keys.append(e + '_kg_leak_volc')  # sealed mass leaked by volcanism over the step [kg]
    for s in noble_gases:
        keys.append(s + '_kg_leak_tau')   # sealed mass leaked by relaxation over the step [kg]
        keys.append(s + '_kg_leak_volc')  # sealed mass leaked by volcanism over the step [kg]

    # element mass ratios in atmosphere
    for e1 in element_list:
        for e2 in element_list:
            # do not add reversed ratios
            if (e1 == e2) or (f'{e1}/{e2}_atm' in keys):
                continue
            # add ratio of e2 to e1 (e.g. C/O, but not O/C)
            keys.append(f'{e2}/{e1}_atm')

    # Atmospheric escape
    keys.append('p_xuv')                # pressure of XUV absorption [bar]
    keys.append('R_xuv')                # radius of XUV absorption [m]
    keys.append('T_xuv')                # temperature at R_xuv [K]
    keys.append('g_xuv')                # gravity at R_xuv [m s-2]
    keys.append('cs_xuv')               # sound speed, at R_xuv [m s-1]
    keys.append('esc_rate_total')       # bulk escape rate [kg s-1]
    for e in element_list:
        keys.append('esc_rate_' + e)    # escape rate of each element [kg s-1]
    keys.append('esc_regime')           # dispatcher regime code, see escape.dispatcher.REGIME_CODES, 0 if not set [1]
    keys.append('esc_rate_branch')      # code of the branch that set the rate, 0 if not set [1]
    keys.append('esc_kn_sonic')         # Knudsen number at the sonic point, -1 if not evaluated [1]
    keys.append('esc_lambda')           # restricted Jeans parameter at the launch level, -1 if not evaluated [1]
    keys.append('esc_T_exo')            # exobase temperature of the hydrostatic branch, -1 if not evaluated [K]
    keys.append('esc_T_esc_neutral')    # neutral escape temperature at the exobase, -1 if not evaluated [K]
    keys.append('esc_T_esc_plasma')     # plasma escape temperature at the exobase, -1 if not evaluated [K]
    keys.append('esc_f_ion_exo')        # ionization fraction at the exobase, -1 if not evaluated [1]
    keys.append('esc_efficiency')       # escape efficiency of the energy-limited wind, -1 if not evaluated [1]
    keys.append('esc_T_wind')           # wind temperature of the hydrodynamic branch, -1 if not evaluated [K]
    keys.append('esc_base_clamp_dex')   # decades between the wind base and the level used [1]
    keys.append('esc_profile_source')   # column read: 1 latest solve, 2 earlier solve, 3 isothermal, 0 not set [1]
    keys.append('esc_flags')            # dispatcher flags as bits, see escape.dispatcher.FLAG_BITS, 0 if none or not set [1]
    keys.append('esc_energy_ratio')     # power that a boil-off or Roche-lobe loss needs over the power of star and interior: above 1 the loss is too fast; 0 for other branches and without loss [1]
    keys.append('esc_graphite_kg')      # carbon escape left as graphite over a frozen mantle [kg]

    # Climate quantities
    keys.append('P_surf_clim')          # total surface pressure, after rainout [bar]
    keys.append('ocean_areacov')        # ocean surface-area fraction [1]
    keys.append('ocean_maxdepth')       # maximum depth of oceans [m]
    for s in gas_list:
        keys.append(s + '_ocean')       # ocean surface density [kg m-2]

    # Diagnostic variables
    keys.append('wtg_surf')             # Weak temperature gradient parameter at the surface [1]
    keys.append('roche_limit')          # Roche limit, orbital distance  [m]
    keys.append('breakup_period')       # Critical day length [s]
    keys.append('hill_radius')          # Hill radius, radial distance [m]
    keys.append('roche_limit_sat')      # Roche limit, orbital distance for the satellite [m]
    keys.append('breakup_period_sat')   # Critical day length for satellite [s]

    # Simulation's computational variables
    keys.append('runtime')              # Simulation wall-clock runtime [s]
    # fmt: on

    return keys


def CreateHelpfileFromDict(d: dict):
    """
    Create helpfile to hold output variables.
    """
    log.debug('Creating new helpfile from dict')
    return pd.DataFrame([d], columns=GetHelpfileKeys(), dtype=float)


def ZeroHelpfileRow():
    """
    Get a dictionary with same keys as helpfile but with values of zero
    """
    out = {}
    for k in GetHelpfileKeys():
        out[k] = 0.0
    return out


# Heat booked into the core between interior calls, on the row of the next kept call.
_CORE_BOOKED_KEYS = (
    'step_dE_impact_core_J',
    'step_dE_impact_core_refit_J',
    'step_dE_struct_core_J',
)


def _finite_abs_sum(values) -> float:
    """Sum of the absolute values of the finite entries of ``values``."""
    values = np.abs(np.asarray(values, dtype=float))
    return float(values[np.isfinite(values)].sum())


def _populate_core_residual(current_hf: pd.DataFrame, new_row: dict) -> None:
    """Fill the cumulative Aragog core ledger of ``new_row`` in place.

    ``E_core_residual_J`` accumulates ``step_dE_core_J + step_dE_F_cmb_J`` minus the
    booked terms ``step_dE_impact_core_J``, ``step_dE_impact_core_refit_J`` and
    ``step_dE_struct_core_J``: the change of the core's heat content must equal the heat
    it gives the mantle plus what a giant impact and a structure update book into it. An
    unbooked jump of the heat content or a mismatched CMB flux integral shows here; a
    booking is computed where the core changes and the jump where the next call starts,
    so the ledger shows a missing or repeated booking. ``E_core_residual_frac`` divides
    by ``max(sum(|step_dE_F_cmb_J| + |booked terms|), 1 J)`` over the rows with
    ``core_C_eff != 0`` (0.0 is the unwritten value; other rows keep 0), a sum that only
    grows. A non-finite term carries the previous residual unchanged, with a warning.
    """
    if float(new_row.get('core_C_eff', 0.0)) == 0.0:
        new_row['E_core_residual_J'] = new_row['E_core_residual_frac'] = 0.0
        return
    terms = [float(new_row.get(k, 0.0)) for k in ('step_dE_core_J', 'step_dE_F_cmb_J')]
    booked = [float(new_row.get(k, 0.0)) for k in _CORE_BOOKED_KEYS]
    prev, scale = 0.0, _finite_abs_sum([terms[1], *booked])
    if len(current_hf) and 'E_core_residual_J' in current_hf:
        prev = np.nan_to_num(float(current_hf['E_core_residual_J'].iloc[-1]))
        rows = current_hf['core_C_eff'].to_numpy(dtype=float) != 0.0
        for key in ('step_dE_F_cmb_J', *_CORE_BOOKED_KEYS):
            if key in current_hf:
                scale += _finite_abs_sum(current_hf[key].to_numpy(dtype=float)[rows])
    inc = terms[0] + terms[1] - sum(booked)
    if not np.isfinite(inc):
        log.warning(
            'core ledger term is not finite at t=%s yr; residual carried', new_row.get('Time')
        )
        inc = 0.0
    new_row['E_core_residual_J'] = prev + inc
    new_row['E_core_residual_frac'] = new_row['E_core_residual_J'] / max(scale, 1.0)


def _populate_energy_residual(current_hf: pd.DataFrame, new_row: dict) -> None:
    """Fill the cumulative energy-conservation columns of ``new_row`` in place.

    The conservation check compares two cumulative integrals built from
    the per-call quantities Aragog reports over its CVODE sub-step
    trajectory. The predicted (boundary + source) side is

        step_dE_F_int_J        = -∫ F_int * A_int dt   [J]
        step_dE_F_cmb_J        = +∫ F_cmb * A_cmb dt   [J]
        step_dE_Q_radio_J      = +∫ Q_radio dt         [J]
        step_dE_Q_tidal_J      = +∫ Q_tidal dt         [J]

    and the state side is the entropy-transported heat content change

        step_dE_state_heat_J   = Σ m ∫ T dS over the call [J], m the cell mass.

    With a live lid it also holds the heat change of the lid, less that of the melt
    the lid replaces in the top cell.

    A giant-impact mantle re-melt contributes ``step_dE_impact_J``, the
    heat the re-melt injects evaluated in the same ``m T dS`` frame
    over the entropy jump from the end-of-step to the re-melted profile, on the
    pre-impact solver mesh (the impactor's own heat content arrives as
    part of the new initial condition and is not booked). It is added to
    BOTH cumulatives: to the state side because the jump falls between
    solver calls, so no per-call state integral carries it, and to the
    predicted side because the impact is an energy source. The residual
    is therefore invariant across an impact for any booked value, which
    means it cannot validate the injection's magnitude; the column
    quantifies a defined convention rather than a residual-checked
    quantity. The relative residual can spike on the impact row when the
    injection nearly cancels the cumulative state heat in its
    denominator; the absolute residual is the diagnostic there.

    The ``step_dE_Q_*_cons_J`` columns repeat ``step_dE_Q_*_J`` and are not summed here.
    ``dE_predicted_cons_J`` and ``E_state_heat_cons_J`` are the running
    sums of the predicted and state increments across rows, and

        E_residual_cons_J = E_state_heat_cons_J - dE_predicted_cons_J.

    The ``_cons`` suffix on ``dE_predicted_cons_J`` pairs it with the
    residual columns; the sum does not read the ``_cons`` heating columns.

    ``E_residual_cons_frac`` normalises by ``max(|E_state_heat_cons_J|, 1 J)``
    so it stays bounded when both numerator and denominator are tiny
    (quiescent steady state). The state side comes from the start and end
    state of each call, the predicted side from the integrals over its
    sub-steps, both with the cell masses of the solver mesh. The column
    therefore shows the errors of the time integration and of the heat integral
    over each call. It does not close to machine precision; ``solver_residual_J`` does.

    The state side uses ``Σ m T dS``, the heat the entropy ODE transports,
    not an enthalpy change. The two-phase
    EOS specific enthalpy does not satisfy ``dh = T dS`` across the mushy
    zone, so an enthalpy snapshot difference carries a flow-work term the
    boundary-flux budget never sees and cannot close against it.
    ``E_state_J`` and ``E_state_cons_J`` are retained as enthalpy
    diagnostics only; ``step_dE_compression_J`` is likewise informational
    and is not added to the predicted side.

    ``solver_residual_J`` is the independent entropy-equation self-
    consistency check: the discrete flux divergence telescopes to the
    boundary fluxes, so it is machine-zero by construction and a non-zero
    value flags a divergence-assembly bug. It and ``E_residual_cons_frac``
    are complementary conservation gates.

    Active only when ``E_state_cons_J`` is finite and non-zero, signalling
    that an EOS-aware interior module ran. Other modules leave the columns
    at 0.0 (from ZeroHelpfileRow) and the residual columns stay at 0.0 too.
    """
    e_state_cons_now = float(new_row.get('E_state_cons_J', 0.0))
    if not np.isfinite(e_state_cons_now) or e_state_cons_now == 0.0:
        for k in (
            'E_state_heat_cons_J',
            'dE_predicted_cons_J',
            'E_residual_cons_J',
            'E_residual_cons_frac',
            'solver_residual_J',
        ):
            new_row.setdefault(k, 0.0)
        return

    # Booked impact heat is symmetric on both sides, not checked for closure.
    dE_impact_inc = float(new_row.get('step_dE_impact_J', 0.0))

    dE_inc_cons = (
        float(new_row.get('step_dE_F_int_J', 0.0))
        + float(new_row.get('step_dE_F_cmb_J', 0.0))
        + float(new_row.get('step_dE_Q_radio_J', 0.0))
        + float(new_row.get('step_dE_Q_tidal_J', 0.0))
        + dE_impact_inc
    )
    # State increment [J]: entropy-transported heat (Σ m T dS) plus impact heat.
    dE_state_heat_inc = float(new_row.get('step_dE_state_heat_J', 0.0)) + dE_impact_inc
    solver_inc = float(new_row.get('step_solver_residual_J', 0.0))

    n_prior = len(current_hf)
    if n_prior == 0:
        # Anchor row: cumulative integrals start at zero by definition.
        new_row['E_state_heat_cons_J'] = 0.0
        new_row['dE_predicted_cons_J'] = 0.0
        new_row['E_residual_cons_J'] = 0.0
        new_row['E_residual_cons_frac'] = 0.0
        new_row['solver_residual_J'] = 0.0
        return

    prev = current_hf.iloc[-1]
    dE_pred_prev = float(prev.get('dE_predicted_cons_J', 0.0))
    e_state_heat_prev = prev.get('E_state_heat_cons_J', float('nan'))

    # Resume across the introduction of the state-heat column: an older
    # helpfile carries a populated dE_predicted_cons_J but no
    # E_state_heat_cons_J. Continuing the predicted side from its full prior
    # cumulative while the state side restarts from zero would inject a
    # one-row residual equal to the entire prior predicted energy. Re-anchor
    # both cumulatives to zero at the first row after such a resume.
    if not np.isfinite(e_state_heat_prev) and dE_pred_prev != 0.0:
        dE_pred_prev = 0.0
        e_state_heat_prev = 0.0
    else:
        e_state_heat_prev = float(e_state_heat_prev) if np.isfinite(e_state_heat_prev) else 0.0

    dE_pred_cons_now = dE_pred_prev + dE_inc_cons
    e_state_heat_now = e_state_heat_prev + dE_state_heat_inc

    # The state side and the predicted side both integrate the entropy-
    # transported heat, so their difference is the conservation residual.
    residual_cons_now = e_state_heat_now - dE_pred_cons_now

    new_row['E_state_heat_cons_J'] = e_state_heat_now
    new_row['dE_predicted_cons_J'] = dE_pred_cons_now
    new_row['E_residual_cons_J'] = residual_cons_now
    new_row['E_residual_cons_frac'] = residual_cons_now / max(abs(e_state_heat_now), 1.0)

    # Cumulative entropy-ODE solver residual (independent second gate).
    solver_resid_prev = float(prev.get('solver_residual_J', 0.0))
    new_row['solver_residual_J'] = solver_resid_prev + solver_inc


# Keys that modules write into hf_row and that are not helpfile columns;
# ExtendHelpfile leaves them out of the CSV without a warning.
_ALLOWED_NON_SCHEMA_KEYS = frozenset(
    {
        'core_state_initial',  # string: 'liquid'/'mixed'/'solid'
        'M_int_target',  # mass target of the latest structure solve [kg]
        'O_kg_user_ic',  # user oxygen budget [kg]; check_ic_oxygen_budget sets it to -1.0
    }
)


def ExtendHelpfile(current_hf: pd.DataFrame, new_row: dict):
    """
    Extend helpfile with new row of variables

    """
    log.debug('Extending helpfile with new row')

    # ── Energy-conservation cumulative bookkeeping ─────────────────────
    # Compute dE_predicted_cons_J / E_residual_cons_J / E_residual_cons_frac
    # / solver_residual_J for the new row from the prior-row state stored
    # in current_hf and the per-call integrals populated by the active
    # interior module. Active only when E_state_cons_J is finite and
    # non-zero (Aragog with the entropy EOS path); other interior modules
    # leave the column at 0.0 via ZeroHelpfileRow and the residual
    # columns stay at 0.0 too, signalling "diagnostic not available for
    # this run" to downstream plotting.
    _populate_energy_residual(current_hf, new_row)
    _populate_core_residual(current_hf, new_row)

    # Validate keys. We guard in both directions:
    # - Missing keys (schema expects but new_row lacks) are a real bug (a
    #   module forgot to set a value) and must raise.
    # - Unknown keys (new_row has but schema doesn't) are silently dropped
    #   by `columns=GetHelpfileKeys()` in the DataFrame construction, which
    #   means resume would lose those values. We WARN here rather than raise
    #   so existing hf_row private/transient fields (underscore-prefixed keys)
    #   and string-valued fields (core_state_initial) don't break runs.
    # Private (underscore-prefixed) keys are intentionally transient and
    # are excluded from both checks.

    schema = set(GetHelpfileKeys())

    row_keys = {k for k in new_row.keys() if not k.startswith('_')}
    missing_keys = schema - row_keys
    unknown_keys = row_keys - schema - _ALLOWED_NON_SCHEMA_KEYS
    if missing_keys:
        raise Exception('Helpfile row is missing expected keys: %s' % missing_keys)
    if unknown_keys:
        log.warning(
            'Helpfile row contains keys not declared in GetHelpfileKeys() '
            '(they will be silently dropped from the CSV): %s. '
            'Either add them to the schema or explicitly allowlist them in '
            '_ALLOWED_NON_SCHEMA_KEYS.',
            sorted(unknown_keys),
        )

    # convert row to df, only including keys in the schema
    # which is defined by GetHelpfileKeys()
    new_row = pd.DataFrame([new_row], columns=GetHelpfileKeys(), dtype=float)

    # Check for NaN values. Print warning if any are found and convert to zero.
    time_val = new_row['Time'].iloc[0]
    for i, col in enumerate(new_row.columns):
        col_data = new_row.iloc[:, i]
        if col_data.isna().any():
            log.warning(
                'hf_row[%s] is NaN at t=%.2e years; setting to zero.',
                col,
                time_val,
            )
            new_row.iloc[:, i] = col_data.fillna(0.0)

    # concatenate and return
    return pd.concat([current_hf, new_row], ignore_index=True)


def WriteHelpfileToCSV(output_dir: str, current_hf: pd.DataFrame):
    """
    Write helpfile to a CSV file
    """
    log.debug('Writing helpfile to CSV file')

    # check for invalid or missing keys
    difference = set(GetHelpfileKeys()) - set(current_hf.keys())
    if len(difference) > 0:
        raise Exception('There are mismatched keys in helpfile: ' + str(difference))

    # Write atomically: serialise to a temporary file in the same
    # directory, then rename it into place. A direct remove-then-write
    # leaves the helpfile missing or truncated if the process is killed
    # (or the disk fills) mid-write, and an empty helpfile then blocks
    # resume because the restored row history is too short. os.replace is
    # atomic within one filesystem, so a reader, or a later resume, always
    # sees either the complete previous file or the complete new one. On a
    # failed write the previous file is left untouched.
    fpath = os.path.join(output_dir, 'runtime_helpfile.csv')
    tmp_path = fpath + '.tmp'
    try:
        # pandas writes each float as its shortest repr, which read_helpfile_table reads
        # back exactly; NaN is a token, as an empty field would vanish in the split.
        current_hf.to_csv(tmp_path, index=False, sep='\t', na_rep='nan')
        os.replace(tmp_path, fpath)
    except BaseException:
        # Best-effort temp cleanup; never let it mask the original error.
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        raise
    return fpath


class HelpfileSchemaDriftError(Exception):
    """A helpfile on disk lacks columns that the current output schema declares."""


def helpfile_path(output_dir: str) -> str:
    """Path to the helpfile of a run directory."""
    return os.path.join(output_dir, 'runtime_helpfile.csv')


class HelpfileFormatError(ValueError):
    """A helpfile that cannot be read as a table of one row per step."""


def read_helpfile_table(path: str | os.PathLike, *, min_rows: int = 0) -> pd.DataFrame:
    """Read a helpfile table with every float exactly as it was written.

    A file whose header holds a tab, as the writer makes it, is split on tabs, so
    an empty field reads as NaN in its own column; a file without tabs is split on
    runs of whitespace. ``float_precision='round_trip'`` returns each float bit for
    bit. The writer ends every line with a newline, so a file without one may have a
    cut last row and is refused. A NUL byte or a lone carriage return anywhere in the
    file is reported first; otherwise the error names the first defect by line.

    Parameters
    ----------
    path : str or os.PathLike
        Path to a ``runtime_helpfile.csv``.
    min_rows : int
        Fewest data rows the caller needs.

    Returns
    -------
    pd.DataFrame
        One row per written step.

    Raises
    ------
    HelpfileFormatError
        For a file with no header, a last line without its newline, a NUL byte or a
        lone carriage return, fewer rows than ``min_rows``, a row whose field
        count differs from the header, bytes that are not UTF-8, text pandas cannot
        tokenise, a table pandas reads with other row or column counts than the
        lines hold, or a column of text. In a space-separated file an empty field,
        as some files hold for a NaN, would vanish and move the later values left,
        so its row is refused. The underlying error is chained.
    """
    with open(path, 'rb') as f:
        data = f.read()
    sep, n_columns, n_rows = None, 0, 0
    n_lines = data.count(b'\n') + (not data.endswith(b'\n'))
    unix = data.replace(b'\r\n', b'\n')
    bad = min((i for i in (unix.find(b'\x00'), unix.find(b'\r')) if i >= 0), default=-1)
    if bad >= 0:
        bad_line = unix.count(b'\n', 0, bad) + 1
        raise HelpfileFormatError(
            f'{path}, line {bad_line}: a NUL byte or a lone carriage return'
        )
    for line_number, raw in enumerate(data.split(b'\n'), start=1):
        try:
            line = raw.decode('utf-8')
        except UnicodeDecodeError as err:
            raise HelpfileFormatError(f'{path}, line {line_number}: not UTF-8 text') from err
        # In a tab file a tab-only line is a row of empty fields, not a blank line.
        if not (line.strip(' \r') if sep else line.strip()):
            continue
        if not n_columns:
            sep = '\t' if '\t' in line else None
            n_columns = len(line.split(sep))
            continue
        n_fields = len(line.split(sep))
        if n_fields != n_columns:
            raise HelpfileFormatError(
                f'{path}, line {line_number}: {n_fields} fields against '
                f'{n_columns} columns, so the values cannot be placed'
            )
        n_rows += 1
    if not n_columns:
        raise HelpfileFormatError(f'{path}, line {n_lines}: no header line')
    if not data.endswith(b'\n'):
        raise HelpfileFormatError(
            f'{path}, line {n_lines}: the file does not end with a newline, so its last '
            'line may be cut; remove an incomplete last line, and add a newline only to a '
            'line you have checked is complete'
        )
    if n_rows < min_rows:
        raise HelpfileFormatError(
            f'{path}, line {n_lines}: {n_rows} data rows, {min_rows} needed'
        )
    try:
        table = pd.read_csv(io.BytesIO(data), sep=sep or r'\s+', float_precision='round_trip')
    except pd.errors.EmptyDataError as err:
        raise HelpfileFormatError(f'{path}, line 1: no columns to parse') from err
    except pd.errors.ParserError as err:
        raise HelpfileFormatError(f'{path}: {err}') from err
    text_columns = list(table.select_dtypes(exclude='number').columns) if n_rows else []
    if table.shape != (n_rows, n_columns) or text_columns:
        raise HelpfileFormatError(
            f'{path}, lines 1 to {n_lines}: pandas read {table.shape[0]} rows of '
            f'{table.shape[1]} columns against {n_rows} of {n_columns}, text in {text_columns[:3]}'
        )
    return table


class HelpfileRow(dict):
    """One helpfile row that reports an absent column instead of a KeyError.

    Postprocessing is held to `GetPostprocessingKeys()`, which is checked
    before the run's archive is unpacked. That list is written by hand and
    can fall behind the code, so this carries the same report to any column
    outside it. Such a report necessarily arrives once a synthesis routine
    reads the column, which is after the archive has been unpacked; only the
    listed columns are caught early enough to leave a run untouched.

    Membership tests and `get` with a default are untouched, so code that
    already handles an absent column keeps working. `dict(row)`, `{**row}`
    and `row.copy()` build a plain dict and lose the report, which is why
    postprocessing passes the row itself around; `copy.copy` and pickling
    keep it.
    """

    def __init__(self, row: dict, source: str):
        super().__init__(row)
        self.source = source

    def __missing__(self, key):
        raise HelpfileSchemaDriftError(
            "Helpfile '%s' has no column '%s', which postprocessing this run "
            'reads. It was written before that column existed. Run this '
            'configuration again from t=0, or read this run with the PROTEUS '
            'version that wrote it.' % (self.source, key)
        )


# Ceiling on how many column names a drift message spells out, so a very
# old helpfile reports a readable summary instead of a wall of text.
_DRIFT_REPORT_LIMIT = 12


def _describe_missing_columns(missing: list[str]) -> str:
    """Render missing column names for an error message."""
    shown = ', '.join(missing[:_DRIFT_REPORT_LIMIT])
    if len(missing) > _DRIFT_REPORT_LIMIT:
        shown += ' (+%d more)' % (len(missing) - _DRIFT_REPORT_LIMIT)
    return shown


# Diagnostic columns a resumed helpfile that predates them gets as zeros; add one only if no
# module or resume path reads it back, except the core ledger's core_C_eff and
# E_core_residual_J, which a helpfile from before the core module has no rows for.
_DIAGNOSTIC_KEYS = (
    'dEdt_orb',
    'T_cmb_node',
    'phi_cmb',
    'T_cmb_liquidus',
    'T_cmb_solidus',
    'cmb_bed_thickness',
    'core_r_icb',
    'core_C_eff',
    'core_dynamo_margin',
    'core_B_rms',
    'core_regime',
    'core_strat_depth',
    'core_T_top',
    'step_dE_impact_core_J',
    'step_dE_impact_core_refit_J',
    'step_dE_struct_core_J',
    'step_dE_core_J',
    'E_core_residual_J',
    'E_core_residual_frac',
    # Condensate activity from atmodeller; the saturation skin reads it, and a zero-filled
    # value is still safe there. The mass is state: prevent_desaturation holds the layer.
    *(f'{c}_cd_activity' for c in condensate_density.keys()),
    # Melt-redox tracker outputs (interior_chem/redox.py): written each step,
    # read by no module (the tracker keeps its own state on Interior_t).
    'a_fe_max_mantle',
    'a_fe_max_cell_mantle',
    'fe_metal_kg_mantle',
    'ferric_frac_mantle',
    'n_fe_metal_mantle',
    'n_fe_metal_step_mantle',
    'tau_metal_mantle',
)


def GetHelpfileDiagnosticKeys():
    """

    Helpfile columns that are derived diagnostics, not simulation state.

    A helpfile that lacks one of these is still resumable, because no module
    reads the column back. `ReadHelpfileFromCSV` zero-fills it on load.

    Returns
    -------
    list of str
        Column names, all of which are also in `GetHelpfileKeys()`.
    """
    return list(_DIAGNOSTIC_KEYS)


def GetHelpfileTrappingKeys():
    """
    Helpfile columns written by solid-phase volatile trapping.

    A run that never trapped holds zero in every one of them, which is also
    what a run written before they existed has trapped. `ReadHelpfileFromCSV`
    therefore reads them as zero, like `RESUMABLE_ZERO_FILL_KEYS`, and such a
    run resumes.

    Returns
    -------
    list of str
        Column names, all of which are also in `GetHelpfileKeys()`.
    """
    return [k for k in GetHelpfileKeys() if k.startswith('trap_') or k.endswith('_kg_trapped')]


def GetHelpfileLidSealKeys():
    """
    Helpfile columns written by the lid seal (``outgas.lid_seal``).

    A run without the seal holds zero in each, which is also the state of a run
    written before they existed: open, nothing sealed. `ReadHelpfileFromCSV`
    therefore reads them as zero.

    Returns
    -------
    list of str
        Column names, all of which are also in `GetHelpfileKeys()`.
    """
    return [
        k
        for k in GetHelpfileKeys()
        if k.startswith('seal_')
        or k.endswith(('_sealed', '_kg_eq', '_kg_leak_tau', '_kg_leak_volc'))
    ]


def GetHelpfileCoreKeys():
    """
    Helpfile columns that a stored run must carry to be resumed.

    Returns
    -------
    list of str
        Every column of `GetHelpfileKeys()` except the diagnostic ones.
    """
    diagnostic = set(_DIAGNOSTIC_KEYS)
    return [k for k in GetHelpfileKeys() if k not in diagnostic]


# Columns the observation and offline-chemistry pipelines index without a
# fallback. Every other quantity they touch is read through `in` or `.get`
# with a default, so its absence is already handled.
_POSTPROCESSING_FIXED_KEYS = (
    'Time',
    'T_surf',
    'P_surf',
    'R_int',
    'gravity',
    'atm_kg_per_mol',
    'R_star',
    'T_star',
    'semimajorax',
    'eccentricity',
)


def GetPostprocessingKeys():
    """
    Helpfile columns that postprocessing an existing run cannot do without.

    Reading a stored run to synthesise an observation or run offline
    chemistry touches a small part of the output schema, so those commands
    are held to this set rather than to the whole of `GetHelpfileKeys()`.
    An archived run stays readable after a schema addition it never used.

    VULCAN indexes a per-gas volume mixing ratio directly, so those expand
    from the volatile list. It is a fixed module constant, which keeps this
    set the same for every run, as the full schema is.

    Returns
    -------
    list of str
        Column names, all of which are also in `GetHelpfileKeys()`.
    """
    keys = list(_POSTPROCESSING_FIXED_KEYS)
    keys += [g + '_vmr' for g in vol_list]
    return keys


def ReadHelpfileFromCSV(output_dir: str, *, required_columns: list[str] | None = None):
    """
    Read helpfile from disk CSV file to DataFrame

    A run started under an earlier schema writes a helpfile without the columns
    added since. Resume and the two postprocessing commands all seed a working
    row from the last line of this table, and ``ExtendHelpfile`` rejects a row
    missing any schema key, so the shortfall is handled here rather than in each
    caller. How much of the schema a caller needs differs, which is what
    ``required_columns`` sets. The inference readers and the scripts in ``tools/``
    read the file through ``read_helpfile_table`` as well; the plot readers under
    ``proteus.plot`` and three plotting tools read it with pandas directly.

    A shortfall in the core columns is reported rather than filled. The
    diagnostic columns of `GetHelpfileDiagnosticKeys()` are the exception:
    nothing reads them back, so a file without them is completed with zeros
    and a line in the log. Seeding a core value would make the key present,
    and several modules decide what to do by testing whether a key is there
    at all: CALLIOPE refuses a run whose oxygen budget is
    absent, the dummy and boundary interiors fall back to a configured core
    size, and the atmosphere lower boundary moves to the solvus only when a
    solvus radius exists. A seeded zero turns each of those off and reaches
    the solvers as a physical value no solver produced.

    Parameters
    ----------
    output_dir : str
        Directory holding ``runtime_helpfile.csv``.
    required_columns : list of str, optional
        Columns the caller cannot do without. Defaults to
        ``GetHelpfileCoreKeys()``, which is what resuming a run needs, since a
        resumed row feeds every module. Postprocessing passes the smaller
        ``GetPostprocessingKeys()`` so an archived run stays readable after
        a schema addition it never used.

    Returns
    -------
    pandas.DataFrame
        Helpfile contents as stored, carrying at least ``required_columns``
        and every diagnostic column.

    Raises
    ------
    HelpfileSchemaDriftError
        A required column that carries physical state is absent from the file.
    HelpfileFormatError
        From ``read_helpfile_table``, for a file that cannot be read as a table.
    """
    if required_columns is None:
        required_columns = GetHelpfileCoreKeys()

    fpath = helpfile_path(output_dir)
    if not os.path.exists(fpath):
        raise Exception("Cannot find helpfile at '%s'" % fpath)

    hf_all = read_helpfile_table(fpath)

    missing = sorted(set(required_columns) - set(hf_all.columns))
    # A run that predates the condensed reservoir held its condensate in
    # `_kg_solid`, so reading the new columns as zero keeps its totals; the
    # per-condensate mass is zero with them, so no layer is held on resume.
    condensed_keys = {e + '_kg_condensed' for e in vol_element_list}
    condensed_keys |= {c + '_cd_kg' for c in condensate_density.keys()}
    zero_fill = (
        RESUMABLE_ZERO_FILL_KEYS
        | set(GetHelpfileTrappingKeys())
        | set(GetHelpfileLidSealKeys())
        | condensed_keys
    )
    fillable = [key for key in missing if key in zero_fill]
    unfillable = sorted(set(missing) - set(fillable))

    if unfillable:
        raise HelpfileSchemaDriftError(
            "Helpfile '%s' was written before %d column(s) of the current output "
            'schema existed that carry physical state and cannot be reconstructed: %s. '
            'Run this configuration again from t=0, or read this run with the '
            'PROTEUS version that wrote it.'
            % (fpath, len(unfillable), _describe_missing_columns(unfillable))
        )

    if fillable:
        log.warning(
            'Helpfile predates %d column(s) in the current schema, and they are read '
            'as zero for the rest of this run, except the escape diagnostics %s, read '
            'as -1 (not evaluated): %s. Zero is exact for a column that resets every '
            'step. For one that accumulates, any history from before this column '
            'existed is not recoverable.',
            len(fillable),
            ', '.join(sorted(ESCAPE_NOT_EVALUATED_KEYS)),
            ', '.join(sorted(fillable)),
        )
        fill = {k: -1.0 if k in ESCAPE_NOT_EVALUATED_KEYS else 0.0 for k in fillable}
        filled = pd.DataFrame(fill, index=hf_all.index, columns=fillable)
        hf_all = pd.concat([hf_all, filled], axis=1)

    backfill = [k for k in GetHelpfileDiagnosticKeys() if k not in hf_all.columns]
    if backfill:
        log.info(
            "Helpfile '%s' predates diagnostic column(s) %s; filling with zeros.",
            fpath,
            ', '.join(backfill),
        )
        zeros = pd.DataFrame(0.0, index=hf_all.index, columns=backfill)
        hf_all = pd.concat([hf_all, zeros], axis=1)
    return hf_all


# Lines the check child prints once netCDF4 is imported and once the file opened, read and closed,
# its exit code when netCDF4 rejects the content, and the time it may take [s].
_PROBE_IMPORTED = 'snapshot check: netCDF4 imported'
_PROBE_OPENED = 'snapshot check: file opened'
_PROBE_UNREADABLE = 3
_PROBE_TIMEOUT = 120
_NETCDF_PROBE = (
    'import hashlib, sys\n'
    'import numpy as np\n'
    'from netCDF4 import Dataset\n'
    f'{inspect.getsource(netcdf_digest)}\n'
    f'print({_PROBE_IMPORTED!r}, flush=True)\n'
    'try:\n'
    '    ds = Dataset(sys.argv[1])\n'
    # netCDF4 raises AttributeError for an attribute that is in the file but cannot be read
    '    try:\n'
    f'        stored = [ds.getncattr(n) for n in ds.ncattrs() if n == {NETCDF_DIGEST!r}]\n'
    '    except AttributeError as exc:\n'
    '        raise ValueError(str(exc)) from exc\n'
    '    if stored not in ([], [netcdf_digest(ds)]):\n'
    "        raise ValueError('the values changed after the file was written')\n"
    '    ds.close()\n'
    'except (OSError, RuntimeError, ValueError) as exc:\n'
    # a positive errno (permission, I/O; for a netCDF3 file also a damaged header), a path that
    # does not encode or a recursion error gives no answer: the resume stops
    '    if isinstance(exc, (UnicodeEncodeError, RecursionError))'
    " or (getattr(exc, 'errno', None) or 0) > 0:\n"
    '        raise\n'
    "    print(f'{type(exc).__name__}: {exc}', file=sys.stderr)\n"
    f'    sys.exit({_PROBE_UNREADABLE})\n'
    f'print({_PROBE_OPENED!r}, flush=True)\n'
)


# Signals of a child that crashed by itself (an HDF5 abort); not every platform has each one.
_CRASH_SIGNALS = {
    getattr(signal, name)
    for name in ('SIGABRT', 'SIGSEGV', 'SIGBUS', 'SIGILL', 'SIGFPE')
    if hasattr(signal, name)
}

# Interior snapshot suffix per interior module; the dummy and boundary interiors write none.
_INTERIOR_SNAPSHOT_SUFFIX = {'spider': '.json', 'dummy': None, 'boundary': None}


def _interior_snapshot_suffix(interior_module: str) -> str | None:
    """Suffix of the interior snapshot files of a module, or None when it writes none."""
    return _INTERIOR_SNAPSHOT_SUFFIX.get(interior_module.lower().strip(), '_int.nc')


class SnapshotCheckError(RuntimeError):
    """The readability check of a snapshot could not give an answer (time-out, a child that
    did not start, or an unexpected exit), so the resume stops instead of guessing."""


def _netcdf_readable(path: str) -> bool:
    """Return True if ``path`` exists and holds a complete netCDF file.

    A disk-full or killed write can leave a snapshot file truncated, and a fault of the file
    system can replace a part of it by zeros. This check lets the resume path
    skip such a snapshot and fall back to the last complete one.

    The file is opened in a separate Python process: on some truncated HDF5 files
    netCDF4 aborts the whole process (SIGABRT) instead of raising, more often with
    Julia loaded, which would stop the resume that asked. A truncated netCDF4 (HDF5) file
    fails when it is opened. The child then reads every variable: a compressed one with lost
    data raises, and all values must agree with the digest of the writer
    (`netcdf_digest`). A file without a digest (an atmosphere file, a cut netCDF3 file or an
    interior file of an earlier version) can still pass with lost uncompressed values. Such a
    file whose recorded time lies in the lost data (a zeroed tail after the arrays) reads
    time 0. For a row after t = 0 and below about 2.5 Gyr the resume then drops its row,
    deletes the readable other half and leaves the file under its name; above that the
    name alone decides (`_snapshot_belongs_to`) and the row is kept with the damaged file.
    """
    if not os.path.isfile(path):
        return False
    # A missing netCDF4 (a core dependency) must raise here, not read every file as unreadable.
    import netCDF4  # noqa: F401

    try:
        st = os.stat(path)
    except OSError as exc:
        raise SnapshotCheckError(f'Checking the snapshot {path} failed: {exc}') from exc
    return _probe_netcdf(
        os.path.abspath(path), st.st_mtime_ns, st.st_size, st.st_ino, st.st_ctime_ns
    )


@functools.lru_cache(maxsize=1024)
def _log_refusal(path: str, reason: str) -> None:
    """Log why the content of a snapshot is refused; cached, so a repeated check logs it once."""
    log.warning('Snapshot %s is damaged: %s', path, reason)


@functools.lru_cache(maxsize=1024)
def _probe_netcdf(path: str, mtime_ns: int, size: int, inode: int, ctime_ns: int) -> bool:
    """Read ``path`` in a child Python process; cached per file version.

    The version is the modification time, size, inode and status-change time, so a file
    rewritten in place or replaced is checked again. Exit 0 is readable and exit 3 (netCDF4
    rejected the content: an OSError with a negative or no errno, a RuntimeError or a
    ValueError, or its values do not match its digest) unreadable. Any other exception, an OSError with a positive errno (a
    permission or I/O error, and for a netCDF3 classic file also a damaged header), a path
    that does not encode and a RecursionError end the child with exit 1 and raise below. A
    child that crashes (`_CRASH_SIGNALS`, an HDF5 abort) is judged by the lines it printed:
    after a clean read the file is readable, after the netCDF4 import only it is unreadable,
    and before the import the check gives no answer. That case, a time-out, a child that
    does not start, a child stopped by another signal and any other exit raise
    `SnapshotCheckError`. ``-P`` keeps the PYTHONPATH of the run and adds no working
    directory to the child's path. The child runs with HDF5 file locking off, so a file that
    another process holds open is read as it is on disk, not refused as unreadable; the
    recorded-time read of the run (`_snapshot_time`) then cannot open it and stops the resume.
    """
    what = f'Checking the snapshot {path}'
    try:
        probe = subprocess.run(
            [sys.executable, '-P', '-c', _NETCDF_PROBE, path],
            capture_output=True,
            stdin=subprocess.DEVNULL,
            timeout=_PROBE_TIMEOUT,
            env={**os.environ, 'HDF5_USE_FILE_LOCKING': 'FALSE'},
        )
    except subprocess.TimeoutExpired as exc:
        raise SnapshotCheckError(
            f'{what} did not finish in {_PROBE_TIMEOUT} s. Check disk access and try again.'
        ) from exc
    except OSError as exc:
        raise SnapshotCheckError(f'{what} could not start: {exc}') from exc
    if probe.returncode == 0:
        return True
    lines = probe.stderr.decode(errors='replace').strip().splitlines()
    if probe.returncode == _PROBE_UNREADABLE:
        _log_refusal(path, lines[-1] if lines else 'no reason given')
        return False
    if -probe.returncode in _CRASH_SIGNALS:
        printed = probe.stdout.decode(errors='replace').splitlines()
        if _PROBE_OPENED in printed:
            return True
        if _PROBE_IMPORTED in printed:
            _log_refusal(path, f'reading it crashed (signal {-probe.returncode})')
            return False
        raise SnapshotCheckError(
            f'{what} crashed (signal {-probe.returncode}) before netCDF4 was imported'
        )
    if probe.returncode < 0:
        raise SnapshotCheckError(f'{what} was stopped by signal {-probe.returncode}')
    detail = f': {lines[-1]}' if lines else ''
    raise SnapshotCheckError(f'{what} exited with {probe.returncode}{detail}')


def _json_snapshot(path: str) -> tuple[bool, object]:
    """``(True, content)`` for a SPIDER JSON snapshot that parses, ``(False, None)`` for one
    that does not (a truncated write).

    Raises
    ------
    SnapshotCheckError
        The system refused the read (an OSError such as a permission error) or the file
        vanished, which says nothing about the content.
    """
    try:
        with open(path) as fh:
            return True, json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        _log_refusal(path, f'{type(exc).__name__}: {exc}')
        return False, None
    except OSError as exc:
        raise SnapshotCheckError(f'Checking the snapshot {path} failed: {exc}') from exc


def _snapshot_readable(path: str) -> bool:
    """Whether a snapshot file exists and reads as a complete file.

    A disk-full or killed write can leave a snapshot truncated. NetCDF halves (interior ``_int.nc``,
    atmosphere ``_atm.nc``) are validated with :func:`_netcdf_readable`;
    SPIDER's interior half (``.json``) is validated by a full ``json.load``,
    which fails on a partially written file. This lets the resume path skip
    an incomplete snapshot and fall back to the last complete one. A read the
    system refuses raises `SnapshotCheckError` (`_json_snapshot`).
    """
    if path.endswith('.json'):
        return os.path.isfile(path) and _json_snapshot(path)[0]
    return _netcdf_readable(path)


def _snapshot_time(path: str) -> float | None:
    """Simulation time a snapshot file records for itself [yr], if it does.

    A snapshot name can be ambiguous: SPIDER's JSON files are named on the time
    rounded to a whole year, so two steps inside one year share a name, and a
    directory from an older run can hold whole-year names for any writer. The
    interior writers also record the time they wrote: Aragog's netCDF carries a
    ``time`` variable and SPIDER's JSON a ``time_years`` entry. Reading it back
    lets a resume tell whether a file is the row's own state or one a later
    step left under the same name.


    Parameters
    ----------
    path : str
        Snapshot file to read.

    Returns
    -------
    float or None
        The recorded time [yr], None when the file records no time variable,
        or NaN when the recorded time is malformed or non-finite.

    Raises
    ------
    SnapshotCheckError
        The readability check of a netCDF file gives no answer, the run cannot open a netCDF
        file that the check read (an HDF5 lock held by another process), or the read of a JSON
        file fails (refused, or the file vanished).
    """
    # Imported outside the try for the same reason as the readability probe:
    # a missing netCDF4 must raise rather than read as "no file records a
    # time", which would quietly restore the name-only behaviour everywhere.
    from netCDF4 import Dataset

    # The checks run outside the try, so a check that gives no answer stops the resume.
    if path.endswith('.json'):
        parsed, data = _json_snapshot(path)
        if not parsed:
            return None
        if not isinstance(data, dict):
            return float('nan')
        if data.get('time_years') is None:
            return None
        try:
            val = float(data['time_years'])
            return val if math.isfinite(val) else float('nan')
        except (ValueError, TypeError):
            return float('nan')
    if not _netcdf_readable(path):
        return None
    try:
        ds = Dataset(path)
    except OSError as exc:
        # The child read it, so this process is refused (another process holds an HDF5 lock).
        raise SnapshotCheckError(
            f'Checking the snapshot {path}: it opens in the check but not in the run ({exc}); '
            'another process may hold it open'
        ) from exc
    try:
        with ds:
            if 'time' not in ds.variables:
                return None
            try:
                var = ds.variables['time']
                if var.size == 0:
                    return float('nan')
                val = float(var[0] if var.ndim > 0 else var[()])
                return val if math.isfinite(val) else float('nan')
            except (ValueError, TypeError, IndexError):
                return float('nan')
    except Exception:
        # Unreadable is not this function's call to make: the readability
        # probe reports that, and reporting it here as well would turn a
        # corrupt file into a silently skipped one.
        return None


def _snapshot_belongs_to(path: str, time: float) -> bool:
    """Whether a snapshot is the one written for a simulation time.

    True when the file records that time, and also when it records none: a
    file without the field cannot be told apart from its neighbours, so it is
    accepted on its name, which is the behaviour every directory written
    before the field existed relies on. The margin is four times the 5e-11
    relative shift an 11-digit helpfile (one from a run that wrote fewer digits)
    puts on a time, so such a file still resumes. Above about 2.5 Gyr it exceeds
    the one-year name bucket, so the check accepts on the file name alone for every
    file: the code cannot tell an 11-digit helpfile from an exact one.

    Parameters
    ----------
    path : str
        Snapshot file to check.
    time : float
        Simulation time of the helpfile row [yr].

    Returns
    -------
    bool
        Whether the file can be this row's half.
    """
    recorded = _snapshot_time(path)
    if recorded is None:
        return True
    if not math.isfinite(recorded):
        return False

    tolerance = 4.0 * 5.0e-11 * max(1.0, abs(time))
    # Past this the margin exceeds the one-year name bucket and separates no two rows.
    if tolerance >= 0.5:
        return True

    return abs(recorded - time) <= tolerance


def _interior_snapshot_names(time: float, interior_module: str) -> list[str]:
    """Interior snapshot filename candidates for a simulation time, per writer.

    Aragog names its snapshot with the sub-year form ``format_subyear_time(time) + '_int.nc'``
    (e.g. ``'884p700_int.nc'``). The dot-decimal form (``'884.700_int.nc'``) and the
    whole-year form (``'884_int.nc'``) are accepted as fallbacks. SPIDER names its
    JSON with the whole-year form ``'%.0f.json'``; the SPIDER binary writes that
    name, so PROTEUS matches it rather than choosing it. The dummy and boundary
    interiors write no snapshot, so resume imposes no interior constraint (empty
    list). Unknown module falls back to Aragog.
    """

    if time < 0.0:
        raise ValueError(f'Negative time {time} cannot be formatted as filename')

    suffix = _interior_snapshot_suffix(interior_module)
    if suffix is None:
        return []
    if suffix == '.json':
        return ['%.0f.json' % time]
    return [format_subyear_time(time) + suffix, '%.3f' % time + suffix, '%.0f' % time + suffix]


def _atm_snapshot_names(time: float) -> list[str]:
    """Atmosphere snapshot filename candidates for a simulation time.

    The atmosphere writers name the snapshot with the sub-year form
    ``format_subyear_time(time) + '_atm.nc'`` (e.g. ``'884p700_atm.nc'``).
    The dot-decimal form (``'884.700_atm.nc'``) and the whole-year form
    (``'884_atm.nc'``) are accepted as fallbacks.
    """
    from proteus.utils.helper import snapshot_names_for_time

    if time < 0.0:
        raise ValueError(f'Negative time {time} cannot be formatted as filename')
    return snapshot_names_for_time(time, '_atm.nc')


def _unreadable_orphans(
    data_dir: str, kept_time: float, require_atm: bool, interior_module: str
) -> list[tuple[str, bool]]:
    """Paths of the unreadable snapshot files recorded after the kept helpfile row.

    A run that stops while it writes the snapshot of a step leaves that file with no
    helpfile row, and the resumed run repeats the step and reads it again. A file counts
    when its name parses to a time after the kept row, or is one of the kept row's own
    names (one that rounds down is the name the AGNI setup opens), and it does not open
    (`_snapshot_readable`). Readable files and names that hold no time are left out.

    Parameters
    ----------
    data_dir : str
        Run ``data/`` directory.
    kept_time : float
        Simulation time of the kept helpfile row [yr].
    require_atm : bool
        Whether the atmosphere writes ``_atm.nc`` snapshots.
    interior_module : str
        Active ``interior_energetics.module``; selects the interior snapshot suffix.

    Returns
    -------
    list[tuple[str, bool]]
        Each file to move aside, and whether it is under one of the kept row's names.
    """
    interior = _interior_snapshot_suffix(interior_module)
    suffixes = (['_atm.nc'] if require_atm else []) + ([interior] if interior else [])
    kept_names = set(_atm_snapshot_names(kept_time))
    kept_names.update(_interior_snapshot_names(kept_time, interior_module))
    orphans = []
    for suffix in suffixes:
        for path in sorted(glob.glob(os.path.join(glob.escape(data_dir), '*' + suffix))):
            name = os.path.basename(path)
            try:
                time = parse_subyear_time(name[: -len(suffix)])
            except ValueError:
                continue
            if (time > kept_time or name in kept_names) and not _snapshot_readable(path):
                orphans.append((path, name in kept_names))
    return orphans


def set_aside_after(data_dir: str, kept_time: float, suffix: str, kept_names=()) -> None:
    """Move the files ``<time><suffix>`` recorded after the kept helpfile row aside.

    A run that ends on an earlier row than its last step (status 19) keeps no such file
    that no row backs. Each moves to the first free ``.incomplete`` name; a name in
    ``kept_names``, a name without a finite time and a move that fails (logged) stay.
    A whole-year name (SPIDER ``'%.0f.json'``) that a later step writes
    again is the kept row's file overwritten, so that step's state stays under it.

    Parameters
    ----------
    data_dir : str
        Run ``data/`` directory.
    kept_time : float
        Simulation time of the kept helpfile row [yr].
    suffix : str
        File suffix, such as ``'_int.nc'`` or ``'.sflux'``.
    kept_names : iterable of str, optional
        Names of the kept row, which stay whatever time they parse to.
    """
    kept_names = set(kept_names)
    for path in sorted(glob.glob(os.path.join(glob.escape(data_dir), '*' + suffix))):
        name = os.path.basename(path)
        try:
            time = parse_subyear_time(name[: -len(suffix)])
        except ValueError:
            continue
        if not (np.isfinite(time) and time > kept_time) or name in kept_names:
            continue
        target = _incomplete_name(path)
        try:
            os.rename(path, target)
        except OSError as exc:
            log.warning('Could not move %s, after the last row, aside: %s', name, exc)
            continue
        log.info('%s is after the last row; moved to %s', name, target)


def set_aside_interior_after(data_dir: str, kept_time: float, interior_module: str) -> None:
    """Move the interior snapshots recorded after the kept helpfile row aside
    (`set_aside_after`); the kept row's own names (`_interior_snapshot_names`) stay."""
    suffix = _interior_snapshot_suffix(interior_module)
    if suffix is not None:
        names = _interior_snapshot_names(kept_time, interior_module)
        set_aside_after(data_dir, kept_time, suffix, names)


def spectrum_time(row) -> float:
    """Time [yr] of the stellar spectrum of a helpfile row, a dict or a Series.

    The helpfile of an older run does not hold it (``star_spec_dist`` 0); the time of the row
    then stands for it, as no spectrum of the run up to that row is later.
    """
    return row['star_spec_time'] if row.get('star_spec_dist', 0.0) > 0 else row['Time']


def _later_spectra(data_dir: str, row: pd.Series) -> list[str]:
    """Paths of the ``.sflux`` files written after the stellar spectrum of a helpfile row.

    No row up to ``row`` used them, and `latest_sflux_path` would take one of them.
    """
    last = parse_subyear_time(format_subyear_time(spectrum_time(row)))  # as in its file name
    return [path for time, path in spectrum_files(data_dir) if time > last]


def _incomplete_name(path: str) -> str:
    """First free name of ``<path>.incomplete``, ``<path>.incomplete.1``, ..."""
    target, n = path + '.incomplete', 0
    while os.path.lexists(target):
        n += 1
        target = f'{path}.incomplete.{n}'
    return target


def select_resumable_snapshot(
    output_dir: str,
    hf_all: pd.DataFrame,
    require_atm: bool = True,
    interior_module: str = 'aragog',
    min_rows: int = 1,
    replay_impacts: bool = True,
) -> tuple[pd.DataFrame, list[int]]:
    """Trim to the latest complete pair, skipping Aragog snapshots before a re-melt.

    On resume the interior loads its snapshot keyed off ``hf_row['Time']``,
    and the AGNI build of the evolution seeds its profile from the ``*_atm.nc``
    of the newest helpfile row that has one; JANUS and the dummy atmosphere read no
    ``*_atm.nc``. A crash mid-write can
    truncate either half of the most recent pair independently of the
    (atomic) helpfile, which then aborts the resume when a module opens the
    corrupt file. Walk the helpfile from its last row backward to the first
    usable row whose interior (if stored) and atmosphere
    (when ``require_atm``) snapshots both open cleanly, move the unreadable
    files of the dropped rows aside (``.incomplete`` suffix), out of the name
    patterns of the snapshot readers, and return the helpfile
    truncated to that row. Each file moves to the first free name of
    ``<name>.incomplete``, ``<name>.incomplete.1``, ..., so no earlier file is
    overwritten. An unreadable snapshot file recorded after the kept row, which
    no row backs, is moved aside in the same way (`_unreadable_orphans`). The
    readable files of the dropped rows stay under their names until every move
    is done, and are then deleted: the helpfile is truncated below their rows, so
    they can never back a resume and would otherwise be swept into the final
    data archive. The Zalmoxis structure copies of the dropped rows
    (``<time>_zalmoxis.dat``) are deleted with them, except a name the kept row
    shares, as is every stellar spectrum after that of the kept row
    (`_later_spectra`). Before an exception in the walk or the moves leaves (a check
    without an answer, no resumable row, a failed rename, an interrupt), every moved file
    is put back and nothing is deleted; a moved file keeps its ``.incomplete`` name when a new file
    took its name meanwhile or its rename back fails. A delete that fails raises its
    OSError after the moves and leaves the rest under their names, so the next resume drops
    the same rows and deletes them.

    Each half is probed with the candidate names for its writer. The interior
    name depends on the module: Aragog uses the sub-year form ``'884p700_int.nc'``
    and answers to the whole-year form ``'%.0f_int.nc'``, SPIDER uses the
    whole-year form ``'%.0f.json'``, and the dummy and boundary interiors write
    no snapshot at all (no interior constraint). The atmosphere half uses the
    sub-year form ``'884p700_atm.nc'`` and answers to the whole-year form
    ``'%.0f_atm.nc'``. See ``_interior_snapshot_names`` /
    ``_atm_snapshot_names``.

    The whole-year form keys the name on a whole year, so two rows less than a
    year apart that both use it derive the same filename and one overwrites the
    other; the sub-year form gives each such row a distinct file. Where the
    name alone cannot say which row a file belongs to, the recorded time inside
    the file decides. The interior writers store the time they wrote (a
    ``time`` variable in the netCDF, ``time_years`` in SPIDER's JSON), so where
    that is present it is what the row is matched against: a file left by a
    different step is not accepted as this row's half, and the walk continues
    past it. A file that carries no recorded time is accepted on its name.


    Parameters
    ----------
    output_dir : str
        Run output directory (contains ``data/``).
    hf_all : pd.DataFrame
        Full restored helpfile history.
    require_atm : bool, optional
        Whether an ``_atm.nc`` half is expected. False for the dummy
        atmosphere, which writes no atmosphere snapshot.
    interior_module : str, optional
        The active ``interior_energetics.module`` (``'aragog'``, ``'spider'``,
        ``'dummy'``, ``'boundary'``). Selects the interior filename
        convention; ``'dummy'`` and ``'boundary'`` write no interior snapshot
        so the interior half imposes no constraint.
    min_rows : int, optional
        Minimum history length after any rows are dropped.
    replay_impacts : bool, optional
        Whether accretion can replay a discarded impact.

    Returns
    -------
    tuple[pd.DataFrame, list[int]]
        The (possibly trimmed) helpfile and the ascending list of dropped
        snapshot times. The helpfile is returned unchanged and the list
        empty when the latest pair is complete and usable.

    Raises
    ------
    RuntimeError
        If no usable pair remains, the run cannot replay a giant impact,
        or dropping rows leaves fewer than ``min_rows`` rows.
    SnapshotCheckError
        The readability check of a file gives no answer.
    OSError
        A rename or a delete fails.
    """
    data_dir = os.path.join(output_dir, 'data')
    times = [float(t) for t in hf_all['Time'].to_numpy()]
    dropped: list[int] = []
    impacts: list[float] = []
    ledger = None
    archived = None
    if interior_module == 'aragog':
        ledger = hf_all.filter(['n_impacts_applied', 'M_accreted_rock']).to_numpy()
    moved: list[tuple[str, str, str | None]] = []  # (moved_to, original, where or None)
    claimed: set[str] = set()  # readable files of dropped rows, deleted once all moves are done
    keep_idx = None
    try:
        for i in range(len(times) - 1, -1, -1):
            t = times[i]
            int_paths = [
                os.path.join(data_dir, n) for n in _interior_snapshot_names(t, interior_module)
            ]
            atm_paths = (
                [os.path.join(data_dir, n) for n in _atm_snapshot_names(t)]
                if require_atm
                else []
            )
            landed = False
            if ledger is not None:
                current = ledger[i]
                previous = ledger[i - 1] if i else 0
                if not (np.isfinite(current) & (current >= previous) & (previous >= 0)).all():
                    raise RuntimeError(
                        'Invalid impact ledger. Check the impact count and rock mass.'
                    )
                landed = (current > previous).any()
            if impacts and not landed:
                if archived is None:
                    archived = archive.member_names(data_dir)
                stamp = format_subyear_time(t)
                names = [*int_paths, *atm_paths, stamp + '_zalmoxis.dat', stamp + '_orbit.nc']
                if wanted := archived.intersection(map(os.path.basename, names)):
                    archive.extract_names(data_dir, wanted)
            # No interior candidates: the module (dummy/boundary) writes no snapshot. A
            # file that records a different time is another step's, so it is not this
            # row's half however well its name fits.
            int_ok = (not int_paths) or any(
                p not in claimed and _snapshot_readable(p) and _snapshot_belongs_to(p, t)
                for p in int_paths
            )
            atm_ok = (not require_atm) or any(
                p not in claimed and _snapshot_readable(p) and _snapshot_belongs_to(p, t)
                for p in atm_paths
            )
            if landed:
                impacts.append(t)
            elif int_ok and atm_ok:
                keep_idx = i
                break
            # Quarantine unreadable halves now. Delete readable ones only after the walk.
            for p in int_paths + atm_paths:
                if not os.path.exists(p) or not _snapshot_belongs_to(p, t):
                    continue
                if _snapshot_readable(p):
                    claimed.add(p)
                else:
                    moved.append((_incomplete_name(p), p, None))
                    os.replace(p, moved[-1][0])
            dropped.append(int(t))
        if impacts and (keep_idx is None or keep_idx + 1 < min_rows):
            raise RuntimeError(
                f'At {impacts[-1]} yr the snapshot predates the impact re-melt. '
                f'No usable earlier snapshot with {min_rows} rows or more. Restart at 0 yr.'
            )
        if impacts and not replay_impacts:
            raise RuntimeError('Enable accretion to replay the giant impact on resume.')
        if keep_idx is None:
            raise RuntimeError(
                'No complete interior+atmosphere snapshot pair found in the '
                'helpfile history; cannot resume from disk.'
            )
        if dropped and keep_idx + 1 < min_rows:
            raise RuntimeError(
                'Simulation is too short to be resumed after dropping '
                'incomplete trailing snapshots'
            )
        kept_time = times[keep_idx]
        for path, kept_name in _unreadable_orphans(
            data_dir, kept_time, require_atm, interior_module
        ):
            where = 'under a name of the kept row' if kept_name else 'after the kept row'
            moved.append((_incomplete_name(path), path, where))
            os.replace(path, moved[-1][0])
    except BaseException:
        # Put back what was moved, so a later attempt (or manual recovery) still has the
        # files; the entry of a rename that failed names a file that never moved.
        for dst, original, _where in moved:
            if not os.path.lexists(dst):
                continue
            if os.path.lexists(original):
                log.warning(
                    'Resume: %s exists again; kept the moved file as %s',
                    os.path.basename(original),
                    os.path.basename(dst),
                )
                continue
            try:
                os.replace(dst, original)
            except OSError as exc:
                log.warning(
                    'Resume: could not put back %s (%s); it stays as %s',
                    os.path.basename(original),
                    exc,
                    os.path.basename(dst),
                )
        raise

    for dst, original, where in moved:
        if where is None:
            log.warning(
                'Resume: kept the unreadable snapshot %s of a dropped row as %s',
                os.path.basename(original),
                os.path.basename(dst),
            )
        else:
            log.warning(
                'Resume: moved the unreadable snapshot %s, written %s at t = %.6e yr, to %s',
                os.path.basename(original),
                where,
                kept_time,
                os.path.basename(dst),
            )
    # The helpfile is truncated below the dropped rows, so their readable files can never
    # back a resume; delete them so the final archive sweep does not pick them up.
    claimed.update(_later_spectra(data_dir, hf_all.iloc[keep_idx]))
    for path in sorted(claimed):
        safe_rm(path)
    if claimed:
        log.info('Resume: deleted %d readable file(s) written after the kept row', len(claimed))
    kept = format_subyear_time(kept_time)
    for name in {format_subyear_time(t) for t in times[keep_idx + 1 :]} - {kept}:
        # A dropped row's structure copy (Zalmoxis + Aragog) goes with its snapshot,
        # unless it shares the kept row's name (rows under 1e-3 yr apart).
        safe_rm(os.path.join(data_dir, name + '_zalmoxis.dat'))
        safe_rm(os.path.join(data_dir, name + '_orbit.nc'))
    if not dropped:
        return hf_all, []
    if impacts:
        years = ', '.join(map(str, reversed(impacts)))
        log.warning('Resume from %s yr to replay impacts at %s yr.', kept_time, years)
    else:
        log.warning('Resume at %s yr. Incomplete pairs at %s yr.', kept_time, sorted(dropped))
    return hf_all.iloc[: keep_idx + 1].reset_index(drop=True), sorted(dropped)


def variable_is_logarithmic(varname: str) -> bool:
    """Does this variable naturally vary across orders several of magnitude?

    This variable should also be positive-valued.

    Parameters
    ----------
    - varname (str): Name of variable.

    Returns
    ----------
    - out (bool): True if scales logarithmically.
    """

    # Linear-scaling is default behaviour
    out = False

    # Check specific variables
    if varname in (
        'P_surf',
        'P_surf_clim',
        'rho_obs',
        'p_obs',
        'p_xuv',
        'Time',
        'semimajorax',
        'eccentricity',
        'params.stop.time.maximum',
        'planet.elements.H_budget',
        'planet.elements.C_budget',
        'planet.elements.S_budget',
        'planet.elements.N_budget',
        'planet.elements.O_budget',
        'orbit.semimajoraxis',
        'atm_kg_per_mol',
    ):
        out = True

    # Check compositional variables
    elif '_vmr' in varname:
        out = True
    elif '_bar' in varname:
        out = True

    return out


def select_profile_plot_times(
    interior_times: list,
    nc_times: list,
    no_int_snapshots: bool,
    interior_rounds_to_year: bool = False,
) -> list:
    """Select the times at which to plot atmosphere/interior profiles.

    SPIDER names its JSON snapshots by the time rounded to a whole year, while the
    atmosphere snapshots keep the sub-year time. With `interior_rounds_to_year`, an
    atmosphere time t matches the interior snapshot that `read_jsons` opens for it,
    ``'%.0f' % t``, when it lies within half a year of it; of several atmosphere times
    that round to one interior snapshot, the nearest is kept. Otherwise the times must
    match exactly.

    Parameters
    ----------
    interior_times : list
        Interior snapshot times [yr] (empty for dummy/boundary interiors).
    nc_times : list
        Atmosphere ``*_atm.nc`` snapshot times [yr].
    no_int_snapshots : bool
        True when the interior module writes no per-time snapshot.
    interior_rounds_to_year : bool
        True when the interior snapshots are named by the time rounded to a year.

    Returns
    -------
    list
        Sorted list of atmosphere times [yr] at which profiles can be plotted.
    """
    if no_int_snapshots:
        return sorted(nc_times)
    if not interior_rounds_to_year:
        return sorted(set(interior_times) & set(nc_times))
    interior = {float(t) for t in interior_times}
    nearest = {}
    for t in set(nc_times):
        year = float('%.0f' % t)
        if year in interior and abs(t - year) < 0.5:
            if year not in nearest or abs(t - year) < abs(nearest[year] - year):
                nearest[year] = t
    return sorted(nearest.values())


def UpdatePlots(hf_all: pd.DataFrame, dirs: dict, config: Config, end=False, num_snapshots=7):
    """Update plots during runtime for analysis

    Calls various plotting functions which show information about the
    interior/atmosphere's energy and composition.

    Parameters
    ----------
    hf_all : pd.DataFrame
        Dataframe containing all the output data
    dirs : dict
        Dictionary of directories
    config : Config
        PROTEUS configuration object
    end : bool
        Is this function being called at the end of the simulation?
    num_snapshots : int
        Number of snapshots to include in each plot.
    """

    # Import utilities
    from proteus.atmos_clim.common import read_atmosphere_data
    from proteus.interior_energetics.wrapper import read_interior_data
    from proteus.observe.common import OBS_SOURCES
    from proteus.orbit.wrapper import read_tides_data

    # Import plotting functions
    from proteus.plot.cpl_atmosphere import plot_atmosphere
    from proteus.plot.cpl_bolometry import plot_bolometry
    from proteus.plot.cpl_chem_atmosphere import plot_chem_atmosphere
    from proteus.plot.cpl_emission import plot_emission
    from proteus.plot.cpl_escape import plot_escape
    from proteus.plot.cpl_fluxes_atmosphere import plot_fluxes_atmosphere
    from proteus.plot.cpl_fluxes_global import plot_fluxes_global
    from proteus.plot.cpl_global import plot_global
    from proteus.plot.cpl_interior import plot_interior
    from proteus.plot.cpl_interior_cmesh import plot_interior_cmesh
    from proteus.plot.cpl_observed import plot_observed
    from proteus.plot.cpl_orbit import (
        plot_lovenumber,
        plot_orbit,
        plot_orbit_system,
    )
    from proteus.plot.cpl_population import (
        plot_population_mass_radius,
        plot_population_time_density,
    )
    from proteus.plot.cpl_saturated import plot_saturated
    from proteus.plot.cpl_sflux import plot_sflux
    from proteus.plot.cpl_sflux_cross import plot_sflux_cross
    from proteus.plot.cpl_spectra import plot_spectra
    from proteus.plot.cpl_structure import plot_structure
    from proteus.plot.cpl_visual import plot_visual

    # Directories
    output_dir = dirs['output']
    fwl_dir = dirs['fwl']

    # Check model configuration
    dummy_atm = config.atmos_clim.module == 'dummy'
    # The dummy and boundary interiors write no per-time interior NetCDF
    # snapshot, so profile plots cannot intersect against interior times.
    no_int_snapshots = config.interior_energetics.module in ('dummy', 'boundary')
    agni = config.atmos_clim.module == 'agni'
    spider = config.interior_energetics.module == 'spider'
    aragog = config.interior_energetics.module == 'aragog'
    obliqua = config.orbit.module == 'obliqua'
    observed = bool(config.observe.module is not None)

    # Get all output times
    output_times = []
    plot_times = []
    if spider:
        from proteus.interior_energetics.spider import get_all_output_times

        output_times = get_all_output_times(output_dir)
    if aragog:
        from proteus.interior_energetics.aragog import get_all_output_times

        output_times = get_all_output_times(output_dir)

    # Global properties for all timesteps
    plot_global(hf_all, output_dir, config)

    # Elemental mass inventory
    plot_escape(hf_all, output_dir, plot_format=config.params.out.plot_fmt)

    # Condensate saturation; skipped unless atmodeller solved for a condensate
    plot_saturated(hf_all, output_dir, plot_format=config.params.out.plot_fmt)

    # Planet and satellite orbit parameters
    if (
        config.orbit.star_planet_model is not None
        or config.orbit.planet_satellite_model is not None
    ):
        plot_orbit(
            hf_all,
            output_dir,
            config.orbit.satellite.include_satellite,
            plot_format=config.params.out.plot_fmt,
        )
        plot_orbit_system(
            hf_all,
            output_dir,
            config.orbit.planet_satellite_model is not None,
            plot_format=config.params.out.plot_fmt,
        )

    # Which times do we have atmosphere data for?
    if not dummy_atm:
        ncs = glob.glob(os.path.join(output_dir, 'data', '*_atm.nc'))
        nc_times = [parse_subyear_time(f.split('/')[-1].split('_atm')[0]) for f in ncs]
        output_times = select_profile_plot_times(
            output_times, nc_times, no_int_snapshots, interior_rounds_to_year=spider
        )

    # Samples for plotting profiles
    if len(output_times) > 0:
        tmin = profile_sample_tmin(output_times)
        plot_times, _ = sample_times(output_times, num_snapshots, tmin=tmin)
        log.debug('Snapshots to plot:' + str(plot_times))

        # Interior profiles
        if not no_int_snapshots:
            int_data = read_interior_data(
                output_dir, config.interior_energetics.module, plot_times
            )
            plot_interior(
                output_dir,
                plot_times,
                int_data,
                config.interior_energetics.module,
                config.params.out.plot_fmt,
            )

        # Atmosphere profiles
        if not dummy_atm:
            atm_data = read_atmosphere_data(output_dir, plot_times)

            # Atmosphere temperature/height profiles
            plot_atmosphere(output_dir, plot_times, atm_data, config.params.out.plot_fmt)

            # Atmospheric chemistry
            plot_chem_atmosphere(
                output_dir,
                config.atmos_chem.module,
                plot_format=config.params.out.plot_fmt,
                plot_offchem=False,
            )

            # Atmosphere and interior, stacked radially
            if not no_int_snapshots:
                plot_structure(
                    hf_all,
                    output_dir,
                    plot_times,
                    int_data,
                    atm_data,
                    config.interior_energetics.module,
                    config.params.out.plot_fmt,
                )

            # Energy flux profiles
            plot_fluxes_atmosphere(output_dir, config.params.out.plot_fmt)

    # Lovenumber spectra for tidal dissipation
    if obliqua:
        # Which times do we have tides data for?
        ncs = glob.glob(os.path.join(output_dir, 'data', '*_obliqua.nc'))
        plot_times_obliqua = [int(f.split('/')[-1].split('_obliqua')[0]) for f in ncs]

        tide_data = read_tides_data(output_dir, 'obliqua', plot_times_obliqua)

        plot_lovenumber(
            output_dir=output_dir,
            times=plot_times_obliqua,
            data=tide_data,
            plot_format=config.params.out.plot_fmt,
        )

    # Only at the end of the simulation
    if end:
        # Global plot with linear-time axis
        plot_global(hf_all, output_dir, config, logt=False)

        # Energy flux balance
        plot_fluxes_global(hf_all, output_dir, config)

        # Bolometric observables
        plot_bolometry(hf_all, output_dir, plot_format=config.params.out.plot_fmt)

        # Spectral observables
        if observed:
            plot_spectra(output_dir, plot_format=config.params.out.plot_fmt)
        if observed and config.observe.noise == 'pandexo':
            pdx = config.observe.pandexo
            for source in OBS_SOURCES:
                plot_observed(
                    output_dir,
                    list(pdx.instruments),
                    plot_format=config.params.out.plot_fmt,
                    source=source,
                    n_occultations=pdx.n_occultations,
                )

        # Chemical profiles
        if not dummy_atm:
            plot_chem_atmosphere(
                output_dir, config.atmos_chem.module, plot_format=config.params.out.plot_fmt
            )
            atm_data = read_atmosphere_data(output_dir, plot_times)
            plot_fluxes_atmosphere(output_dir, config.params.out.plot_fmt)
            plot_atmosphere(output_dir, plot_times, atm_data, config.params.out.plot_fmt)

        # Visualise planet and star
        if agni:
            plot_visual(hf_all, output_dir, idx=-1, plot_format=config.params.out.plot_fmt)

        # Check that the simulation ran for long enough to make useful plots
        if len(hf_all['Time']) >= 3:
            plot_population_mass_radius(hf_all, output_dir, fwl_dir, config.params.out.plot_fmt)
            plot_population_time_density(
                hf_all, output_dir, fwl_dir, config.params.out.plot_fmt
            )

            plt_modern = bool(config.star.module == 'mors')
            if plt_modern:
                modern_age = config.star.mors.age_now * 1e9
            else:
                modern_age = -1
            plot_sflux(
                output_dir, plt_modern=plt_modern, plot_format=config.params.out.plot_fmt
            )
            plot_sflux_cross(
                output_dir, modern_age=modern_age, plot_format=config.params.out.plot_fmt
            )

            if plot_times and not no_int_snapshots:
                plot_interior_cmesh(
                    output_dir,
                    plot_times,
                    int_data,
                    config.interior_energetics.module,
                    plot_format=config.params.out.plot_fmt,
                )

            if plot_times and not dummy_atm:
                plot_emission(output_dir, plot_times, plot_format=config.params.out.plot_fmt)

    # Close all figures
    plt.close('all')


def remove_excess_files(outdir: str, rm_spectralfiles: bool = False):
    """Remove excess files from the output directory

    Parameters
    ----------
    outdir: str
        Path to the simulation's output directory
    rm_spectralfiles: bool
        Whether to remove spectral files
    """

    # Files to remove, relative to outdir
    rm_paths = ['agni_recent.log', 'data/.spider_tmp', LOCKFILE_NAME]

    # Remove spectral files if requested
    if rm_spectralfiles:
        rm_paths.append('runtime.sf')
        rm_paths.append('runtime.sf_k')

    # Loop over files
    for f in rm_paths:
        f = os.path.join(outdir, f)

        # Remove the file
        log.debug(f'Removing {f}')
        safe_rm(f)


def get_output_root(root_dir: str) -> str:
    """Resolve the root directory under which per-run output is written.

    Defaults to ``<root_dir>/output``, keeping output alongside the code.
    If the ``PROTEUS_OUTPUT_PATH`` environment variable is set to a
    non-empty value, that path is used instead, so simulation output can be
    relocated off the code tree (for example onto scratch storage on a
    cluster, or to run several checkouts against a shared output area). A
    value that is empty or only whitespace is treated as unset. User (``~``)
    and environment-variable references in the value are expanded; an
    absolute path is recommended, since a relative value is resolved against
    the current working directory each time the paths are queried.

    Parameters
    ----------
    root_dir : str
        The PROTEUS installation root directory.

    Returns
    -------
    str
        The output root directory.
    """
    env_value = os.environ.get('PROTEUS_OUTPUT_PATH')
    if env_value is None or not env_value.strip():
        return os.path.join(root_dir, 'output')
    return os.path.expanduser(os.path.expandvars(env_value))


def get_proteus_directories(outdir='_unset') -> dict[str, str]:
    """Create dict of proteus directories from root dir.

    Parameters
    ----------
    outdir : str
        Name of the simulation's output directory

    Returns
    -------
    dirs : dict[str, str]
        Proteus directories dict
    """
    root_dir = get_proteus_dir()
    output_root = get_output_root(root_dir)

    return {
        'proteus': root_dir,
        'agni': os.path.join(root_dir, 'AGNI'),
        'lovepy': os.path.join(root_dir, 'lovepy'),
        'obliqua': os.path.join(root_dir, 'Obliqua'),
        'input': os.path.join(root_dir, 'input'),
        'spider': os.path.join(root_dir, 'SPIDER'),
        'aragog': os.path.join(root_dir, 'aragog'),
        'zalmoxis': os.path.join(root_dir, 'Zalmoxis'),
        'vulcan': os.path.join(root_dir, 'VULCAN'),
        'tools': os.path.join(root_dir, 'tools'),
        'utils': os.path.join(root_dir, 'src', 'proteus', 'utils'),
        'output': os.path.join(output_root, outdir),
        'output/data': os.path.join(output_root, outdir, 'data'),
        'output/observe': os.path.join(output_root, outdir, 'observe'),
        'output/offchem': os.path.join(output_root, outdir, 'offchem'),
        'output/plots': os.path.join(output_root, outdir, 'plots'),
        'temp': os.path.join(output_root, outdir),
    }


def set_directories(config: Config) -> dict[str, str]:
    """Set directories dictionary

    Sets paths to the required directories, based on the configuration provided
    by the options dictionary.

    Parameters
    ----------
    config : Config
        PROTEUS options dictionary

    Returns
    ----------
    dirs : dict
        Dictionary of paths to important directories
    """
    # Resolve 'auto' path to a timestamped unique name.
    # Note: this mutates config.params.out.path so that Config.write()
    # records the resolved name in init_coupler.toml (intentional).
    outdir = config.params.out.path
    if outdir == 'auto':
        import secrets
        from datetime import datetime

        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        suffix = secrets.token_hex(2)  # 4 hex chars
        outdir = f'run_{stamp}_{suffix}'
        config.params.out.path = outdir
        log.debug('Auto output path: %s', outdir)

    dirs = get_proteus_directories(outdir=outdir)

    # FWL data folder
    if os.environ.get('FWL_DATA') is None:
        raise EnvironmentError(
            'The FWL_DATA environment variable has not been set. '
            'See https://proteus-framework.org/PROTEUS/How-to/installation.html'
        )
    else:
        dirs['fwl'] = os.environ.get('FWL_DATA')

    # SOCRATES directory
    if config.atmos_clim.module in ('janus', 'agni'):
        # needed for atmosphere models 0 and 1

        if os.environ.get('RAD_DIR') is None:
            raise EnvironmentError(
                'The RAD_DIR environment variable has not been set (required by AGNI/JANUS). '
                'See https://proteus-framework.org/PROTEUS/How-to/installation.html'
            )
        else:
            dirs['rad'] = os.environ.get('RAD_DIR')

    # Get abspaths
    for key in dirs.keys():
        dirs[key] = os.path.abspath(dirs[key]) + '/'

    return dirs
