from __future__ import annotations

import functools
import logging
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Callable, Mapping
from datetime import datetime
from operator import attrgetter
from pathlib import Path

import numpy as np

# juliacall has to load before torch does. Nothing here imports torch, but the
# inference scheme brings it into the same process later, and the two clash if
# torch wins the race.
# see issue here: https://github.com/pytorch/pytorch/issues/78829
from juliacall import Main  # noqa: F401

import proteus.utils.archive as archive
from proteus.config import (
    UnknownConfigKeyError,
    find_key_problems,
    format_orphan_message,
    none_warning,
    read_config,
    read_config_object,
    structure_config,
)
from proteus.grid.summarise import status_category
from proteus.interior_struct.common import solvus_radius, warn_dry_gravity
from proteus.utils.constants import noble_gases, vap_list, vol_list
from proteus.utils.helper import (
    STATUS_MISSING,
    CleanDir,
    PrintHalfSeparator,
    PrintSeparator,
    ReadStatus,
    UpdateStatusfile,
    is_write_snapshot,
    multiple,
)
from proteus.utils.julia_env import (
    exit_if_stopped,
    register_status_hook,
    run_was_stopped,
    sigterm_held,
)
from proteus.utils.logs import (
    GetCurrentLogfileIndex,
    GetLogfilePath,
    setup_logger,
)
from proteus.utils.solve_outcomes import (
    check_outcomes,
    reset_outcomes,
    restore_fail_counts,
    summarise_outcomes,
)


def _timing_enabled(environ: Mapping[str, str]) -> bool:
    """Whether an environment asks for the [INIT_TIMING] and [IT_TIMING] log lines.

    Parameters
    ----------
    environ : Mapping[str, str]
        Environment variables, such as ``os.environ``.

    Returns
    -------
    bool
        True when ``PROTEUS_TIMING`` is 1, true, yes or on, in any case.
    """
    return environ.get('PROTEUS_TIMING', '').lower() in ('1', 'true', 'yes', 'on')


# Read once, when this module is imported; a test re-executes this file to check it
_IT_TIMING_ENABLED = _timing_enabled(os.environ)

# Consecutive iterations without a converged atmosphere after which a run ends,
# whatever the interior is doing, and always above the streak the atmosphere
# wrapper reports at error level. Sized on 27 stalled GJ 9827 d cases as they
# stood on 2026-08-08: deepest recovered streak 126, deepest open streak 233,
# which never converged. This clears the recovery and stays under the open one.
ATMOS_STALL_MAX = 150

# Consecutive iterations of a failed atmosphere solve on an interior that has
# not moved, after which a run ends. Much shorter than the cap above, because
# neither side of the coupling can leave that state on its own.
AGNI_DEADLOCK_MAX = 3


def _check_resume_oxygen(start):
    """Refuse a change of oxygen law before the run can overwrite its saved status."""

    @functools.wraps(start)
    def wrapper(self, **kwargs):
        if kwargs.get('resume', False):
            from proteus.outgas.fo2_start import check_resume_oxygen

            check_resume_oxygen(self.config, self.config_path, self.directories['output'])
        return start(self, **kwargs)

    return wrapper


def _status_on_exit(start):
    """Record why ``start`` stopped when it raises, so the run does not read as running:
    25 for a stop (`run_was_stopped`: an interrupt, a requested exit or SIGTERM), 20 for any
    other error. When the exception is not itself a stop, a stop that a solver dropped or
    that came during this write then ends the process with 128 + signal. Only a running
    status is replaced: a stop code the raise site wrote is kept, and a check that stops
    the run before its first status leaves the output folder alone."""

    @functools.wraps(start)
    def wrapper(self, *args, **kwargs):
        register_status_hook(self.directories['output'])
        try:
            return start(self, *args, **kwargs)
        except BaseException as exc:
            with sigterm_held():
                if ReadStatus(self.directories['output']) in (0, 1):
                    UpdateStatusfile(self.directories, 25 if run_was_stopped(exc) else 20)
            if not isinstance(exc, (KeyboardInterrupt, SystemExit)):
                exit_if_stopped()
            raise

    return wrapper


def _run_temp_dir(start):
    """Give ``start`` its own temporary folder as ``directories['temp']`` and remove it after.

    The folder comes from `tempfile.mkdtemp` under ``$TMPDIR``, so runs sharing
    a node never collide and other users cannot read it. It is removed whether
    the run ends or fails. With DEBUG logging the output folder is used and kept.
    After the run, ``directories['temp']`` is the output folder, as outside a run.
    """

    @functools.wraps(start)
    def wrapper(self, *args, **kwargs):
        if self.config.params.out.logging == 'DEBUG':
            return start(self, *args, **kwargs)

        log = logging.getLogger('fwl.' + __name__)
        temp = tempfile.mkdtemp(prefix='proteus_')
        self.directories['temp'] = temp + '/'
        try:
            return start(self, *args, **kwargs)
        except BaseException as exc:
            clean_exit = isinstance(exc, SystemExit) and not exc.code
            if not clean_exit and os.path.isdir(temp) and os.listdir(temp):
                log.warning(
                    f'Removing temporary files in {temp}; set params.out.logging = '
                    "'DEBUG' to keep them in the output folder"
                )
            raise
        finally:
            self.directories['temp'] = self.directories['output']
            try:
                shutil.rmtree(temp)
            except OSError as exc:
                log.warning(f'Could not remove temporary folder {temp}: {exc}')

    return wrapper


def _restored_crystallization(hf_all, phi_crit: float, remelt_mode: str) -> bool:
    """Crystallization latch of a resumed run, rebuilt from its helpfile rows.

    A row with Phi_global <= phi_crit sets the latch. An impact row (accreted rock
    rises) holds the state after the re-melt and never sets it; it keeps a latch set
    before it only as ``accretion.wrapper.remelt_keeps_latch`` decides for its
    f_remelt under ``remelt = 'computed'``. A 'full' run clears it at every impact.
    A row holds the largest f of its impacts and Phi_global after the last one, so the
    rebuilt latch agrees with the live run when Phi_global does not drop between them.
    """
    from proteus.accretion.wrapper import remelt_keeps_latch

    phi = hf_all.get('Phi_global')
    if phi is None:
        return False
    accreted = hf_all.get('M_accreted_rock')
    impact = (accreted.diff() > 0.0).to_numpy() if accreted is not None else [False] * len(phi)
    f_col = hf_all.get('f_remelt') if remelt_mode == 'computed' else None
    latched = False
    for i, p in enumerate(phi.to_numpy()):
        if impact[i]:
            f = 1.0 if f_col is None else float(f_col.iloc[i])
            latched = bool(latched and remelt_keeps_latch(f, p, phi_crit))
        elif p <= phi_crit:
            latched = True
    return latched


# Helpfile keys of the time [yr], T_magma [K] and Phi_global of the last structure update
_STRUCT_REF_KEYS = ('struct_ref_time', 'struct_ref_T_magma', 'struct_ref_Phi')


class Proteus:
    # Warning on settings that the config file gives as "none", logged when a run starts
    none_warning = ''

    def __init__(self, *, config_path: Path | str) -> None:
        # Read and parse configuration file. Keys the schema cannot accept are
        # collected here but reported further down: resolving the output
        # directory needs a structured config, and the refusal is recorded in a
        # status file under that directory.
        self.config_path = config_path

        # The keys are checked before the config is structured, because a
        # misspelling is usually what makes a value fail validation and is the
        # more useful of the two to report. This reads the raw TOML itself and
        # structures it separately, rather than going through the checked
        # loader, so that a refusal can still be recorded under the output
        # directory named inside the file. It applies only when the path
        # resolves to a file: a caller that substitutes the loader supplies the
        # parsed config by other means and leaves nothing here to read.
        orphans: list[str] = []
        mistyped: list[str] = []
        raw: dict | None = None
        if os.path.isfile(config_path):
            raw = read_config(config_path)
            orphans, mistyped = find_key_problems(raw)
        orphan_error = (
            format_orphan_message(orphans, config_path, mistyped)
            if orphans or mistyped
            else None
        )

        try:
            self.config = (
                structure_config(raw, config_path)
                if raw is not None
                else read_config_object(config_path)
            )
        except ValueError as exc:
            # An unrecognised key is reported first because it is often what
            # made the rest of the file fail, but the other complaint is kept
            # alongside it: it may name a missing package or an unreadable
            # path, which the key on its own does not explain. There is no
            # output directory to record this in, since resolving one needs the
            # config that just failed to structure.
            if orphan_error:
                raise UnknownConfigKeyError(
                    f'{orphan_error}\nLoading the file also reported:\n{exc}'
                ) from None
            raise

        # Setup directories dictionary
        self.directories: dict = None  # Directories dictionary
        try:
            self.init_directories()
        except Exception as exc:
            # Resolving the directories needs a configured environment, so it
            # can fail for reasons of its own. A key already found unrecognised
            # is reported alongside that failure rather than dropped: someone
            # setting up for the first time can easily have both, and being
            # told only about the environment hides the typo until the next
            # attempt.
            if orphan_error:
                raise UnknownConfigKeyError(
                    f'{orphan_error}\nResolving the output directory also failed:\n{exc}'
                ) from None
            raise

        # Reject unrecognised keys now that the failure can be recorded. A finished run
        # keeps its status: the plot and archive commands read its stored config again.
        if orphan_error:
            status = status_category(ReadStatus(self.directories['output']))
            if status not in ('Completed', 'Error'):
                UpdateStatusfile(self.directories, 20)
            raise UnknownConfigKeyError(orphan_error)
        if raw is not None:
            self.none_warning = none_warning(raw, self.config, config_path)

        # Helpfile variables for the current iteration
        self.hf_row = None

        # Helpfile variables from all previous iterations
        self.hf_all = None

        # Caps on the two abort paths. Fixed for the run rather than reset per
        # start, unlike the counters they are compared with. The stall cap is a
        # stop criterion like the seven beside it, so the config carries it and
        # the constant is only the default that config field already holds.
        stall_cfg = getattr(self.config.params.stop, 'stall', None)
        self.atmos_stall_enabled = True if stall_cfg is None else bool(stall_cfg.enabled)
        self.atmos_stall_max = ATMOS_STALL_MAX if stall_cfg is None else int(stall_cfg.maximum)
        self.agni_deadlock_max = AGNI_DEADLOCK_MAX

        # Loop counters
        self.init_stage = False
        self.loops = None

        # Whether the one-time callable-representation structure baseline has
        # been solved (set once at the init/evolution boundary, see main loop)
        self._baseline_structure_done = False

        # Whether row 0 has been checked for a second start under the gas mass of the shell
        self._shell_start_checked = False

        # Interior
        self.interior_o = None  # Interior object from interior/common.py

        # Atmosphere
        self.atmos_o = None  # Atmosphere object from atmos_clim/common.py

        # Orbit and tides
        self.tides_o = None  # Orbit/tides object from orbit/common.py

        # Model has finished?
        self.finished_prev = False  # Satisfied termination in prev iteration
        self.finished_both = False  # Satisfied termination in current and previous
        self.desiccated = False  # Entire volatile inventory has been lost
        self.dry_gravity_warned = False  # warn_dry_gravity has logged its warning
        self.flat_layer_warned = False  # warn_flat_layer has logged its warning
        self.crystallized = (
            False  # Mantle solidified, outgassing stopped but evolution continues
        )
        self.lid_sealed = False  # A crust holds the melt inventory (outgas.lid_seal)
        self.o_trace_stop = False  # The solve found the trace O budget spent (status 19)
        self.lockfile = '/tmp/none'  # Path to keepalive file

        # Default values for mors.spada cases
        self.star_props = None
        self.star_struct = None

        # Default values for mors.baraffe cases
        self.stellar_track = None
        self.star_modern_fl = None
        self.star_modern_wl = None

        # Stellar spectrum (wavelengths, fluxes)
        self.star_wl = None
        self.star_fl = None

        # Giant impacts scheduled for this run, empty when accretion is off
        self.impact_events: list = []

    def _get_initial_tmagma(self) -> float:
        """Get the initial surface temperature from the solver config.

        Returns
        -------
        float
            Initial magma ocean surface temperature [K].
        """
        return float(self.config.planet.tsurf_init)

    def _outgas_under_the_column(self, weight: float = 1.0) -> None:
        """Exchange the volatiles, with the surface pressure at which the last column holds the gas.

        The first solve takes the factor of the row before, or the share ``weight`` of its change.
        It gives the gas mass, and the last converged column then gives the factor at the pressure
        of that mass (:func:`proteus.outgas.mass_factor.find_mass_factor`). Each further solve
        starts from the row before the outgassing, so a leak or a loss enters the row once.

        Where no pressure fits, or the chemistry of a further solve fails, the row goes back to
        its first solve and is marked with ``atm_mass_unsettled``. Where the chemistry of a row
        fails at the new factor itself, the row takes the factor in use before, without a search.
        """
        from proteus.outgas.mass_factor import (
            MAX_SEARCHES,
            SEARCH_TOL,
            column_factor,
            find_mass_factor,
            flat_layer_reason,
            has_search,
            next_factor,
        )

        log = logging.getLogger('fwl.' + __name__)
        start, was_sealed = dict(self.hf_row), self.lid_sealed

        def solve_from_start(**factor):
            self.hf_row.clear()
            self.hf_row.update(start)
            self.lid_sealed = was_sealed
            self._run_outgassing(**factor)

        change = column_factor(self.config, start) / (start.get('atm_mass_factor_used') or 1.0)
        tried, factor, failure = [], None, ''
        if weight < 1.0 or flat_layer_reason(self.config) or abs(change - 1.0) <= SEARCH_TOL:
            self._run_outgassing(weight)
        elif not self._try_outgassing(lambda: self._run_outgassing(weight)):
            failure = 'The chemistry fails at the factor of the last column'
            solve_from_start(weight=0.0)
        for solves in range(0 if failure else MAX_SEARCHES + 1):
            factor = find_mass_factor(self.config, self.hf_row, self.atmos_o.shell_profile)
            if factor is None:
                break
            # A row whose next column fails keeps the factor that the last column needs
            self.hf_row['atm_mass_factor'] = factor
            used = self.hf_row['atm_mass_factor_used']
            tried.append((used, factor))
            miss = used / factor - 1.0
            if abs(miss) <= SEARCH_TOL or solves == MAX_SEARCHES:
                break
            new = next_factor(tried)
            if not self._try_outgassing(lambda: solve_from_start(factor=new)):
                factor, failure = None, 'The chemistry fails at a pressure of the search'
                break
        if factor is None and tried:
            solve_from_start(weight=weight)
        profile = self.atmos_o.shell_profile
        if factor is None and not failure and has_search(self.config, self.hf_row, profile):
            failure = 'No pressure of the last column fits the gas'
        self.hf_row['atm_mass_unsettled'] = float(bool(failure))
        if failure:
            log.warning(
                '%s: this outgassing step ends at the mass factor %.4f',
                failure,
                self.hf_row['atm_mass_factor_used'],
            )
        elif factor is not None and abs(miss) > SEARCH_TOL:
            log.warning(
                'The gas mass is %+.2f %% off the last column after %d outgassing solves',
                100.0 * miss,
                MAX_SEARCHES + 1,
            )

    def _try_outgassing(self, solve: Callable[[], None]) -> bool:
        """Run ``solve``, an outgassing step that the row can do without.

        Returns False where its chemistry has no solution. The status file then gets back the
        status of before, as CALLIOPE writes an error status. Every other error ends the run.
        """
        from proteus.outgas.common import ChemistryFailed

        output = self.directories.get('output')
        status = ReadStatus(output) if output else STATUS_MISSING
        try:
            solve()
        except ChemistryFailed as exc:
            exit_if_stopped()
            logging.getLogger('fwl.' + __name__).warning(
                'The chemistry has no solution at the mass factor %.4f. The row goes back to '
                'another factor (%s)',
                self.hf_row['atm_mass_factor_used'],
                exc,
            )
            if status != STATUS_MISSING:
                UpdateStatusfile(self.directories, status)
            return False
        return True

    def _run_outgassing(self, weight: float = 1.0, factor: float | None = None) -> None:
        """Exchange the volatiles of the row between the mantle and the atmosphere.

        ``weight`` is the share of a new gas mass factor that the row takes, and ``factor`` one
        in place of that of the last column
        (:func:`proteus.outgas.mass_factor.update_mass_factor`).

        Raises
        ------
        OxygenTraceSpent
            If the oxygen budget of the solve is spent.
        ChemistryFailed
            If the chemistry has no solution.
        """
        from proteus.outgas.fo2_start import seed_due
        from proteus.outgas.lid_seal import run_lid_seal_step, seal_enabled
        from proteus.outgas.mass_factor import update_mass_factor
        from proteus.outgas.wrapper import (
            calc_target_elemental_inventories,
            check_desiccation,
            run_crystallized,
            run_desiccated,
            run_outgassing_and_vapourisation,
        )

        update_mass_factor(
            self.config, self.hf_row, initial=self.init_stage, weight=weight, factor=factor
        )
        o_seed_due = seed_due(self.config, self.hf_row)  # row 0, or a new factor

        # Recalculate mass targets during init phase, since these will be adjusted
        #    depending on the true melt fraction and T_magma found by SPIDER at runtime.
        if self.init_stage:
            calc_target_elemental_inventories(self.directories, self.config, self.hf_row)

        else:
            # Check crystallization under equilibrium melting curves.
            # Defer evaluation on an impact step while the mantle relaxes.
            self._check_crystallization()

            # Check desiccation (can happen even if crystallized, via escape)
            if not self.desiccated:
                self.desiccated = check_desiccation(self.config, self.hf_row)

        # Handle volatile exchange
        logging.getLogger('fwl.' + __name__).info('Solving for atmosphere composition...')
        self.hf_row['outgas_called'] = 0.0  # 1 once run_outgassing runs a solve
        if self.desiccated:
            # no volatiles
            run_desiccated(self.directories, self.config, self.hf_row, self.init_stage)
            self.lid_sealed = False

        elif self.crystallized:
            # post solidification
            run_crystallized(self.config, self.hf_row, self.interior_o.dt)

        elif seal_enabled(self.config):
            self.lid_sealed = run_lid_seal_step(
                self.directories,
                self.config,
                self.hf_row,
                self.interior_o,
                self.lid_sealed,
                hf_all=self.hf_all,
                first_iter=self.init_stage,
                init_stage=self.init_stage,
                dt=self.interior_o.dt,
            )

        else:
            run_outgassing_and_vapourisation(
                self.directories, self.config, self.hf_row, self.init_stage
            )

        self._close_outgassing(o_seed_due)

    def _close_outgassing(self, o_seed_due: bool) -> None:
        """Fit the planet to the gas of an outgassing solve: masses, checks and surface skin.

        ``o_seed_due`` says that the solve seeded the oxygen budget, which each trial of the
        dummy structure then makes again.
        """
        from proteus.atmos_clim.surface_skin import update_surface_skin
        from proteus.interior_energetics.wrapper import update_planet_mass
        from proteus.orbit.wrapper import refresh_mass_dependent_orbit
        from proteus.outgas.lid_seal import seal_enabled
        from proteus.outgas.trapping import derived_total_elements, trapping_active
        from proteus.outgas.wrapper import (
            calc_target_elemental_inventories,
            run_outgassing_and_vapourisation,
        )
        from proteus.utils.coupler import (
            assert_mass_conservation,
            assert_surface_pressure_consistency,
        )

        # The dummy interior holds the planet mass less the inventory this loop sets
        dummy_init = self.init_stage and self.config.interior_struct.module == 'dummy'
        if dummy_init:
            import proteus.interior_struct.dummy as dummy_struct

            def _inventory():
                if o_seed_due:  # the outgassing seeds O anew with each trial
                    self.hf_row['O_kg_seed'] = 0.0
                calc_target_elemental_inventories(self.directories, self.config, self.hf_row)
                run_outgassing_and_vapourisation(
                    self.directories, self.config, self.hf_row, True
                )

            m_mantle_trial = float(self.hf_row['M_mantle'])
            dummy_struct.equilibrate_dummy_structure(
                self.config,
                self.hf_row,
                self.directories['output'],
                _inventory,
                num_spider_nodes=self._spider_mesh_nodes(),
            )
            # The interior and orbit steps of this loop ran on the trial structure
            dummy_struct.rescale_mantle_split(self.hf_row, m_mantle_trial)
            refresh_mass_dependent_orbit(self.hf_row, self.config)

        # Add mass of total tracked element mass (M_ele) to total mass of mantle+core
        update_planet_mass(self.hf_row)
        if dummy_init:
            dummy_struct.check_planet_mass(self.config, self.hf_row)

        # Rock vapour enters M_atm without leaving the interior, a simplification: only the
        # species sum is then a hard check, and a larger excess of M_atm warns.
        assert_mass_conservation(
            self.hf_row,
            require_atm_le_planet=not self.config.outgas.vapourise,
            check_element_closure=trapping_active(self.config)
            or (seal_enabled(self.config) and not self.desiccated),
            derived_elements=derived_total_elements(self.config),
            closure_rtol=self.config.outgas.solver_rtol,
        )

        # P_surf = P_vol + P_vap: catches a step that sets P_surf without its partial pressures
        assert_surface_pressure_consistency(self.config, self.hf_row)

        if not self.dry_gravity_warned:
            self.dry_gravity_warned = warn_dry_gravity(self.config, self.hf_row)

        # Conductive skin for the atmosphere step, from the condensates just solved for
        update_surface_skin(self.config, self.hf_row)

    def _spider_mesh_nodes(self) -> int:
        """Number of nodes of the SPIDER mesh file that a structure solve writes, 0 for none."""
        from proteus.interior_energetics.wrapper import get_nlevb

        spider = self.config.interior_energetics.module == 'spider'
        return get_nlevb(self.config) if spider else 0

    def _new_interior(self):
        """Interior object of a run, without a solver state."""
        from proteus.interior_energetics.common import Interior_t
        from proteus.interior_energetics.wrapper import get_nlevb

        spider = self.config.interior_energetics.module == 'spider'
        return Interior_t(
            get_nlevb(self.config),
            spider_dir=self.directories['spider'] if spider else None,
            eos_dir=self.config.interior_struct.eos_dir,
        )

    def _has_start_loop(self) -> bool:
        """Whether the run brings its start structure and gas into balance before row 0."""
        struct = self.config.interior_struct
        return bool(struct.module == 'zalmoxis' and struct.zalmoxis.equilibrate_init)

    def _equilibrate_start(self) -> None:
        """Bring the start structure and its gas into balance (:meth:`_has_start_loop`)."""
        from proteus.interior_energetics.wrapper import equilibrate_initial_state

        equilibrate_initial_state(
            self.directories, self.config, self.hf_row, self.directories['output']
        )
        self.hf_row['struct_ref_T_magma'] = self.hf_row['T_magma']
        self.hf_row['struct_ref_Phi'] = self.hf_row['Phi_global']

    def _repeat_start(self, before: dict) -> bool:
        """Start again under the gas mass of the shell; return whether row 0 is solved again.

        The start loop runs before any atmosphere column exists, with the gas mass of a flat
        layer. When the mass factor of row 0 moves the pressure by more than the tolerance of
        that loop, the loop runs once more with this factor. The interior then gets its initial
        state on the new structure. A giant impact in row 0 changed the planet and is not
        applied twice: that run keeps its first start. So does a run whose first column or first
        pass did not converge: it takes the factor in a later row, which goes on from the row
        before it. Both get a warning.

        Parameters
        ----------
        before : dict
            Row 0 before its outgassing, with the XUV level that its columns are asked for.
        """
        from proteus.outgas.mass_factor import start_check_done

        if self._shell_start_checked or not self._has_start_loop():
            return False
        tol = self.config.interior_struct.zalmoxis.equilibrate_tol
        self._shell_start_checked = start_check_done(self.hf_row, tol)
        factor = self.hf_row['atm_mass_factor_used']
        if not self._shell_start_checked or abs(factor - 1.0) <= tol:
            return False
        log = logging.getLogger('fwl.' + __name__)
        reason = ''
        if self.loops['total'] > 0:
            reason = f'The gas took the mass of the shell only in row {self.loops["total"]}'
        elif self.hf_row['n_impacts_applied'] > 0:
            reason = 'A giant impact hit in row 0'
        if reason:
            log.warning(
                '%s: the run keeps the start structure under a flat layer of gas (mass factor '
                'of the shell %.3f)',
                reason,
                factor,
            )
            return False
        # Row 0 took its time step already: the start loop and row 0 begin at 0 yr again
        self.hf_row['age_star'] -= self.hf_row['Time']
        self.hf_row['Time'] = 0.0
        self.hf_row |= {'p_xuv': before['p_xuv'], 'R_xuv': before['R_xuv']}
        del self.hf_row['_Phi_global_prev']  # the new start has no interior step before it
        self._equilibrate_start()
        self.interior_o = self._new_interior()
        self.interior_o.ic = 1
        log.info(
            'Row 0 starts again on the structure under the shell (mass factor %.3f)', factor
        )
        return True

    def _solve_atmosphere(self, update_stellar_spectrum: bool) -> None:
        """Solve the atmosphere column of the row, above the solvus where there is one.

        It writes no file: the row can still drop this column (:meth:`_repeat_gas_and_column`).
        """
        from proteus.atmos_clim import run_atmosphere

        # With global_miscibility the column starts at the solvus (binodal surface), not at the
        # magma ocean: AGNI reads these values of the row, which go back after the solve.
        saved = {}
        R_sol = solvus_radius(
            self.config,
            self.hf_row.get('R_solvus'),
            self.hf_row['R_int'],
            R_inner=self.hf_row.get('R_core') or 0.0,
        )
        if R_sol is not None:
            at_solvus = {
                'T_surf': self.hf_row['T_solvus'],
                'T_magma': self.hf_row['T_solvus'],
                'P_surf': self.hf_row['P_solvus'] * 1e-5,  # Pa -> bar
                'R_int': R_sol,
            }
            saved = {key: self.hf_row[key] for key in at_solvus}
            self.hf_row.update(at_solvus)

        try:
            run_atmosphere(
                self.atmos_o,
                self.config,
                self.directories,
                self.loops,
                self.star_wl,
                self.star_fl,
                update_stellar_spectrum,
                self.hf_all,
                self.hf_row,
                write_data=False,
            )
        finally:
            # Also when the atmosphere step raises, no caught exception leaves the
            # row in the solvus frame for the rest of the iteration.
            self.hf_row.update(saved)
        if saved:  # a column above the solvus does not start at the surface pressure
            self.atmos_o.shell_profile = None

    def _repeat_gas_and_column(self, start: dict, was_sealed: bool) -> bool:
        """Solve the gas and the atmosphere column of this row again with a new mass factor.

        The pass starts from the row before its outgassing, so that the leak of a sealed crust,
        the escape from a frozen mantle and the XUV level of the escape step enter the row once.
        A pass is dropped when its first chemistry solve has no solution or its column does not
        converge: the row, the atmosphere and the files of a dummy structure go back to the state
        before the pass.

        Parameters
        ----------
        start : dict
            Row before the outgassing of this iteration.
        was_sealed : bool
            Whether the crust was sealed then.

        Returns
        -------
        bool
            Whether the pass gave a converged column.
        """
        from proteus.atmos_clim.agni import keep_column, restore_column
        from proteus.outgas.mass_factor import PASS_WEIGHT

        row, sealed, column = dict(self.hf_row), self.lid_sealed, keep_column(self.atmos_o)
        # The last column gives the factor and the guess of the surface temperature
        self.hf_row.clear()
        self.hf_row.update(start)
        for key in ('atm_mass_factor', 'atm_mass_factor_used', 'atm_extended', 'T_surf'):
            self.hf_row[key] = row[key]
        self.lid_sealed = was_sealed
        if self._try_outgassing(lambda: self._outgas_under_the_column(PASS_WEIGHT)):
            self._solve_atmosphere(update_stellar_spectrum=False)
            if self.atmos_o.converged:
                return True
        self.hf_row.clear()
        self.hf_row.update(row)
        self.lid_sealed = sealed
        restore_column(self.atmos_o, column)
        if self.init_stage and self.config.interior_struct.module == 'dummy':
            from proteus.interior_struct.dummy import solve_dummy_structure

            solve_dummy_structure(  # writes the files of the row again
                self.config,
                dict(row),
                self.directories['output'],
                self._spider_mesh_nodes(),
                mass=row['M_int_struct'],
                check_range=False,
            )
        return False

    def _check_atmosphere_deadlock(self) -> None:
        """Detect and abort on an atmosphere-interior coupling deadlock.

        Behaviour:

        - If the most recent atmosphere solve converged, reset
          ``agni_deadlock_count`` to 0.
        - If the solve did not converge AND the interior state has not
          moved (bit-exact ``T_magma`` and ``Phi_global``; relative
          ``F_atm`` change below 1e-6) since the previous committed
          row, increment the counter.
        - If the solve did not converge but the interior IS moving,
          reset the counter (transient non-convergence, not a
          deadlock).
        - When the counter reaches ``agni_deadlock_max``, write
          status code 22 and raise ``RuntimeError`` to abort the run.
        - Independently of the interior, abort once the atmosphere has
          gone ``atmos_stall_max`` consecutive iterations without a
          converged solve. An interior that keeps cooling on carried
          levels holds the deadlock counter at 0 forever, so without
          this the run spends its whole budget on an atmosphere it
          never resolved.

        On the first iteration ``hf_all`` is None: no previous row
        exists, so the deadlock cannot fire. The counter stays at 0.
        """
        log = logging.getLogger('fwl.' + __name__)
        if self.atmos_o.converged:
            self.agni_deadlock_count = 0
            return

        stalled = int(self.atmos_o.levels_stale_iters)
        if self.atmos_stall_enabled and stalled >= self.atmos_stall_max:
            log.error(
                'Atmosphere has not converged for %d consecutive iterations, so escape '
                'and the observables are running on a structure this run never resolved. '
                'Aborting rather than spending the remaining budget on it. Try (a) a '
                'shorter interior dt, (b) a more robust AGNI solver mode, or (c) '
                'checking whether the surface boundary condition has left the regime '
                'AGNI can represent.',
                stalled,
            )
            UpdateStatusfile(self.directories, 22)
            raise RuntimeError(
                f'Atmosphere stalled: {stalled} consecutive solves without convergence.'
            )

        if self.hf_all is not None and len(self.hf_all) >= 1:
            prev = self.hf_all.iloc[-1]
            cur_F = float(self.hf_row.get('F_atm', 0.0))
            prev_F = float(prev.get('F_atm', 0.0))
            F_rel_change = abs(cur_F - prev_F) / max(abs(prev_F), 1.0)
            interior_frozen = (
                float(prev.get('T_magma', 0.0)) == float(self.hf_row.get('T_magma', 0.0))
                and float(prev.get('Phi_global', 0.0))
                == float(self.hf_row.get('Phi_global', 0.0))
                and F_rel_change < 1.0e-6
            )
        else:
            interior_frozen = False

        if not interior_frozen:
            # AGNI failed but interior is still moving: transient.
            self.agni_deadlock_count = 0
            return

        self.agni_deadlock_count += 1
        log.warning(
            'AGNI did not converge AND interior state is frozen '
            '(consecutive deadlock count = %d / %d)',
            self.agni_deadlock_count,
            self.agni_deadlock_max,
        )
        if self.agni_deadlock_count < self.agni_deadlock_max:
            return

        log.error(
            'Atmosphere-interior coupling deadlock detected: '
            'AGNI failed to converge for %d consecutive iterations '
            'with no change in (T_magma, Phi_global, F_atm). '
            'Aborting to prevent an indefinite stuck-loop. Try '
            '(a) reducing the interior dt, (b) switching AGNI to '
            'a more robust solver mode, or (c) checking that the '
            'surface boundary condition has not entered a regime '
            'AGNI cannot represent (e.g. very thick H2-rich '
            'atmospheres at the rheological transition).',
            self.agni_deadlock_count,
        )
        UpdateStatusfile(self.directories, 22)
        raise RuntimeError(
            'Atmosphere-interior coupling deadlock: '
            f'{self.agni_deadlock_count} consecutive AGNI failures '
            'with frozen interior state.'
        )

    def init_directories(self):
        """Initialize directories dictionary"""
        from proteus.utils.coupler import set_directories

        self.directories = set_directories(self.config)

    def _end_init_stage_if_due(self):
        """Leave the init stage once its loops are done, setting the core target of the row."""
        if self.init_stage and self.loops['total'] > self.loops['init_loops']:
            from proteus.interior_struct.zalmoxis import set_core_target_at_init_end

            set_core_target_at_init_end(self.config, self.hf_row)
            self.init_stage = False

    def _solve_structure_baseline_if_needed(self):
        """Solve the one-time callable-representation structure baseline.

        At the first evolution step both dynamic and static Zalmoxis runs solve
        the structure once from the converged initial interior profile, so they
        share an identical, self-consistent starting radius rather than the
        structure-solver's own initial-condition adiabat. The baseline is solved
        once per run; resumed runs and already-baselined runs are a no-op.

        A failed forced solve restores the initial-condition structure and flags
        it stale; in that case the baseline is left unmarked so the next
        evolution step retries. The solver's own consecutive-failure budget
        aborts the run if the baseline cannot be established, so a static run is
        never silently frozen on the unconverged initial-condition structure.

        For the super-liquidus adiabat initial condition the structure solve
        already integrates against the true adiabat for both dynamic and static
        runs, so the shared starting radius is established at the initial
        condition itself. Re-solving here against the energetics module's
        temperature profile would overwrite that maximal-radius initial
        condition with a different (cross-table) representation and could nudge
        R_int upward, so the baseline re-solve is skipped in that case.
        """
        if (
            self.init_stage
            or self._baseline_structure_done
            or self.config.interior_struct.module != 'zalmoxis'
        ):
            return

        from proteus.interior_energetics.wrapper import (
            _use_superliquidus_adiabat_ic,
            update_structure_from_interior,
        )

        if _use_superliquidus_adiabat_ic(self.config):
            self._baseline_structure_done = True
            return

        ref_time, ref_T_magma, ref_Phi = (self.hf_row[k] for k in _STRUCT_REF_KEYS)
        update_structure_from_interior(
            self.directories, self.config, self.hf_row, self.interior_o, force=True
        )

        # Commit the baseline only when the solve converged. On a fall-back the
        # structure is the stale initial-condition one; retry on the next step.
        if self.interior_o.structure_stale:
            self.hf_row['struct_ref_time'] = ref_time
            self.hf_row['struct_ref_T_magma'] = ref_T_magma
            self.hf_row['struct_ref_Phi'] = ref_Phi
            return
        self._baseline_structure_done = True

    def _match_ps_tables_to_mass(self):
        """Point a resumed run at the P-S tables of its restored planet mass.

        The resume restores ``spider_eos_dir`` before the accreted mass is
        restored; tables built for another mass (a walk-back past an impact) are
        replaced by the tables of the current one.
        """
        dirs = self.directories
        struct = self.config.interior_struct.module
        energetics = self.config.interior_energetics.module
        # The SPIDER structure keeps the static tables, which do not depend on mass.
        if (
            struct == 'spider'
            or energetics not in ('spider', 'aragog')
            or 'spider_eos_dir' not in dirs
        ):
            return
        from proteus.interior_struct.zalmoxis import generate_spider_tables

        tables = generate_spider_tables(self.config, dirs['output'])
        if tables is not None:
            dirs['spider_eos_dir'] = tables['eos_dir']
            dirs['spider_solidus_ps'] = tables['solidus_path']
            dirs['spider_liquidus_ps'] = tables['liquidus_path']

    def _advance_to_step_end(self, t_next_impact: float) -> None:
        """Advance the run and star age by the interior step [yr].

        A step aimed at the pending impact at ``t_next_impact`` (infinite when
        none) ends on the impact time even when rounding leaves it a few ulp
        short; the correction is exactly 0 otherwise.
        """
        from proteus.accretion.common import snap_to_impact

        self.hf_row['Time'] += self.interior_o.dt
        self.hf_row['age_star'] += self.interior_o.dt
        t_end = snap_to_impact(self.hf_row['Time'], t_next_impact)
        self.hf_row['age_star'] += t_end - self.hf_row['Time']
        self.hf_row['Time'] = t_end

    def _run_stellar_step(self) -> bool:
        """Update the stellar quantities and the spectrum when their time intervals have passed.

        The row keeps the times of the last updates and the star age and distance of the
        last spectrum, so a resumed run computes that spectrum again and updates at the same
        rows as a run that goes through in one go. Returns whether the spectrum changed.
        """
        from proteus.star.wrapper import (
            flux_weighted_distance,
            update_stellar_quantities,
            write_spectrum,
        )

        log = logging.getLogger('fwl.' + __name__)

        # Stellar quantities are also updated when the time-step is clamped.
        if (
            self.loops['total'] == 0
            or getattr(self.interior_o, 'timestep_clamped', False)
            or abs(self.hf_row['Time'] - self.hf_row['star_inst_time'])
            > self.config.params.dt.starinst
        ):
            self.hf_row['star_inst_time'] = self.hf_row['Time']
            update_stellar_quantities(
                self.hf_row, self.config, stellar_track=self.stellar_track
            )

        # A resumed run has no spectrum yet; a helpfile without its distance gets a new one.
        if self.star_wl is None and self.hf_row['star_spec_dist'] > 0:
            log.info(
                'Restoring the stellar spectrum of t = %g yr', self.hf_row['star_spec_time']
            )
            self.star_wl, self.star_fl = self._stellar_spectrum()

        if self.star_wl is not None and (
            abs(self.hf_row['Time'] - self.hf_row['star_spec_time'])
            <= self.config.params.dt.starspec
        ):
            log.info('Updated spectrum not required')
            return False

        log.info('Updating stellar spectrum')
        self.hf_row['star_spec_time'] = self.hf_row['Time']
        self.hf_row['star_spec_age'] = self.hf_row['age_star']
        self.hf_row['star_spec_dist'] = flux_weighted_distance(self.hf_row)
        self.star_wl, self.star_fl = self._stellar_spectrum()
        write_spectrum(self.star_wl, self.star_fl, self.hf_row, self.directories['output'])
        return True

    def _stellar_spectrum(self):
        """Stellar spectrum at the row's `star_spec_age` [yr] and `star_spec_dist` [m].

        Returns the wavelengths [nm] and fluxes [erg s-1 cm-2 nm-1] at the top of an
        atmosphere at that distance, the flux-weighted one that F_ins and F_xuv use, so the
        spectrum and the scalar fluxes derived from the same star agree on an eccentric orbit.
        """
        from proteus.star.wrapper import get_new_spectrum, scale_spectrum_to_toa

        wl, fl = get_new_spectrum(
            self.hf_row['star_spec_age'],
            self.config,
            # Variables needed for mors.spada
            star_struct_modern=self.star_struct,
            star_props_modern=self.star_props,
            # Variables needed for mors.baraffe
            stellar_track=self.stellar_track,
            modern_wl=self.star_modern_wl,
            modern_fl=self.star_modern_fl,
        )
        return wl, scale_spectrum_to_toa(fl, self.hf_row['star_spec_dist'])

    def _run_escape_step(self) -> bool:
        """Run escape and record the element mass it removed for the whole-planet structure target.

        Escape draws on the atmosphere alone from the iteration the mantle
        freezes, read here because the check that records it runs later in the
        loop. On a loop without escape the per-step limit and records are reset,
        so last step's request does not carry forward. Returns whether escape ran.
        """
        from proteus.escape.wrapper import readable_total, run_escape
        from proteus.interior_struct.common import debit_escaped_mass

        if self.loops['total'] <= self.loops['init_loops'] + 2 or self.desiccated:
            self.interior_o.escape_dt_limit = np.inf
            self.hf_row['esc_clamp_frac'] = 0.0
            self.hf_row['esc_step_kg'] = 0.0
            return False
        PrintHalfSeparator()
        stop = self.config.params.stop.solid
        frozen = (
            self.crystallized
            or self.lid_sealed
            or (
                stop.freeze_volatiles
                and float(self.hf_row.get('Phi_global', 1.0)) <= float(stop.phi_crit)
            )
        )
        kg_before = readable_total(self.hf_row)
        run_escape(
            self.config,
            self.hf_row,
            self.directories,
            self.interior_o.dt,
            atmosphere_only=frozen,
            interior_o=self.interior_o,
            atmos_o=self.atmos_o,
        )
        debit_escaped_mass(self.config, self.hf_row, kg_before - readable_total(self.hf_row))
        return True

    def _save_orbit(self):
        """Keep the tidal response with the snapshot for this helpfile row."""
        from proteus.orbit.resume import save_orbit

        save_orbit(
            self.config.orbit,
            self.directories['output/data'],
            self.hf_row,
            self.tides_o,
            self.interior_o,
        )

    def _save_zalmoxis_output(self):
        """Copy ``zalmoxis_output.dat`` next to the snapshot of the row being written."""
        if (
            self.config.interior_struct.module == 'zalmoxis'
            and self.config.interior_energetics.module == 'aragog'
        ):
            from proteus.interior_struct.zalmoxis import save_zalmoxis_output_snapshot

            save_zalmoxis_output_snapshot(self.directories['output'], self.hf_row['Time'])

    def _resync_zalmoxis_mesh(self):
        """Make ``zalmoxis_output.dat`` match the resumed row before Aragog reads it.

        A structure re-solve rewrites the file at once, while the helpfile
        reaches disk only on snapshot iterations. The first match of the copy
        saved with the row, the live file and its ``.prev`` backup is used.

        Raises
        ------
        RuntimeError
            When no candidate exists or none matches the row within Aragog's
            ``reset()`` tolerance.
        OSError
            When restoring a matching candidate fails.
        """
        from proteus.interior_struct.zalmoxis import (
            copy_zalmoxis_output,
            get_zalmoxis_output_filepath,
            zalmoxis_mesh_gaps,
        )
        from proteus.utils.helper import snapshot_path_for_time

        log = logging.getLogger('fwl.' + __name__)
        path = get_zalmoxis_output_filepath(self.directories['output'])
        time = float(self.hf_row['Time'])
        saved = snapshot_path_for_time(os.path.dirname(path), time, '_zalmoxis.dat')
        tried = []
        for file in (saved, path, path + '.prev'):
            if not os.path.isfile(file):
                continue
            gaps = zalmoxis_mesh_gaps(file, self.hf_row)
            if gaps is not None and abs(gaps[0]) <= gaps[2] and abs(gaps[1]) <= gaps[2]:
                if tried:
                    log.warning('Resume: skipped %s.', '; '.join(tried))
                if file != path:
                    copy_zalmoxis_output(file, path)
                    log.log(
                        logging.INFO if file == saved else logging.WARNING,
                        'Resume: restored %s from %s for the row at t = %.6e yr.',
                        path,
                        file,
                        time,
                    )
                return
            tried.append(
                f'{os.path.basename(file)}: '
                + ('invalid' if gaps is None else 'R_core %+.3e m, R_int %+.3e m' % gaps[:2])
            )
        stop = (
            f'Resume: no Zalmoxis structure file matches the helpfile row at t = {time:.6e} yr'
        )
        rerun = 'Run the configuration again from t = 0.'
        if not tried:
            raise RuntimeError(
                f'{stop}: none of {saved}, {path} and {path}.prev exists. {rerun}'
            )
        raise RuntimeError(
            f'{stop} within max(1 m, 1e-9 of the mantle thickness); {"; ".join(tried)}. '
            'A resume needs one of these files to match the row; otherwise Aragog would '
            f'reject {path} at a reset() or run on a structure off by these gaps.'
            + ('' if os.path.isfile(saved) else f' {saved} does not exist.')
            + f' {rerun}'
        )

    def _check_crystallization(self) -> None:
        """Check mantle crystallization and lock outgassing when threshold is crossed."""
        log = logging.getLogger('fwl.' + __name__)
        impact_this_iter = getattr(self.interior_o, 'impact_reset', False)
        if (
            self.config.params.stop.solid.freeze_volatiles
            and not self.crystallized
            and not impact_this_iter
        ):
            if self.hf_row.get('Phi_global', 1.0) <= self.config.params.stop.solid.phi_crit:
                self.crystallized = True
                log.info(
                    'Mantle crystallized (Phi_global <= %.3f). '
                    'Outgassing stopped. Dissolved volatiles trapped in solid mantle.',
                    self.config.params.stop.solid.phi_crit,
                )

    @_check_resume_oxygen
    @_run_temp_dir
    @_status_on_exit
    def start(self, *, resume: bool = False, offline: bool = False):
        """Start PROTEUS simulation.

        Parameters
        ----------
        resume : bool
            If True, continue from previous simulation.
        offline : bool
            Run in offline mode; do not try to connect to the internet.
        """
        # Init wall time per step, logged as one [INIT_TIMING] line under PROTEUS_TIMING
        _t_start = time.perf_counter()
        _t_init = {}

        # Anchor solves memoised by an earlier run in this process do not carry over.
        zalmoxis_module = sys.modules.get('proteus.interior_struct.zalmoxis')
        if zalmoxis_module is not None:
            zalmoxis_module._clear_superliquidus_cache()

        # Import things needed to run PROTEUS
        #    giant-impact accretion
        from proteus.accretion.common import landing_time
        from proteus.accretion.wrapper import init_accretion, restore_accretion_state

        #    atmosphere solver
        from proteus.atmos_clim.common import Atmos_t, warn_continuum_off, warn_janus_bands
        from proteus.atmos_clim.wrapper import restore_atmos_counts, write_atmosphere_snapshot

        #    interior
        from proteus.interior_energetics.rheology_prf import warn_tidal_rheology
        from proteus.interior_energetics.wrapper import (
            run_interior,
            solve_structure,
        )
        from proteus.interior_struct.common import tracks_volatile_mass, volatile_mass_change

        #    synthetic observations
        from proteus.observe.wrapper import run_observe

        #    orbit
        from proteus.orbit.common import Tides_t
        from proteus.orbit.resume import restore_orbit
        from proteus.orbit.wrapper import init_orbit, run_orbit

        #   solid-phase volatile trapping, and the melt held under a closed crust
        from proteus.outgas.common import OxygenTraceSpent
        from proteus.outgas.lid_seal import restore_seal_state
        from proteus.outgas.mass_factor import (
            flat_layer_reason,
            log_mass_rule,
            settle_mass_factor,
            start_check_done,
            warn_flat_layer,
        )
        from proteus.outgas.trapping import run_trapping

        #    outgassing
        from proteus.outgas.wrapper import (
            check_desiccation,
            check_ic_oxygen_budget,
            desiccated_after_trapping,
        )

        #   stellar spectrum and evolution
        from proteus.star.wrapper import (
            init_star,
            update_stellar_mass,
        )

        #   other utilities
        from proteus.utils.coupler import (
            ESCAPE_NOT_EVALUATED_KEYS,
            CreateHelpfileFromDict,
            CreateLockFile,
            ExtendHelpfile,
            GetHelpfileKeys,
            PrintCurrentState,
            ReadHelpfileFromCSV,
            UpdatePlots,
            WriteHelpfileToCSV,
            ZeroHelpfileRow,
            assert_gravity_follows_mass,
            print_citation,
            print_header,
            print_module_configuration,
            print_stoptime,
            print_system_configuration,
            remove_excess_files,
            select_resumable_snapshot,
            validate_module_versions,
        )

        #    lookup and reference data
        from proteus.utils.data import download_sufficient_data

        # termination criteria
        from proteus.utils.terminate import (
            check_termination,
            print_termination_criteria,
            stop_o_trace_spent,
        )

        # Stop before any output is touched when Aragog needs CVODE and it is missing
        if self.config.interior_energetics.module == 'aragog':
            from proteus.interior_energetics.aragog import require_cvode

            require_cvode(self.config)

        # First things
        start_time = datetime.now()
        self.config.params.resume = resume
        self.config.params.offline = offline

        if not self.config.params.resume:
            CleanDir(self.directories['output'])
            CleanDir(self.directories['output/data'])
            CleanDir(self.directories['output/observe'])
            CleanDir(self.directories['output/offchem'])
            CleanDir(self.directories['output/plots'])
        UpdateStatusfile(self.directories, 0)

        # Get next logfile path
        logindex = 1 + GetCurrentLogfileIndex(self.directories['output'])
        logpath = GetLogfilePath(self.directories['output'], logindex)

        # Switch to logger
        setup_logger(logpath=logpath, logterm=True, level=self.config.params.out.logging)
        log = logging.getLogger('fwl.' + __name__)

        # Print header
        print_header()

        # Print system configuration
        print_system_configuration(self.directories)

        # Print module configuration
        print_module_configuration(self.directories, self.config, self.config_path)
        if self.none_warning:
            log.warning(self.none_warning)

        # Ensure that submodules are on the correct versions
        validate_module_versions(self.directories, self.config)

        # Print termination criteria
        print_termination_criteria(self.config)

        # Warn about the tidal moduli and the opacity settings of the atmosphere
        warn_tidal_rheology(self.config)
        warn_continuum_off(self.config)
        warn_janus_bands(self.config)
        log_mass_rule(self.config)
        PrintHalfSeparator()

        # Count iterations
        self.loops = {
            'total': 0,  # Total number of iters performed
            'total_min': self.config.params.stop.iters.minimum,
            'total_loops': self.config.params.stop.iters.maximum,
            'init_loops': 3,  # Maximum number of init iters
        }
        self.init_stage = True
        self._baseline_structure_done = False
        self.dry_gravity_warned = False
        self.flat_layer_warned = False

        # A resume keeps the separation laws the run was written with; the check reads
        # the old init_coupler.toml, so it runs before any write replaces it.
        from proteus.interior_energetics import resume_laws

        if self.config.params.resume:
            resume_laws.check_resume_separation_laws(
                self.config, self.config_path, self.directories['output']
            )

        # Write config to output directory, for future reference. Record the
        # resolved (not raw) step caps. A resolved 0.0 means the cap is off,
        # but a literal 0.0 in a config is rejected at load, so an off cap is
        # written back as the -1.0 sentinel; a positive cap is written as is.
        step_cap_overrides = {}
        if self.config.interior_energetics.module == 'aragog':
            from proteus.config._interior import _STEP_CAP_OFF
            from proteus.interior_energetics.aragog import (
                _effective_entropy_step_cap,
                _effective_phi_step_cap,
                _effective_temperature_step_cap,
                _unsupported_energy_fields,
            )

            # An older Aragog drops the temperature/entropy caps before they
            # reach the solver; record the disabled sentinel for a dropped
            # cap so the snapshot does not claim a cap the run never used.
            unsupported = _unsupported_energy_fields()
            for field, resolve in (
                ('phi_step_cap', _effective_phi_step_cap),
                ('temperature_step_cap', _effective_temperature_step_cap),
                ('entropy_step_cap', _effective_entropy_step_cap),
            ):
                key = f'interior_energetics.aragog.{field}'
                resolved = resolve(self.config)
                if field in unsupported or resolved == 0.0:
                    step_cap_overrides[key] = _STEP_CAP_OFF
                else:
                    step_cap_overrides[key] = resolved
            if 'phase_boundary_cap' in unsupported:
                # The dropped cap falls back to Aragog's fixed 1 yr policy.
                step_cap_overrides['interior_energetics.aragog.phase_boundary_cap'] = 'fixed'
        from proteus.accretion.wrapper import IMPACT_CONFIG_FIELDS

        # The record keeps the loaded values of the fields a giant impact changes; a resume
        # writes it after its first interior step, once the solver has passed the mesh check of
        # the snapshot, so an attempt that stops earlier keeps the record of the run.
        loaded = {key: attrgetter(key)(self.config) for key in IMPACT_CONFIG_FIELDS}
        record = functools.partial(
            self.config.write,
            os.path.join(self.directories['output'], 'init_coupler.toml'),
            overrides={
                **self.config.linked_defaults(),
                **step_cap_overrides,
                **resume_laws.RECORD_OVERRIDES,
                **loaded,
            },
        )
        if not self.config.params.resume:
            record()

        # Create lockfile for keeping simulation running
        self.lockfile = CreateLockFile(self.directories['output'])

        # Download basic data
        _t0 = time.perf_counter()
        download_sufficient_data(self.config)
        _t_init['data'] = time.perf_counter() - _t0

        # Initialise interior object
        self.interior_o = self._new_interior()

        # Initialise atmosphere object
        self.atmos_o = Atmos_t()

        # Initialise tides object
        self.tides_o = Tides_t()

        # Is the model resuming from a previous state?
        if not self.config.params.resume:
            # New simulation
            self._require_paleos_tables()

            # SPIDER initial condition
            self.interior_o.ic = 1

            # Create an empty initial row for helpfile
            self.hf_row = ZeroHelpfileRow()
            for key in ESCAPE_NOT_EVALUATED_KEYS:
                self.hf_row[key] = -1.0

            # Stellar mass
            update_stellar_mass(self.hf_row, self.config)

            # Initial time
            self.hf_row['Time'] = 0.0
            self.hf_row['age_star'] = self.config.star.age_ini * 1e9

            # Initial guess for flux.
            # When flux_guess < 0 (sentinel), compute from Stefan-Boltzmann:
            # sigma * T_magma^4. This adapts to any initial temperature and
            # ensures parity between SPIDER and Aragog. flux_guess=0 is valid
            # (zero flux) and will NOT trigger the automatic computation.
            flux_guess = self.config.interior_energetics.flux_guess
            if flux_guess < 0:
                from scipy.constants import Stefan_Boltzmann

                T_ini = self._get_initial_tmagma()
                flux_guess = Stefan_Boltzmann * T_ini**4
                log.info(
                    'flux_guess from sigma*T^4: T_magma=%.0f K -> F=%.2e W/m^2',
                    T_ini,
                    flux_guess,
                )
            self.hf_row['F_atm'] = flux_guess
            self.hf_row['F_int'] = self.hf_row['F_atm']
            self.hf_row['T_eqm'] = 2000.0

            # Validate cross-config constraints
            if (
                self.config.planet.temperature_mode == 'accretion'
                and self.config.interior_struct.module == 'spider'
            ):
                raise ValueError(
                    "temperature_mode='accretion' requires "
                    "interior_struct.module='zalmoxis' (needs Zalmoxis "
                    'structure for gravitational energy computation)'
                )

            # Solve interior structure
            _t0 = time.perf_counter()
            solve_structure(
                self.directories,
                self.config,
                self.hf_all,
                self.hf_row,
                self.directories['output'],
            )
            _t_init['structure'] = time.perf_counter() - _t0

            # The first dynamic structure update compares with the state after init
            self.hf_row['struct_ref_time'] = 0.0
            self.hf_row['struct_ref_T_magma'] = self.hf_row['T_magma']
            self.hf_row['struct_ref_Phi'] = self.hf_row['Phi_global']

            # Store partial pressures and list of included volatiles
            inc_gases = []

            for s in vol_list:
                if s != 'O2':
                    pp_val = self.config.planet.gas_prs.get_pressure(s)
                    include = self.config.outgas.calliope.is_included(s)
                else:
                    pp_val = 0.0
                    include = True

                if include:
                    inc_gases.append(s)
                    self.hf_row[s + '_bar'] = max(1.0e-30, float(pp_val))
                else:
                    self.hf_row[s + '_bar'] = 0.0
            for s in vap_list:
                inc_gases.append(s)
                self.hf_row[s + '_bar'] = 0.0
            # Noble gases carry an elemental budget rather than a gas-phase
            # pressure, so their surface pressure starts at zero and is filled
            # by the first outgassing call. Include only the opted-in ones.
            for s in noble_gases:
                if self.config.outgas.calliope.is_included(s):
                    inc_gases.append(s)
                self.hf_row[s + '_bar'] = 0.0

            # Inform user
            log.info("Initial inventory set by '%s'" % self.config.planet.volatile_mode)
            log.info('Included gases:')
            for s in inc_gases:
                write = '    '
                if s in vap_list:
                    write += 'vapour  '
                elif s in noble_gases:
                    write += 'noble   '
                else:
                    write += 'volatile'
                write += '  %-8s' % s
                if self.config.planet.volatile_mode == 'gas_prs':
                    write += ' : %6.2f bar' % self.hf_row[s + '_bar']
                log.info(write)

            # Equilibrate structure + composition before main loop.
            # Iterates CALLIOPE + Zalmoxis (no SPIDER) until R_int and
            # P_surf converge. Only active when config flag is set.
            if self._has_start_loop():
                _t0 = time.perf_counter()
                self._equilibrate_start()
                _t_init['equilibrate'] = time.perf_counter() - _t0

        else:
            # Resuming from disk
            log.info('Resuming the simulation from the disk')

            # Read helpfile from disk. A run written before the output schema
            # gained columns stops here, rather than continuing from a row that
            # is missing those keys. A helpfile that cannot be loaded at all
            # stops the same way.
            self.hf_all = ReadHelpfileFromCSV(self.directories['output'])

            # Drop any column the stored helpfile carries that the current
            # schema no longer defines. Without this, a row from a retired
            # column rides along in self.hf_all and every row appended after
            # resume gets NaN there instead, since ExtendHelpfile only ever
            # builds new rows from GetHelpfileKeys().
            retired = set(self.hf_all.columns) - set(GetHelpfileKeys())
            if retired:
                log.info('Resume: dropping retired helpfile column(s) %s', sorted(retired))
                self.hf_all = self.hf_all.drop(columns=sorted(retired))

            # Check length
            if len(self.hf_all) <= self.loops['init_loops'] + 1:
                raise RuntimeError('Simulation is too short to be resumed')

            # Unpack the latest snapshots and the runtime files before choosing a
            # resume point; the older snapshots stay in the archive.
            archive.extract_latest(self.directories['output/data'])
            self._require_paleos_tables()

            # Resume from the latest snapshot pair that is complete and belongs
            # to its helpfile row. This drops rows whose _int.nc or _atm.nc a
            # crash left truncated, and rejects a stale file a colliding run
            # wrote at the same rounded time, so the interior and atmosphere
            # both load the matched state instead of the wrong or corrupt one.
            require_atm = self.config.atmos_clim.module != 'dummy'
            self.hf_all, _ = select_resumable_snapshot(
                self.directories['output'],
                self.hf_all,
                require_atm=require_atm,
                interior_module=self.config.interior_energetics.module,
                min_rows=self.loops['init_loops'] + 2,
                replay_impacts=self.config.accretion.module is not None,
            )

            # A wet-mantle helpfile from before M_dissolved_target needs it before M_planet.
            if self.config.interior_struct.module == 'zalmoxis':
                from proteus.interior_struct.zalmoxis import restore_dissolved_target

                restore_dissolved_target(self.config, self.hf_all)

            # A helpfile older than the structure references takes its last row as the reference
            last = self.hf_all.index[-1]
            if not self.hf_all.iloc[-1].get('struct_ref_T_magma', 0.0) > 0:
                state = self.hf_all.loc[last, ['Time', 'T_magma', 'Phi_global']].to_numpy()
                self.hf_all.loc[last, list(_STRUCT_REF_KEYS)] = state

            # Get last row from helpfile dataframe; the main loop copies that row again
            from proteus.outgas.fo2_start import restore_seed

            restore_seed(self.config, self.hf_all)
            self.hf_row = self.hf_all.iloc[-1].to_dict()

            # The layer trapping record of that row, from its interior snapshot.
            from proteus.outgas.layer_trapping import restore_node_record

            restore_node_record(self.config, self.directories, self.hf_row, self.interior_o)

            # Resume banner. The '==== RESUME' prefix is added to output,
            # since this makes log triage (grep, tail -f, cron filters) easy
            log.info(
                '=== RESUME at helpfile row %d, t = %.3e yr, Phi = %.4f',
                len(self.hf_all),
                float(self.hf_row.get('Time', 0.0)),
                float(self.hf_row.get('Phi_global', float('nan'))),
            )
            log.info('')

            # Check if the planet is desiccated
            self.desiccated = check_desiccation(self.config, self.hf_row)

            # Restore the crystallization latch as the run set it: a row at or below
            # phi_crit sets it; an impact row clears it unless a partial re-melt left it solid.
            if self.config.params.stop.solid.freeze_volatiles:
                self.crystallized = _restored_crystallization(
                    self.hf_all,
                    self.config.params.stop.solid.phi_crit,
                    self.config.accretion.remelt_mode,
                )
                if self.crystallized:
                    log.info(
                        'Resuming a crystallized mantle (Phi_global reached %.3f); '
                        'outgassing stays stopped.',
                        self.config.params.stop.solid.phi_crit,
                    )

            # The seal state is in the row; a held remelt reads the rows since closure.
            self.lid_sealed = restore_seal_state(self.config, self.hf_row)
            if self.lid_sealed:
                log.info(
                    'Resuming with the lid seal closed since t = %.3e yr',
                    self.hf_row['seal_t_close'],
                )

            # Restore the atmosphere counts, so a run that stalls is not handed a
            # fresh allowance by every resume.
            restore_atmos_counts(self.atmos_o, self.hf_row)

            # Escape runs before the first climate solve, so give it the column
            # the uninterrupted run would hold, not the isothermal stand-in.
            from proteus.atmos_clim.escape_profile import restore_escape_profile

            restore_escape_profile(
                self.atmos_o, self.config, self.hf_all, self.directories['output']
            )

            if not flat_layer_reason(self.config):
                from proteus.atmos_clim.shell_profile import restore_shell_profile

                restore_shell_profile(self.atmos_o, self.hf_all, self.directories['output'])

            # Interior initial condition
            self.interior_o.ic = 2
            if self.config.params.dt.hysteresis_iters:
                remaining = self.hf_row.get('dt_hysteresis_remaining', 0)
                if remaining < 0 or not float(remaining).is_integer():
                    raise ValueError(
                        f'Invalid dt_hysteresis_remaining in resume row: {remaining!r}'
                    )
                self.interior_o.dt_hysteresis_remaining = int(remaining)

            limit = self.hf_row.get('escape_dt_limit', 0.0)
            if not np.isfinite(limit) or limit < 0:
                raise ValueError(f'Invalid escape_dt_limit in resume row: {limit!r}')
            self.interior_o.escape_dt_limit = limit or np.inf

            # Melt-redox tracker state stored with the resume row's snapshot
            from proteus.interior_chem.redox import restore_tracker_state

            restore_tracker_state(
                self.config, self.directories, self.hf_row['Time'], self.interior_o
            )

            self.tides_o = restore_orbit(
                self.config.orbit, self.directories['output/data'], self.hf_row, self.interior_o
            )
            if self.config.orbit.module is not None and not self.tides_o.interactions:
                self.interior_o.resume_tides(self.directories['output'])

            # Restore the stale-structure flag so a resume that lands on a
            # fall-back Zalmoxis mesh keeps the stale-step accounting instead of
            # silently reading fresh.
            self.interior_o.resume_structure_stale(self.directories['output'])
            restore_fail_counts(self.interior_o, self.hf_all)

            # Set loop counters
            self.loops['total'] = len(self.hf_all)
            self.init_stage = False
            # A resumed run continues from its on-disk structure; do not solve
            # the init baseline mid-evolution, which would inject a spurious
            # radius step (and would un-freeze a static run). For runs first
            # launched on this code path the on-disk structure is already the
            # callable-representation baseline.
            self._baseline_structure_done = True
            self._shell_start_checked = not self._has_start_loop() or start_check_done(
                self.hf_all, self.config.interior_struct.zalmoxis.equilibrate_tol
            )

            # Restore Zalmoxis mesh path for resumed SPIDER runs
            if (
                self.config.interior_struct.module == 'zalmoxis'
                and self.config.interior_energetics.module == 'spider'
            ):
                mesh_path = os.path.join(self.directories['output'], 'data', 'spider_mesh.dat')
                if os.path.isfile(mesh_path):
                    self.directories['spider_mesh'] = mesh_path
                    prev_path = mesh_path + '.prev'
                    if os.path.isfile(prev_path):
                        self.directories['spider_mesh_prev'] = prev_path
                    self.directories['mesh_shift_active'] = False
                    self.directories['mesh_convergence_steps'] = 0
                    log.info('Restored Zalmoxis mesh file: %s', mesh_path)

            # Restore spider_eos tables pointer for resumed SPIDER / Aragog
            # runs. The initial-structure path (solve_structure +
            # determine_interior_radius_with_zalmoxis -> generate_spider_tables)
            # populates dirs['spider_eos_dir'] on a fresh run, but that path
            # is skipped on resume. Without the rehydration, SPIDER's
            # _try_spider raises
            # `FileNotFoundError: interior_struct.eos_dir must be set when
            # no Zalmoxis-generated EOS tables are available`. Same issue
            # bites Aragog when it needs the P-S tables at re-init.
            eos_dir_restored = os.path.join(self.directories['output'], 'data', 'spider_eos')
            if not os.path.isdir(eos_dir_restored):
                # Runs launched with PROTEUS_PS_CACHE_DIR keep the tables in the
                # shared cache, not under the run directory. Follow the pointer
                # left at table generation so resume finds them there.
                from proteus.interior_struct.zalmoxis import read_ps_cache_pointer

                pointed = read_ps_cache_pointer(self.directories['output'])
                if pointed and os.path.isdir(pointed):
                    eos_dir_restored = pointed
            if os.path.isdir(eos_dir_restored):
                self.directories['spider_eos_dir'] = eos_dir_restored
                solidus_ps = os.path.join(eos_dir_restored, 'solidus_P-S.dat')
                liquidus_ps = os.path.join(eos_dir_restored, 'liquidus_P-S.dat')
                if os.path.isfile(solidus_ps):
                    self.directories['spider_solidus_ps'] = solidus_ps
                if os.path.isfile(liquidus_ps):
                    self.directories['spider_liquidus_ps'] = liquidus_ps
                log.info('Restored spider_eos_dir: %s', eos_dir_restored)

            if (
                self.config.interior_struct.module == 'zalmoxis'
                and self.config.interior_energetics.module == 'aragog'
            ):
                self._resync_zalmoxis_mesh()

        log.info(' ')

        # Prepare star stuff
        _t0 = time.perf_counter()
        init_star(self)
        _t_init['stellar'] = time.perf_counter() - _t0

        # Prepare orbit stuff
        _t0 = time.perf_counter()
        init_orbit(self)
        _t_init['orbit'] = time.perf_counter() - _t0

        # Prepare the giant-impact timeline. Fixed at initialisation and
        # consulted on every step, like the stellar evolution track.
        self.impact_events = init_accretion(self)

        # Rebuild the mass and orbit that impacts before a resume point already
        # applied. Runs after the timeline is resolved, so a re-run dynamical
        # model still selects its body against the configured planet.
        if resume and self.config.interior_struct.module == 'dummy':
            import proteus.interior_struct.dummy as dummy_struct

            last_init = self.hf_all.iloc[self.loops['init_loops']].to_dict()
            dummy_struct.refuse_whole_mass_interior(self.config, last_init)
            dummy_struct.restore_structure_mass(self.config, self.hf_all, last_init)
        restore_accretion_state(self)
        change = volatile_mass_change(self.hf_row) if resume else 0.0
        if change != 0.0 and not tracks_volatile_mass(self.config):
            log.info(
                'M_volatile_change = %.3e kg is carried over but only the Zalmoxis and '
                'dummy structures read or update it; it stays stale under %s',
                change,
                self.config.interior_struct.module,
            )
        if resume and self.config.accretion.module is not None:
            self._match_ps_tables_to_mass()

        # Track the last simulation time at which data was written to disk.
        # Initialised to -inf so the first eligible iteration always writes.
        self.last_write_time = -np.inf

        # Deadlock detector for the atmosphere-interior coupling.
        # Counts consecutive iterations in which the atmosphere solver did
        # NOT converge AND the interior state (T_magma, Phi_global, F_atm)
        # is bit-exactly identical to the previous iteration. When the
        # counter reaches `agni_deadlock_max`, the run aborts with status 22.
        # This catches the failure mode where AGNI returns "Maximum attempts"
        # and PROTEUS would otherwise silently accept a frozen state and
        # advance Time indefinitely.
        self.agni_deadlock_count = 0

        pending_record = record if self.config.params.resume else None

        # Main loop
        UpdateStatusfile(self.directories, 1)
        if _IT_TIMING_ENABLED:
            _init_wall = time.perf_counter() - _t_start
            _t_init['other'] = max(0.0, _init_wall - sum(_t_init.values()))
            _t_init['total'] = _init_wall
            _initstr = ' '.join(f'{k}={v:.3f}' for k, v in _t_init.items())
            log.info('[INIT_TIMING] %s', _initstr)
        while not self.finished_both:
            exit_if_stopped()
            # Determine whether this iteration is a data-write snapshot.
            # Conditions that are individually sufficient:
            #   1. iteration count matches write_mod, or
            #   2. time elapsed since the last write (>dt_write_rel * Time)
            is_snapshot = is_write_snapshot(
                self.loops['total'],
                self.config.params.out.write_mod,
                self.config.params.out.dt_write_rel,
                self.hf_row.get('Time', 0.0),
                self.last_write_time,
            )
            # New rows
            if self.loops['total'] > 0:
                # Create new row to hold the updated variables. This will be
                #    overwritten by the routines below.
                self.hf_row = self.hf_all.iloc[-1].to_dict()

                # Reset the per-step impact heat and re-melt fraction at each row, so a
                # row does not carry the previous step's impact terms.
                self.hf_row['step_dE_impact_J'] = 0.0
                self.hf_row['step_dE_impact_core_J'] = 0.0
                self.hf_row['step_dE_impact_core_refit_J'] = 0.0
                self.hf_row['f_remelt'] = 0.0
                self.hf_row['atm_mass_passes'] = 0.0
            reset_outcomes(self.hf_row)
            log.info(' ')
            PrintSeparator()
            log.info('Loop counters')
            log.info('current    init    maximum')
            log.info(
                ' %6d    %4d     %6d '
                % (
                    self.loops['total'],
                    self.loops['init_loops'],
                    self.loops['total_loops'],
                )
            )

            # Per-iter module wall-time breakdown (opt-in, see _IT_TIMING_ENABLED
            # at module top). Populated as modules run; emitted as one
            # `[IT_TIMING]` log line at the end of the iter.
            _t_iter_start = time.perf_counter() if _IT_TIMING_ENABLED else 0.0
            # PROTEUS clears init_stage at the end of the last init iteration, before logging
            _iter_init_stage = self.init_stage
            _t_mod: dict[str, float] = {}

            ############### INTERIOR
            PrintHalfSeparator()

            # Tell the time-stepper the landing time of the next giant impact (the
            # end of its chain), so it can shorten the step to land on it.
            t_next_impact = landing_time(self.impact_events, self.hf_row['Time'])
            self.interior_o.t_next_impact = t_next_impact

            # The dissolved masses belong to this melt fraction until the outgassing of the step
            self.hf_row['_Phi_global_prev'] = self.hf_row['Phi_global']

            # Evolve interior
            _t0 = time.perf_counter() if _IT_TIMING_ENABLED else 0.0
            self.interior_o.dt_hysteresis_next = self.interior_o.dt_hysteresis_remaining
            run_interior(
                self.directories,
                self.config,
                self.hf_all,
                self.hf_row,
                self.interior_o,
                atmos_o=self.atmos_o,
                write_data=is_snapshot,
                save_history_on_error=pending_record is None,
            )
            self.interior_o.dt_hysteresis_remaining = self.interior_o.dt_hysteresis_next
            self.hf_row['dt_hysteresis_remaining'] = self.interior_o.dt_hysteresis_remaining
            if pending_record is not None:
                pending_record()
                pending_record = None
            if _IT_TIMING_ENABLED:
                _t_mod['interior'] = time.perf_counter() - _t0

            # Advance current time in main loop according to interior step
            self._advance_to_step_end(t_next_impact)

            # Apply giant impacts due in this step. Remove applied events
            # so each fires exactly once, including across init iterations.
            if self.impact_events:
                from proteus.accretion.wrapper import apply_due_impacts

                apply_due_impacts(self, is_snapshot)

            # One-time structure baseline in the interior-fed callable
            # representation (dynamic and static runs share an identical start).
            # Static runs perform no further structure solves; dynamic runs
            # continue in the block below.
            self._solve_structure_baseline_if_needed()

            # Re-compute structure if Zalmoxis feedback is active
            if (
                not self.init_stage
                and self.config.interior_struct.module == 'zalmoxis'
                and self.config.interior_struct.zalmoxis.update_interval > 0
            ):
                from proteus.interior_energetics.wrapper import update_structure_from_interior

                _t0 = time.perf_counter() if _IT_TIMING_ENABLED else 0.0
                update_structure_from_interior(
                    self.directories, self.config, self.hf_row, self.interior_o
                )
                if _IT_TIMING_ENABLED:
                    _t_mod['structure'] = time.perf_counter() - _t0
                # gc.collect() already called inside update_structure_from_interior()

            ############### / INTERIOR AND STRUCTURE
            # Trapping, outgassing and the atmosphere read the gravity column below.
            assert_gravity_follows_mass(self.hf_row)

            ############### VOLATILE TRAPPING
            # The front has moved and any structure re-solve is done, and escape and
            # outgassing have not read the inventories yet, so all of them see the burial.
            _t0 = time.perf_counter() if _IT_TIMING_ENABLED else 0.0
            trapping_step = run_trapping(
                self.config,
                self.hf_row,
                self.hf_all,
                self.interior_o,
                init_stage=self.init_stage,
                dirs=self.directories,
            )
            # Mass a remelt returns to a desiccated planet must reach escape and outgassing.
            self.desiccated = desiccated_after_trapping(
                self.config, self.hf_row, self.desiccated, trapping_step
            )
            if _IT_TIMING_ENABLED:
                _t_mod['trapping'] = time.perf_counter() - _t0

            ############### / VOLATILE TRAPPING

            ############### ORBIT AND TIDES
            PrintHalfSeparator()
            _t0 = time.perf_counter() if _IT_TIMING_ENABLED else 0.0
            run_orbit(self.hf_row, self.config, self.directories, self.tides_o, self.interior_o)
            if _IT_TIMING_ENABLED:
                _t_mod['orbit'] = time.perf_counter() - _t0

            ############### / ORBIT AND TIDES

            ############### STELLAR FLUX MANAGEMENT
            PrintHalfSeparator()
            log.info('Stellar flux management...')
            _t0_stellar = time.perf_counter() if _IT_TIMING_ENABLED else 0.0
            update_stellar_spectrum = self._run_stellar_step()

            if _IT_TIMING_ENABLED:
                _t_mod['stellar'] = time.perf_counter() - _t0_stellar

            ############### / STELLAR FLUX MANAGEMENT

            ############### ESCAPE
            _t0 = time.perf_counter() if _IT_TIMING_ENABLED else 0.0
            if self._run_escape_step() and _IT_TIMING_ENABLED:
                _t_mod['escape'] = time.perf_counter() - _t0
            # An impact can shift the row time without changing the duration used by escape.
            limit = self.interior_o.escape_dt_limit
            self.hf_row['escape_dt_limit'] = 0.0 if limit == np.inf else limit

            ############### / ESCAPE

            ############### OUTGASSING
            PrintHalfSeparator()
            _t0_outgas = time.perf_counter() if _IT_TIMING_ENABLED else 0.0
            before = dict(self.hf_row), self.lid_sealed
            try:
                self._outgas_under_the_column()
            except OxygenTraceSpent as exc:
                stop_o_trace_spent(self, exc)
                break

            if _IT_TIMING_ENABLED:
                _t_mod['outgas'] = time.perf_counter() - _t0_outgas

            ############### / OUTGASSING

            ############### ATMOSPHERE CLIMATE
            PrintHalfSeparator()
            _t0_atmos = time.perf_counter() if _IT_TIMING_ENABLED else 0.0

            self._solve_atmosphere(update_stellar_spectrum)
            settle_mass_factor(
                self.config, self.hf_row, lambda: self._repeat_gas_and_column(*before)
            )
            if self._repeat_start(before[0]):
                continue
            if is_snapshot:  # the column that the row keeps
                write_atmosphere_snapshot(
                    self.atmos_o, self.config, self.directories, self.hf_row
                )

            # Atmosphere-interior coupling deadlock detection.
            # If the atmosphere solver failed AND the interior state has
            # not moved since the previous committed row, increment the
            # deadlock counter. After `agni_deadlock_max` consecutive such
            # iterations, abort the run with status 22 ("Atmosphere model
            # error"). This catches the case where AGNI returns "Maximum
            # attempts" with no converged solution and the coupling layer
            # would otherwise silently freeze indefinitely.
            #
            # The "frozen" criterion uses bit-exact equality for T_magma and
            # Phi_global (which truly do not move in a deadlocked interior)
            # but a small relative tolerance for F_atm (1e-6) so that jittery
            # AGNI non-convergence noise on the same physical state still
            # registers as frozen. Without the F_atm tolerance, the detector
            # would silently miss deadlocks where AGNI returns slightly
            # different non-converged values on each retry.
            #
            # Guard: hf_all is None until the first row is appended at the
            # bottom of the loop body. On a fresh run's first iteration
            # there is no "previous" row to compare against, so the
            # deadlock detector cannot fire yet, so count the failure but do
            # not abort.
            self._check_atmosphere_deadlock()

            # Issue #677: once, compare an O budget of the input with the O_kg_total that the
            # chemistry of row 0 derives, and stop above 50 % divergence.
            check_ic_oxygen_budget(self.config, self.hf_row)

            if not self.flat_layer_warned:
                self.flat_layer_warned = warn_flat_layer(self.config, self.hf_row)

            if _IT_TIMING_ENABLED:
                _t_mod['atmos'] = time.perf_counter() - _t0_atmos

            ############### / ATMOSPHERE CLIMATE

            ############### HOUSEKEEPING AND CONVERGENCE CHECK

            PrintHalfSeparator()

            # Update model wall-clock runtime
            run_time = datetime.now() - start_time
            self.hf_row['runtime'] = float(run_time.total_seconds())

            # Adjust total iteration counters
            self.loops['total'] += 1

            self._end_init_stage_if_due()

            # Keep time at zero during init stage
            if self.init_stage:
                self.hf_row['Time'] = 0.0
            else:
                self.interior_o.ic = 2

            # The solvus R_int of the atmosphere step is restored; the row must follow M_int.
            assert_gravity_follows_mass(self.hf_row)
            check_outcomes(self.hf_row)

            # Update full helpfile
            if self.loops['total'] > 1:
                # append row
                self.hf_all = ExtendHelpfile(self.hf_all, self.hf_row)
            else:
                # first iter => generate new HF from dict
                self.hf_all = CreateHelpfileFromDict(self.hf_row)

            from proteus.outgas.fo2_warnings import check_fo2_warnings

            check_fo2_warnings(self.config, self.hf_all)

            # Write helpfile to disk (gated by is_snapshot, which
            # combines write_mod iteration check and dt_write time check)
            if is_snapshot:
                _t0 = time.perf_counter() if _IT_TIMING_ENABLED else 0.0
                self._save_zalmoxis_output()
                self._save_orbit()
                WriteHelpfileToCSV(self.directories['output'], self.hf_all)
                if _IT_TIMING_ENABLED:
                    _t_mod['write'] = time.perf_counter() - _t0
                self.last_write_time = self.hf_row.get('Time', 0.0)
            else:
                self._write_chemistry_target_snapshot()

            # Print info to terminal and log file
            PrintCurrentState(self.hf_row)

            # Check for convergence
            if not self.init_stage:
                log.info('Checking convergence criteria')
                check_termination(self)

            # Make plots
            if (
                multiple(self.loops['total'], self.config.params.out.plot_mod)
                and not self.finished_both
            ):
                log.info('Making plots')
                _t0 = time.perf_counter() if _IT_TIMING_ENABLED else 0.0
                UpdatePlots(self.hf_all, self.directories, self.config)
                if _IT_TIMING_ENABLED:
                    _t_mod['plots'] = time.perf_counter() - _t0

            # Update or create data archive
            if (
                is_snapshot
                and multiple(self.loops['total'], self.config.params.out.archive_mod)
                and not self.finished_both
            ):
                log.info('Updating archive of model output data')
                _t0 = time.perf_counter() if _IT_TIMING_ENABLED else 0.0
                archive.archive_old(self.directories['output/data'], self.hf_row['Time'] * 0.99)
                if _IT_TIMING_ENABLED:
                    _t_mod['archive'] = time.perf_counter() - _t0

            # Emit one line per iter with the module wall-time breakdown.
            # The "other" bucket captures un-instrumented slices (helpfile
            # bookkeeping, plot checks, logging, deadlock detection, etc.).
            if _IT_TIMING_ENABLED:
                _iter_wall = time.perf_counter() - _t_iter_start
                _accounted = sum(_t_mod.values())
                _t_mod['other'] = max(0.0, _iter_wall - _accounted)
                _t_mod['total'] = _iter_wall
                _modstr = ' '.join(f'{k}={v:.3f}' for k, v in _t_mod.items())
                log.info(
                    '[IT_TIMING] iter=%d init_stage=%d %s',
                    self.loops['total'],
                    _iter_init_stage,
                    _modstr,
                )

            ############### / HOUSEKEEPING AND CONVERGENCE CHECK

        # Write conditions at the end of simulation
        log.info('Writing data')
        if not self.o_trace_stop:
            self._save_orbit()
        WriteHelpfileToCSV(self.directories['output'], self.hf_all)
        from proteus.outgas.fo2_warnings import summarise_trace_oxygen

        summarise_trace_oxygen(self.config, self.hf_all)
        summarise_outcomes(self.hf_all)
        warn_continuum_off(self.config)

        # Ensure the final interior state is on disk so resume can find it.
        # A giant-impact re-melt on the last iteration clears the solver's
        # solution object, so guard on it: get_state() dereferences it.
        if (
            self.config.interior_energetics.module == 'aragog'
            and not self.o_trace_stop
            and self.interior_o.aragog_solver is not None
            and self.interior_o.aragog_solver.solution is not None
        ):
            from proteus.interior_energetics.aragog import write_final_snapshot
            from proteus.outgas.layer_trapping import persist_node_record

            write_final_snapshot(self.config, self.interior_o, self.directories, self.hf_row)
            # The rewrite holds the solver fields alone; the layer trapping state goes back in.
            persist_node_record(self.directories, self.hf_row, self.interior_o)
            self._save_zalmoxis_output()

        # Ensure the final atmosphere state is on disk, since it won't always happen to
        # be written on the last iteration of the model.
        write_atmosphere_snapshot(self.atmos_o, self.config, self.directories, self.hf_row)
        exit_if_stopped()

        # Run offline chemistry
        # at the snapshots set by atmos_chem.times
        if self.config.atmos_chem.mode == 'offline':
            log.info(' ')
            PrintSeparator()
            self._postprocess_chemistry(self.hf_all)

        # Synthetic observations
        if self.config.observe.module is not None:
            log.info(' ')
            PrintSeparator()
            if self.desiccated:
                log.warning('Cannot observe planet after desiccation')
            else:
                run_observe(
                    self.hf_row,
                    self.config,
                    self.directories,
                )

        # Make final plots
        if self.config.params.out.plot_mod is not None:
            log.info(' ')
            log.info('Making final plots')
            UpdatePlots(self.hf_all, self.directories, self.config, end=True)

        # Tidy up
        log.info(' ')
        log.debug('Tidy up before exit')
        remove_excess_files(
            self.directories['output'], rm_spectralfiles=self.config.params.out.remove_sf
        )

        # Archive the folder ./output/data/, and remove files
        if self.config.params.out.archive_mod is not None:
            log.info('Archiving output data into tar files')
            archive.update(self.directories['output/data'])

        # Stop time and model duration
        print_stoptime(start_time)

        # Print citation
        print_citation(self.config)

    def _require_paleos_tables(self):
        """Stop before any solve when a table of the Zalmoxis EOS set is missing."""
        if self.config.interior_struct.module == 'zalmoxis':
            from proteus.interior_struct.zalmoxis import require_paleos_tables

            require_paleos_tables(self.config, self.directories['output'])

    def extract_archives(self):
        """
        Extract archived data files in subfolders of the output directory
        """
        archive.extract(self.directories['output/data'], remove_tar=True)

    def create_archives(self):
        """
        Pack data files in subfolders of the output directory into archival tar files
        """
        archive.create(self.directories['output/data'])

    def observe(self):
        # Load data from helpfile. Read it before unpacking the archive, so a
        # run this cannot postprocess is left archived as it was found.
        from proteus.utils.coupler import (
            GetPostprocessingKeys,
            HelpfileRow,
            ReadHelpfileFromCSV,
            helpfile_path,
        )

        hf_all = ReadHelpfileFromCSV(
            self.directories['output'], required_columns=GetPostprocessingKeys()
        )

        # Check length
        if len(hf_all) < 1:
            raise Exception('Simulation is too short to be postprocessed')

        # Extract archived data
        self.extract_archives()

        # Get last row. Wrapped so a column outside the postprocessing set,
        # which the check above does not cover, still reports itself.
        hf_row = HelpfileRow(
            hf_all.iloc[-1].to_dict(), helpfile_path(self.directories['output'])
        )

        # Run observations pipeline, typically invoked via CLI
        from proteus.observe.wrapper import run_observe

        run_observe(hf_row, self.config, self.directories)

    def _write_chemistry_target_snapshot(self) -> bool:
        """Write the atmosphere snapshot of a step that reaches a target of `atmos_chem.times`.

        With a list or a table of targets, offline chemistry then finds a snapshot at each
        target row, not only the snapshots written every `params.out.write_mod` steps. The
        init stage, whose rows all hold t = 0, writes none. The helpfile is written with it,
        so a resume sees the row of the snapshot and treats it like any other row without
        an interior snapshot. Returns whether one was written.
        """
        from proteus.atmos_chem.common import chem_targets_crossed
        from proteus.atmos_clim.wrapper import write_atmosphere_snapshot
        from proteus.utils.coupler import WriteHelpfileToCSV

        if self.init_stage or not self.config.atmos_chem.module:
            return False
        if not chem_targets_crossed(self.hf_all, self.config.atmos_chem.times):
            return False
        logging.getLogger('fwl.' + __name__).info(
            'Writing the atmosphere snapshot for a chemistry target'
        )
        write_atmosphere_snapshot(self.atmos_o, self.config, self.directories, self.hf_row)
        self._save_orbit()
        WriteHelpfileToCSV(self.directories['output'], self.hf_all)
        return True

    def _postprocess_chemistry(self, hf_all, network_compiled: bool = False):
        """Run atmospheric chemistry at the snapshots set by `atmos_chem.times`.

        The one chemistry stage for the end of a run and for `proteus offchem`.
        Snapshots in the data archive are unpacked first, and snapshots without
        an atmosphere (after desiccation) are left out by `run_chemistry`.
        With ``network_compiled``, VULCAN uses the network compiled already.
        """
        from proteus.atmos_chem.wrapper import run_chemistry

        if archive.archive_exists(self.directories['output/data'], ignore_warnings=True):
            self.extract_archives()
        return run_chemistry(self.directories, self.config, hf_all, network_compiled)

    def offline_chemistry(self, network_compiled: bool = False):
        # Load data from helpfile. Read it before unpacking the archive, so a
        # run this cannot postprocess is left archived as it was found.
        from proteus.utils.coupler import (
            GetPostprocessingKeys,
            ReadHelpfileFromCSV,
            vulcan_problem,
        )

        if problem := vulcan_problem(self.config):
            raise EnvironmentError(problem)

        hf_all = ReadHelpfileFromCSV(
            self.directories['output'], required_columns=GetPostprocessingKeys()
        )

        # Check length
        if len(hf_all) < 1:
            raise Exception('Simulation is too short to be postprocessed')

        # Run offline chemistry at atmos_chem.times, whatever atmos_chem.mode is
        result = self._postprocess_chemistry(hf_all, network_compiled)

        # Refresh the chemistry plot
        if result is not None:
            from proteus.plot.cpl_chem_atmosphere import plot_chem_atmosphere_entry

            plot_chem_atmosphere_entry(self)

        # return the dataframe
        return result
