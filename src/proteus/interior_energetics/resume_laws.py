"""Keep the interior and AGNI laws of a resumed run.

``init_coupler.toml`` in the run directory records the config the run last started
with as loaded, with ``RECORD_OVERRIDES`` applied. ``Proteus.start()`` writes it again on every
start (a resume after its first interior step, once every resume check has passed), so a
resume compares the new config with it first. A changed ``separation_viscosity``, ``separation_buoyancy``
or ``separation_heat`` would switch the drainage of the melt, or the heat it carries, at the resume
row; the resume stops unless ``interior_energetics.aragog.allow_resume_law_change`` is set. The heat
acts only in the gravitational separation, so it is not compared when ``trans_grav_sep`` is off in
the run and in the resume.

An AGNI run keeps its helium density law, moist convection switch and stop coefficient on
resume with AGNI. The Aragog permission does not apply. Missing keys imply the van der Waals
helium law, dry convection and no stop.
An explicit JANUS or dummy record has no active AGNI settings.

The mesh end cells (``cmb_cell_thickness``, ``surface_cell_thickness``) must stay: the
snapshot entropy is put back node by node, so other end cells would move every node. The
allow switch does not cover them. A record without a cell field does not tell the mesh of
the run; ``aragog_resume.refuse_another_mesh`` then compares the radii of the snapshot. The
fields of ``UNRECORDED_RHEOLOGY`` are laws like the two above when the rheology is on in the run
and in the resume. ``separation_subcell`` is one too; a record without it ran with the cell means.

``interior_energetics.aragog.core_module.ra_crit_cmb`` is a law of a run with
``core_bc = 'core_module'`` on both sides; a record without it ran under 450. The weight of
``'phase'`` comes from Aragog: a run resumed with fwl-aragog 26.12.14 or later takes the weight
of that version from the resume row on, with no check.

The heat law of the solid iron (``core_module.solid_creep`` and its ``solid_viscosity``) is a law
of the same runs; a record without it ran without a solid layer. With a layer in both parts of the
run, the conductivity ``core_module.k_core`` belongs to the law.

The core temperature law (``core_module.adiabat_mode``, and with ``'power_law'`` its exponent and
pressure shift) is a law of every run with the Zalmoxis structure, because the core temperature
table of the structure follows it. With ``core_bc = 'core_module'``, which needs
that structure, it also sets the heat content of the core. A record without it ran under ``'exact'``.

``interior_struct.zalmoxis.gas_pressure`` is a law of every run: with another rule the mantle would
take up or lose the gas since the last solve at the resume row. A record without it ran under
``'last_solve'``, also one that lost its interior table.

``interior_energetics.mixing_length`` is a law of an Aragog and of a SPIDER run alike; a record of
either module or of no named module holds it, one of a module without convection does not.
``interior_energetics.melt_viscosity`` is a law of every run, because the surface layer over a dummy
interior reads it too; a record without it ran under ``'constant'``.

A record that names the Aragog module and lacks ``separation_viscosity`` counts as
aragog's ``'melt'``, one without ``separation_heat`` as ``'interval'``, and one with the rheology on and without a field of ``UNRECORDED_RHEOLOGY`` as the value there. A record of another interior module holds no
Aragog law but the core temperature law, which a Zalmoxis structure reads for every interior module.
Any other separation law, or a mixing length, that the record does not hold must be set in the
config file of the resume; the allow switch does not stand in for a missing record.
"""

from __future__ import annotations

import json
import logging
import os
import tomllib

from proteus.config._atmos_clim import Agni

log = logging.getLogger('fwl.' + __name__)

LAW_FIELDS = ('separation_viscosity', 'separation_buoyancy', 'separation_heat')
# The law that an aragog run without the field in its record ran under.
UNRECORDED_LAW = {'separation_viscosity': 'melt', 'separation_heat': 'interval'}
RHEOLOGY_KEY = 'interior_energetics.aragog.rheology.enabled'
LID_KEY = 'interior_energetics.aragog.lid_mush_base'
SUBCELL_KEY = 'interior_energetics.aragog.separation_subcell'
MIXING_KEY = 'interior_energetics.mixing_length'
MELT_VISCOSITY_KEY = 'interior_energetics.melt_viscosity'
GAS_KEY = 'interior_struct.zalmoxis.gas_pressure'
MLT_MODULES = ('aragog', 'spider')  # modules with a mixing-length flux
MESH_FIELDS = ('cmb_cell_thickness', 'surface_cell_thickness')
UNRECORDED_AGNI = {'convection_moist': False, 'convection_kstop': None, 'helium_table': False}
# The laws of the CMB heat flux a core_module record without the setting ran under.
UNRECORDED_CMB_LAWS = {
    'ra_crit_cmb': 450.0,
    'solid_creep': 'none',
    'solid_viscosity': 'none',
    'k_core': 130.0,
}
CORE_KEY = 'interior_energetics.aragog.core_module'
# The rheology values a record without the field ran under.
UNRECORDED_RHEOLOGY = {
    'activation_energy': None,
    'activation_volume': 0.0,
    'activation_volume_decay_pressure': float('inf'),
    'mlt_bottom_slope': 1.0,
    'g_homologous': 25.0,
    't_sol_0': 1400.0,
    'arrhenius_t_ref': 1600.0,
    's_top_inf': 0.22,
    'c_theta': 0.15,
}
# The permission to switch a separation law holds for one resume, so the record keeps it off.
RECORD_OVERRIDES = {'interior_energetics.aragog.allow_resume_law_change': False}


class ResumeSeparationLawError(RuntimeError):
    """A resume would change a law of the recorded run."""


def _read_config(path) -> dict:
    """Read the TOML file or return an empty dict if the file is absent.

    An unreadable file or invalid interior table raises ResumeSeparationLawError.
    """
    try:
        with open(path, 'rb') as f:
            raw = tomllib.load(f)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as error:
        raise ResumeSeparationLawError(f'Cannot read {path}: {error}') from error
    interior = raw.get('interior_energetics', {})
    if not isinstance(interior, dict):
        raise ResumeSeparationLawError(f'Invalid interior_energetics table in {path}')
    return raw


def _gas_pressure(path, record: dict, interior: dict) -> str | None:
    """Rule of the mantle pressure in the record at ``path`` with the table ``interior`` of the
    interior: ``'last_solve'`` where only the rule is missing, None without both tables."""
    structure = record.get('interior_struct', {})
    if not isinstance(structure, dict):
        raise ResumeSeparationLawError(f'Invalid interior_struct table in {path}')
    zalmoxis = structure.get('zalmoxis', {})
    if not isinstance(zalmoxis, dict):
        raise ResumeSeparationLawError(f'Invalid interior_struct.zalmoxis table in {path}')
    return zalmoxis.get('gas_pressure', 'last_solve') if structure or interior else None


def _sets(path, key: str) -> bool:
    """Whether the config file at ``path`` sets the dotted key."""
    table = _read_config(path)
    for part in key.split('.'):
        if not isinstance(table, dict) or part not in table:
            return False
        table = table[part]
    return True


def _aragog_table(interior: dict) -> tuple[str | None, dict]:
    """Return the module name and Aragog table from an interior record."""
    aragog = interior.get('aragog')
    module = interior.get('module')
    return module if isinstance(module, str) else None, aragog if isinstance(
        aragog, dict
    ) else {}


def _where(stored_path: str, module, modules=('aragog',)) -> str:
    """The record named in a refusal, with why it holds no law when its module is not in ``modules``."""
    if module is None:
        return f'{stored_path}, which is missing or names no interior module'
    if module not in modules:
        return f'{stored_path}, which names interior module {module!r}'
    return stored_path


def _unrecorded(key: str, stored_path: str, module, config_path) -> str:
    """Refusal text for a law the run did not record."""
    where = _where(stored_path, module)
    if module != 'aragog':
        hint = 'the law of the run is unknown'
    else:
        hint = (
            "a run without the field ran under 'solid' with an aragog below 26.10.22 and "
            "under 'mixture' from 26.10.22 (the 'aragog version' line of the run's "
            'proteus_NN.log files written before this attempt)'
        )
    return (
        f'{key} is not recorded in {where}: {hint}; set it in {config_path} to the law the '
        'run used (allow_resume_law_change does not cover a law the run did not record)'
    )


def _agni_value(value) -> str:
    """Spell the boolean or coefficient as it appears in the TOML file."""
    return '"none"' if value is None else json.dumps(value)


def _check_agni(atmosphere, record, stored_path, config_path, refusals) -> None:
    """Keep the active AGNI laws, even when an Aragog law can change."""
    if atmosphere.module != 'agni':
        return
    stored = record.get('atmos_clim', {})
    if not isinstance(stored, dict):
        raise ResumeSeparationLawError(f'Invalid atmos_clim table in {stored_path}')
    module = stored.get('module', 'agni')
    if module in ('dummy', 'janus'):
        return
    if module != 'agni':
        raise ResumeSeparationLawError(f'Invalid atmos_clim.module in {stored_path}')
    agni = stored.get('agni', {})
    if not isinstance(agni, dict):
        raise ResumeSeparationLawError(f'Invalid atmos_clim.agni table in {stored_path}')
    try:
        old = Agni(**{k: agni.get(k, v) for k, v in UNRECORDED_AGNI.items()})
    except ValueError as error:
        raise ResumeSeparationLawError(
            f'Invalid AGNI settings in {stored_path}: {error}'
        ) from error
    if type(old.helium_table) is not bool:
        raise ResumeSeparationLawError(
            f'Invalid AGNI settings in {stored_path}: helium_table must be true or false'
        )
    if old.convection_kstop is not None and not old.convection_moist:
        raise ResumeSeparationLawError(
            f'Invalid AGNI settings in {stored_path}: convection_kstop requires convection_moist = true'
        )
    for field in UNRECORDED_AGNI:
        before, after = getattr(old, field), getattr(atmosphere.agni, field)
        if before == after:
            continue
        key = f'atmos_clim.agni.{field}'
        where = (
            f'in {config_path}'
            if _sets(config_path, key)
            else f'(the default without {key} in {config_path})'
        )
        source = (
            f'from {stored_path}'
            if field in agni
            else f'assumed because {stored_path} does not record {key}'
        )
        refusals.append(
            f'{key} is {_agni_value(after)} {where}. '
            f'Resume with {key} = {_agni_value(before)} ({source}).'
        )


def _check_mesh(aragog, stored, stored_path, config_path, refusals, notes) -> None:
    """Refuse a resume on other mesh end cells than the run's; warn where they are unknown."""
    old = {f: stored[f] for f in MESH_FIELDS if f in stored}
    # with no CMB cell on either side, 0 and 'uniform' at the surface are both the uniform mesh
    no_cmb = old.get('cmb_cell_thickness') == aragog.cmb_cell_thickness == 0
    for field in MESH_FIELDS:
        new = getattr(aragog, field)
        if field not in old:
            notes.append(
                (
                    logging.WARNING,
                    f'interior_energetics.aragog.{field} is not recorded in {stored_path}; the '
                    'resume checks its mesh against the radii of the interior snapshot when the '
                    'snapshot holds them',
                )
            )
            continue
        if old[field] == new or (
            no_cmb
            and field == 'surface_cell_thickness'
            and old[field] in (0, 'uniform')
            and new in (0, 'uniform')
        ):
            continue
        refusals.append(
            f'interior_energetics.aragog.{field} is {new!r} in {config_path}, but the run was '
            f'written with {old[field]!r} ({stored_path}); the snapshot entropy is put back node by '
            f'node, so the resume must keep the mesh of the run: set it to {old[field]!r} '
            '(allow_resume_law_change does not cover the mesh)'
        )


def check_resume_separation_laws(
    config, config_path, output_dir
) -> list[tuple[str, object, object]]:
    """Compare the interior and AGNI laws with those the run recorded.

    Parameters
    ----------
    config : proteus.config.Config
        Configuration of the resume.
    config_path : str or pathlib.Path
        Config file of the resume, read to see which laws it sets.
    output_dir : str or pathlib.Path
        Run directory holding the ``init_coupler.toml`` of the earlier start.

    Returns
    -------
    list of tuple
        ``(field, recorded value, new value)`` for each law the resume changes; empty
        when the laws stay. Every resume checks the melt viscosity and mantle pressure
        laws. The core temperature check applies to Zalmoxis, the mixing length check
        to Aragog and SPIDER. The AGNI checks do not depend on the interior.

    Raises
    ------
    ResumeSeparationLawError
        If a checked AGNI setting changes, an interior law changes without permission,
        or a required law is absent from both files. Nothing is logged then.
    """
    stored_path = os.path.join(output_dir, 'init_coupler.toml')
    record = _read_config(stored_path)
    table = record.get('interior_energetics', {})
    module, stored = _aragog_table(table)
    blank_record = module is None and not stored  # missing, or no module and no Aragog table
    # Kept for a record of any module, because a Zalmoxis structure reads it for each of them.
    core = stored.get('core_module')
    recorded_core = core if isinstance(core, dict) else {}
    if module not in (None, 'aragog'):  # a record of another module holds no Aragog law
        stored = {}
    aragog = config.interior_energetics.aragog
    in_file = _aragog_table(_read_config(config_path).get('interior_energetics', {}))[1]
    switches, refusals, notes = [], [], []
    _check_agni(config.atmos_clim, record, stored_path, config_path, refusals)

    def switch(field, key, old, new, source=''):
        """Record a changed law: a switch with a warning when allowed, else a refusal."""
        switches.append((field, old, new))
        if field == 'rheology.activation_energy':
            # TOML has no null value. This field uses the string 'none'.
            old, new = ('none' if value is None else value for value in (old, new))
        if aragog.allow_resume_law_change:
            notes.append(
                (
                    logging.WARNING,
                    f'Resume switches {key} from {old!r} to {new!r} (allow_resume_law_change = true)',
                )
            )
        else:
            where = f'in {config_path}'
            if not _sets(config_path, key):
                where = f'(the default; {config_path} does not set it)'
            if key == RHEOLOGY_KEY:
                if isinstance(stored.get('rheology'), dict):
                    hint = (
                        f'replace all rheology settings in {config_path}, including dotted keys, '
                        f'with the [interior_energetics.aragog.rheology] table from {stored_path}'
                    )
                else:
                    hint = f'remove all rheology settings from {config_path}, including dotted keys'
            else:
                old_toml = str(old).lower() if isinstance(old, bool) else repr(old)
                hint = f'set it to {old_toml}'
            refusals.append(
                f'{key} is {new!r} {where}, but the run was written with {old!r}{source}; '
                f'{hint} to keep the law, or set interior_energetics.aragog.'
                'allow_resume_law_change = true to switch it at the resume'
            )

    def note_unrecorded(key, new):
        """Note a law that the record does not hold and that goes on unchecked."""
        msg = f'{key} is not recorded for this run; it resumes under {new!r}'
        notes.append((logging.INFO, msg))

    if config.interior_struct.module == 'zalmoxis':
        if blank_record:
            note_unrecorded(f'{CORE_KEY}.adiabat_mode', aragog.core_module.adiabat_mode)
        else:
            for field, old, new in _adiabat_changes(recorded_core, aragog.core_module):
                switch(f'core_module.{field}', f'{CORE_KEY}.{field}', old, new)
    old, new = (
        _gas_pressure(stored_path, record, table),
        config.interior_struct.zalmoxis.gas_pressure,
    )
    if old is None:
        note_unrecorded(GAS_KEY, new)
    elif old != new:
        switch('gas_pressure', GAS_KEY, old, new, f' ({stored_path})')
    new = config.interior_energetics.melt_viscosity
    if not table:
        note_unrecorded(MELT_VISCOSITY_KEY, new)
    elif (old := table.get('melt_viscosity', 'constant')) != new:
        switch('melt_viscosity', MELT_VISCOSITY_KEY, old, new, f' ({stored_path})')
    if config.interior_energetics.module not in MLT_MODULES:
        return _finish(switches, refusals, notes)

    new = config.interior_energetics.mixing_length
    recorded = table if module in (None, *MLT_MODULES) else {}
    if 'mixing_length' in recorded:
        old = recorded['mixing_length']
        if old != new:
            switch('mixing_length', MIXING_KEY, old, new, f' ({stored_path})')
    elif _sets(config_path, MIXING_KEY):
        note_unrecorded(MIXING_KEY, new)
    else:
        refusals.append(
            f'{MIXING_KEY} is not recorded in {_where(stored_path, module, MLT_MODULES)}: the '
            f'mixing length of the run is unknown; set it in {config_path} to the value the run '
            'used (allow_resume_law_change does not cover a law the run did not record)'
        )
    if config.interior_energetics.module != 'aragog':
        return _finish(switches, refusals, notes)

    separates = config.interior_energetics.trans_grav_sep or table.get('trans_grav_sep', True)
    for field in LAW_FIELDS:
        if field == 'separation_heat' and not separates:
            continue
        key = f'interior_energetics.aragog.{field}'
        new = getattr(aragog, field)
        if field in stored:
            old, source = stored[field], stored_path
        elif field in UNRECORDED_LAW and module == 'aragog':
            old = UNRECORDED_LAW[field]
            source = f'not recorded in {stored_path}: the law of a run without the field'
        elif field in in_file:
            note_unrecorded(key, new)
            continue
        else:
            refusals.append(_unrecorded(key, stored_path, module, config_path))
            continue
        if old != new:
            switch(field, key, old, new, f' ({source})')
    # A record without the rheology table ran with the rheology off, one without lid_mush_base
    # or separation_subcell with that switch off; with no Aragog table at all none is known.
    if blank_record:
        note_unrecorded(RHEOLOGY_KEY, aragog.rheology.enabled)
        note_unrecorded(LID_KEY, aragog.lid_mush_base)
        note_unrecorded(SUBCELL_KEY, aragog.separation_subcell)
    else:
        rheology = stored.get('rheology')
        old = rheology.get('enabled', False) if isinstance(rheology, dict) else False
        if old != aragog.rheology.enabled:
            switch('rheology.enabled', RHEOLOGY_KEY, old, aragog.rheology.enabled)
        for field, key in (('lid_mush_base', LID_KEY), ('separation_subcell', SUBCELL_KEY)):
            old, new = bool(stored.get(field, False)), getattr(aragog, field)
            if old != new:
                switch(field, key, old, new)
    _check_mesh(aragog, stored, stored_path, config_path, refusals, notes)
    rheology = stored.get('rheology')
    if aragog.rheology.enabled and isinstance(rheology, dict) and rheology.get('enabled'):
        for field, unrecorded in UNRECORDED_RHEOLOGY.items():
            old, new = rheology.get(field, unrecorded), getattr(aragog.rheology, field)
            if field == 'activation_energy' and old == 'none':
                old = None
            if old != new:
                key = f'interior_energetics.aragog.rheology.{field}'
                switch(f'rheology.{field}', key, old, new)
    if aragog.core_bc == 'core_module' and stored.get('core_bc') == 'core_module':
        for field, old, new in _cmb_law_changes(recorded_core, aragog.core_module):
            switch(f'core_module.{field}', f'{CORE_KEY}.{field}', old, new)
    return _finish(switches, refusals, notes)


def _cmb_law_changes(recorded, core) -> list[tuple[str, object, object]]:
    """Return ``(field, recorded value, new value)`` for each changed law of the CMB heat flux.

    The conductivity ``k_core`` [W m-1 K-1] counts only when both runs have a solid layer.
    """
    layers = 'none' not in (recorded.get('solid_creep', 'none'), core.solid_creep)
    changes = [
        (field, recorded.get(field, unrecorded), getattr(core, field) or 'none')
        for field, unrecorded in UNRECORDED_CMB_LAWS.items()
        if layers or field != 'k_core'
    ]
    # No CMB law is a boolean, and True == 1.0 in Python.
    return [c for c in changes if isinstance(c[1], bool) or c[1] != c[2]]


def _adiabat_changes(recorded, core) -> list[tuple[str, object, object]]:
    """Return ``(field, recorded value, new value)`` for each changed core temperature setting.

    The exponent and the shift [Pa] count only when both runs use the pressure law.
    """
    mode = recorded.get('adiabat_mode', 'exact')
    if mode != core.adiabat_mode:
        return [('adiabat_mode', mode, core.adiabat_mode)]
    if mode == 'exact':
        return []
    changes = (
        (field, recorded.get(field), getattr(core, field))
        for field in ('adiabat_exponent', 'adiabat_pressure_shift')
    )
    return [change for change in changes if change[1] != change[2]]


def _finish(switches, refusals, notes) -> list[tuple[str, object, object]]:
    """Raise the collected refusals, or log the notes and return the switches."""
    if refusals:
        raise ResumeSeparationLawError('Resume refused:\n  ' + '\n  '.join(refusals))
    for level, note in notes:
        log.log(level, note)
    return switches
