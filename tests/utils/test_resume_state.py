"""Every attribute that holds the state of a run is on a list, sorted by what a resume does with it.

A resumed run equals the uninterrupted run only when each value that outlives a pass of the
main loop is restored, or cannot change a result. The tests read the source of ``src/proteus``
and collect the attributes that any module sets on ``Proteus``, ``Interior_t`` (``interior_o``)
and ``Atmos_t`` (``atmos_o``). A new attribute fails here until it is on one of the 2 lists.

Contract clauses:

- ``SETTLED``: restored by the resume, built again from the config, the tables or the last row,
  or without effect on a result.
- ``LOST``: a resume starts without it and a resumed run can differ, only in the case named there.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import proteus

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

SETTLED = {
    'Proteus': """
        agni_deadlock_max atmos_o atmos_stall_enabled atmos_stall_max config config_path
        crystallized desiccated directories dry_gravity_warned finished_both hf_all hf_row
        impact_chain impact_events init_stage interior_o lid_sealed lockfile loops o_trace_stop
        star_fl star_modern_fl star_modern_wl star_props star_struct star_wl stellar_track tides_o
    """,
    'Interior_t': """
        _adiabat_eos_cache _adiabat_melt_curve _adiabat_melt_model _core_heat_pre_impact
        _core_refit_pending _frozen_core_* _jax_bc _jax_eos _jax_params _last_T_core
        _last_T_core_status _last_T_shell _last_dSdr_cmb _last_dSdr_cmb_status _last_entropy
        _spider_cumulative_time _spider_eos_dir _stale_struct_steps _tau_drain_cap_valid
        _tau_drain_invalid_warned aragog_solver bulk bulk_liq bulk_visc bulkd density dt
        dt_hysteresis_next dt_hysteresis_remaining eddy_diff_b escape_dt_limit g_b ic
        impact_reset lid_cap_resolve_wall lid_cap_resolves lookup_cp_melt lookup_cp_solid
        lookup_rho_melt mass nlev_b nlev_s perm phi phi_b porosity pres radius redox_state
        remelt_pending_reset rho_b rho_melt_b rho_solid_b shear t_next_impact temp
        temp_profile timestep_clamped trap_record trap_seed_snapshot trap_snapshot visc
    """,
    'Atmos_t': '_atm converged escape_profile_current levels_stale_iters nonphysical_iters',
}

LOST = {
    'Proteus': {
        '_baseline_structure_done': 'the first structure solve after the start-up failed',
        'agni_deadlock_count': 'AGNI failed in the steps before the stop',
        'finished_prev': 'the stop came between the 2 confirmations of params.stop.strict',
        'last_write_time': 'params.out.dt_write_rel > 0',
    },
    'Interior_t': {
        '_core_budget_end': 'core heat ledger columns',
        '_core_heat_end': 'core heat ledger columns',
        '_core_impact_booked': 'Aragog failed after a core heat booking',
        '_core_impact_heat': 'Aragog failed after a core heat booking',
        '_core_struct_booked': 'Aragog failed after a core heat booking',
        '_core_t_end': 'core heat ledger columns',
        'aragog_fail_count': 'Aragog failed in the steps before the stop',
        'aragog_step_progress': 'Aragog reached less than 1 % of its steps',
        'spider_fail_count': 'SPIDER failed in the steps before the stop',
        'structure_stale': 'a structure solve failed after the snapshot',
        'tides': 'heat_tidal = true: stored with 8 digits',
        'zalmoxis_fail_count': 'Zalmoxis failed in the steps before the stop',
    },
    'Atmos_t': {
        '_atm_janus_last': 'JANUS: stored as float32',
        'escape_profile': 'the snapshot of the last converged solve is missing',
        'fluxes_converged': 'the first atmosphere solve after the resume fails',
        'levels_converged': 'the first atmosphere solve after the resume fails',
        'levels_source': 'the first atmosphere solve after the resume fails',
        'solves_seen': 'the first atmosphere solve after the resume fails',
    },
}

_HOLDERS = {'interior_o': 'Interior_t', 'atmos_o': 'Atmos_t', 'handler': 'Proteus'}


def _holder(node, cls):
    """Class whose instance ``node`` names, or None."""
    if isinstance(node, ast.Attribute):
        return _HOLDERS.get(node.attr) if node.attr != 'handler' else None
    if isinstance(node, ast.Name):
        return cls if node.id == 'self' and cls in SETTLED else _HOLDERS.get(node.id)
    return None


def _written(node):
    """Attribute nodes that an assignment target writes, also through an index or a tuple."""
    if isinstance(node, (ast.Tuple, ast.List)):
        return [a for part in node.elts for a in _written(part)]
    if isinstance(node, (ast.Subscript, ast.Starred)):
        return _written(node.value)
    return [node] if isinstance(node, ast.Attribute) else []


def _attributes(source):
    """Pairs (class, attribute) that ``source`` sets; an f-string name ends in ``*``."""
    found = set()

    def visit(node, cls):
        cls = node.name if isinstance(node, ast.ClassDef) else cls
        targets = getattr(node, 'targets', None) or [getattr(node, 'target', None)]
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            for attr in (a for t in targets for a in _written(t)):
                found.add((_holder(attr.value, cls), attr.attr))
        if isinstance(node, ast.Call) and getattr(node.func, 'id', None) == 'setattr':
            name = node.args[1]
            if isinstance(name, ast.JoinedStr) and isinstance(name.values[0], ast.Constant):
                found.add((_holder(node.args[0], cls), name.values[0].value + '*'))
        for child in ast.iter_child_nodes(node):
            visit(child, cls)

    visit(ast.parse(source), None)
    return {(cls, name) for cls, name in found if cls is not None}


def _listed():
    return [(cls, name) for cls, names in SETTLED.items() for name in names.split()] + [
        (cls, name) for cls, names in LOST.items() for name in names
    ]


def test_every_state_attribute_of_a_run_is_on_one_list():
    """An attribute that a module sets on the run, the interior or the atmosphere is on exactly
    1 of the 2 lists, and a listed name still exists. A new one needs an answer to: what does
    a resume do with it? Store it per snapshot in full precision and restore it before the
    first step (SETTLED), or name the case in which the resumed run differs (LOST)."""
    root = Path(proteus.__file__).parent
    found = set().union(*(_attributes(f.read_text()) for f in root.rglob('*.py')))
    found = {
        (cls, name)
        for cls, name in found
        if not name.startswith('_frozen_core_') or '*' in name
    }
    listed = _listed()
    assert sorted(found - set(listed)) == [], 'new run state without an answer for a resume'
    assert sorted(set(listed) - found) == [], 'listed state that no module sets'
    assert len(listed) == len(set(listed))


def test_the_scan_sees_each_way_to_set_an_attribute():
    """Plain, indexed, augmented, tuple and named-by-f-string writes count, through a local
    name or an attribute path; a read, a local variable and another object do not."""
    source = """
class Proteus:
    def step(self, handler):
        self.a = 1
        self.interior_o.b[0] = self.unread
        x, self.atmos_o.c = 1, 2
        other.d = 3
def f(interior_o, handler):
    interior_o.e += interior_o.unread
    handler.g = 1
    setattr(interior_o, f'_h_{1}', 2)
"""
    assert _attributes(source) == {
        ('Proteus', 'a'),
        ('Interior_t', 'b'),
        ('Atmos_t', 'c'),
        ('Interior_t', 'e'),
        ('Proteus', 'g'),
        ('Interior_t', '_h_*'),
    }
