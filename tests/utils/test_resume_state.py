"""Every attribute that holds the state of a run has an answer to: what does a resume do with it?

A resumed run equals the uninterrupted run only when each value that outlives a pass of the
main loop is restored, or cannot change a result. The tests read the source of ``src/proteus``
and collect the attributes that it writes on ``Proteus``, ``Interior_t`` and ``Atmos_t``.

Contract clauses:

- ``SETTLED``: a complete snapshot, the config, the tables or the rows give it back, or it has no
  effect on a result.
- ``LOST``: a resume can differ from the uninterrupted run, only in the case that is the key.
- A name in ``<>`` is the expression of a ``setattr`` whose names the function does not spell
  out: `_frozen_core_*` takes them from the table that the snapshot is written with.

The scan goes by the variable names in ``_HOLDERS``. It does not see a write through another
name, through ``__dict__`` or through a method of the value such as ``append``.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

SETTLED = {
    'Proteus': """
        agni_deadlock_max atmos_o atmos_stall_enabled atmos_stall_max config_path
        desiccated dry_gravity_warned finished_both hf_all hf_row impact_chain impact_events
        init_stage interior_o lid_sealed lockfile loops o_trace_stop star_fl star_modern_fl
        star_modern_wl star_props star_struct star_wl stellar_track
    """,
    'Interior_t': """
        <f'_frozen_core_{name}'> _adiabat_eos_cache _adiabat_melt_curve
        _adiabat_melt_model _core_heat_pre_impact _core_refit_pending _frozen_core_length_scale
        _frozen_core_m_core _frozen_core_p_cen
        _frozen_core_rho_cen _jax_bc _jax_eos _jax_params _last_T_core _last_T_core_status
        _last_T_shell _last_dSdr_cmb _last_dSdr_cmb_status _last_entropy
        _spider_cumulative_time _spider_eos_dir _stale_struct_steps _tau_drain_cap_valid
        _tau_drain_invalid_warned dt dt_hysteresis_next
        dt_hysteresis_remaining escape_dt_limit ic lid_cap_resolve_wall lid_cap_resolves
        lookup_cp_melt lookup_cp_solid lookup_rho_melt nlev_b nlev_s
        remelt_pending_reset t_next_impact temp_profile timestep_clamped
        trap_seed_snapshot trap_snapshot
    """,
    'Atmos_t': """
        _atm_janus_last converged escape_profile_current fluxes_converged
        levels_source levels_stale_iters nonphysical_iters
    """,
}

LOST = {
    'Proteus': {
        'no structure update after the start-up has converged yet': '_baseline_structure_done',
        'AGNI failed at a frozen interior before the stop': 'agni_deadlock_count',
        'a row of the initial stage reached phi_crit, or an impact added no rock': 'crystallized',
        'more than 1 impact: the masses are added in another order (last bits)': 'config',
        'SPIDER: dummy structure, or a mesh change over several steps goes on': 'directories',
        'the stop came between the 2 confirmations of params.stop.strict': 'finished_prev',
        'params.out.dt_write_rel > 0': 'last_write_time',
        'star_planet_model = "sp1d", or no readable orbit snapshot': 'tides_o',
    },
    'Interior_t': {
        'a structure update waits at the stop': 'aragog_solver',
        'core heat ledger columns of the first step after the resume': """
            _core_budget_end _core_heat_end _core_t_end
        """,
        'Aragog failed after a core heat booking': """
            _core_impact_booked _core_impact_heat _core_struct_booked
        """,
        'the solver failed in the steps before the stop': """
            aragog_fail_count spider_fail_count zalmoxis_fail_count
        """,
        'Aragog advances less than 1 % of the requested time in 20 steps around the stop': """
            aragog_step_progress
        """,
        'a structure solve after the snapshot failed or recovered, or the flag file is lost': """
            structure_stale
        """,
        'tides without an orbit snapshot: none, or 8 digits of another step': 'tides',
        'the first interior solve after the resume fails (phi: also in the case of tides)': """
            bulk bulk_liq bulk_visc bulkd density eddy_diff_b g_b mass perm phi phi_b
            porosity pres radius rho_b rho_melt_b rho_solid_b shear temp visc
        """,
        'dummy interior: the last row is the row of an impact': 'impact_reset',
        'the snapshot lacks the record (a warning says so)': 'redox_state trap_record',
    },
    'Atmos_t': {
        'JANUS (stored as float32), or no snapshot of a converged solve': 'escape_profile',
        'boundary interior with atm_heat_capacity_const = false': '_atm',
        'an atmosphere solve fails before each level is set again': """
            levels_converged solves_seen
        """,
    },
}

_HOLDERS = {
    'handler': 'Proteus',
    'interior': 'Interior_t',
    'interior_o': 'Interior_t',
    'int_o': 'Interior_t',
    'atmos_o': 'Atmos_t',
}


def _setattr_names(name, function):
    """Attribute names of a ``setattr`` in ``function``: the literal, or the strings that a loop
    or an assignment binds the variable to, or else the expression in ``<>``."""
    if isinstance(name, ast.Constant):
        return {name.value}
    text = ast.unparse(name).replace(' ', '')
    bound = []
    for node in ast.walk(function):
        match node:
            case ast.For(target=target, iter=value) | ast.Assign(targets=[target], value=value):
                if text in ast.unparse(target).strip('()').split(', '):
                    bound += ast.walk(value)
    return {n.value for n in bound if isinstance(getattr(n, 'value', 0), str)} or {f'<{text}>'}


def _state_writes(source):
    """Pairs (class, attribute) that ``source`` writes on an object that holds run state."""
    found = set()
    for top in ast.parse(source).body:
        cls = getattr(top, 'name', None)
        holders = {**_HOLDERS, 'self': cls if cls in SETTLED else None}
        functions = [f for f in ast.walk(top) if isinstance(f, ast.FunctionDef)]
        scope = {id(node): f for f in functions for node in ast.walk(f)}  # the innermost one
        for node in ast.walk(top):
            match node:
                case ast.Call(func=ast.Name(id='setattr'), args=[holder, name, _]):
                    attrs = _setattr_names(name, scope.get(id(node), top))
                case ast.Attribute(ctx=ast.Store()) | ast.Subscript(ctx=ast.Store()):
                    while isinstance(node, ast.Subscript):
                        node = node.value
                    if not isinstance(node, ast.Attribute):
                        continue
                    holder, attrs = node.value, {node.attr}
                case _:
                    continue
            if owner := holders.get(getattr(holder, 'id', getattr(holder, 'attr', ''))):
                found |= {(owner, attr) for attr in attrs}
    return found


def test_every_state_attribute_of_a_run_is_on_one_list():
    """An attribute that a module writes on the run, the interior or the atmosphere is on
    exactly 1 of the 2 lists, and a listed name still exists. For a new one: store it per
    snapshot in full precision and restore it before the first step (SETTLED), or name the
    case in which the resumed run differs (LOST)."""
    root = Path(__file__).resolve().parents[2] / 'src' / 'proteus'
    found = set().union(*(_state_writes(f.read_text()) for f in root.rglob('*.py')))
    listed = [(cls, name) for cls, names in SETTLED.items() for name in names.split()]
    for cls, cases in LOST.items():
        listed += [(cls, name) for names in cases.values() for name in names.split()]
    names = set(listed)
    assert sorted(found - names) == [], 'new run state without an answer for a resume'
    assert sorted(names - found) == [], 'listed state that no module writes'
    assert len(listed) == len(names), 'a name is on both lists or listed twice'


def test_the_scan_sees_each_way_to_write_an_attribute():
    """Plain, indexed, augmented, tuple and loop targets and ``setattr`` count, through a local
    name or an attribute path, and a ``setattr`` in a loop counts for each name of the loop. A read, a local variable, another object, ``self`` of another
    class and a ``setattr(*args)`` do not."""
    writes = """
class Proteus:
    def step(self, handler):
        self.a = 1
        self.interior_o.b[0][1] = self.unread
        x, self.atmos_o.c = 1, 2
def f(interior_o, handler):
    interior_o.d += interior_o.unread
    for handler.e in range(3):
        setattr(interior_o, 'f', 2)
        setattr(interior_o, f'_g_{1 + 1}', 2)
def g(interior_o, handler):
    name, interior_o.h = 'i', None
    if handler.unread:
        name = 'j'
    setattr(interior_o, name, 'unread')
    for key in ('k', 'l'):
        setattr(handler, key, 2)
"""
    assert _state_writes(writes) == {
        ('Proteus', 'a'),
        ('Interior_t', 'b'),
        ('Atmos_t', 'c'),
        ('Interior_t', 'd'),
        ('Proteus', 'e'),
        ('Interior_t', 'f'),
        ('Interior_t', "<f'_g_{1+1}'>"),
        ('Interior_t', 'h'),
        ('Interior_t', 'i'),
        ('Interior_t', 'j'),
        ('Proteus', 'k'),
        ('Proteus', 'l'),
    }
    others = 'class Other:\n    def f(self, *a):\n        self.x = other.y = y = 1\n        setattr(*a)'
    assert _state_writes(others) == set()
