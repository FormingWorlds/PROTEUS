#!/usr/bin/env python3
"""Translate a PROTEUS configuration file from format version 2.0 to the current format.

The output carries the current format version, 3.4, and is compared against the
current defaults, so a 2.0 file goes to 3.4 in one step.

The tool fills omitted fields from the 2.0 defaults in
``migrate_data/v2_defaults.json``, maps the active fields to the 3.4 schema
and writes explicit values and defaults that differ from 3.4. It also sets
fields such as ``kappah_floor`` that affect the result and have no 2.0 key.
If an AGNI or grid file omits ``atmos_clim.continua``, the tool writes nothing
for it and prints a notice that the gas continuum changes AGNI results.

The report lists unrecognised input keys and warns about active fields
without a target. The tool validates the translated configuration against
the 3.4 schema before it writes the file.

Usage
-----
    python tools/migrate_config_v2_to_v3.py old_v2.toml -o new_v3.toml
    python tools/migrate_config_v2_to_v3.py old_v2.toml          # writes old_v2.v3.toml
    python tools/migrate_config_v2_to_v3.py old.grid.toml --grid -o new.grid.toml

Notes
-----
The interior structure module ``zalmoxis`` and the energetics module ``aragog``
were substantially redesigned between 2.0 and 3.4. When a config selects one of
those as its active module, the tool maps the fields it can and warns on the
rest; an exact reproduction of those two backends is not guaranteed and the
warning says so. The common 2.0 stack (SPIDER-internal structure, SPIDER or
dummy energetics, AGNI or dummy atmosphere, CALLIOPE outgassing) maps faithfully.
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

_DATA = Path(__file__).resolve().parent / 'migrate_data'

# ----------------------------------------------------------------------------
# Value transforms
# ----------------------------------------------------------------------------


def _struct_module(v):
    """Map the 2.0 structure module name to its 3.4 equivalent.

    The 2.0 ``"self"`` module (SPIDER computes its own radial structure) is
    named ``"spider"`` in 3.0; ``zalmoxis`` and ``dummy`` are unchanged.
    """
    return {'self': 'spider'}.get(v, v)


def _mixing_length(v):
    """Map the 2.0 integer mixing-length code to the 3.4 string.

    SPIDER uses ``1`` for the nearest-boundary scheme and ``2`` for the
    constant scheme; 3.0 expresses these as ``"nearest"`` and ``"constant"``.
    """
    return {1: 'nearest', 2: 'constant'}.get(v, v)


def _volatile_mode(v):
    """Map the 2.0 ``delivery.initial`` value to the 3.0 ``volatile_mode``."""
    return {'volatiles': 'gas_prs', 'elements': 'elements'}.get(v, v)


def _to_bool(v):
    """Coerce a possibly-float 2.0 flag (``0.0``/``1.0``) to bool."""
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    return v


# Earth radius [m]. 2.0 struct.radius_int is in Earth radii (consumed as
# ``radius_int * R_earth``); 3.0 planet.R_int_override is in metres. Hard-coded
# to keep the value transform independent of an importable proteus at call time;
# verified against proteus.utils.constants.R_earth.
_R_EARTH_M = 6335439.0


def _radius_int_to_metres(v):
    """Convert a 2.0 ``radius_int`` (Earth radii) to 3.0 metres.

    The 'none' sentinel (no fixed radius) passes through unchanged so the keep
    filter handles it as an unset value.
    """
    if v in (None, 'none') or not isinstance(v, (int, float)):
        return v
    return float(v) * _R_EARTH_M


# ----------------------------------------------------------------------------
# Static field map (only the deltas; identical paths are copied automatically)
# ----------------------------------------------------------------------------

# Simple relocations and renames: 2.0 dotted path -> 3.0 dotted path.
# Value transforms (if any) are applied via TRANSFORMS keyed on the 2.0 path.
RENAMES = {
    'version': 'config_version',
    # structure
    'struct.mass_tot': 'planet.mass_tot',
    'struct.corefrac': 'interior_struct.core_frac',
    'struct.module': 'interior_struct.module',
    'struct.core_density': 'interior_struct.core_density',
    'struct.core_heatcap': 'interior_struct.core_heatcap',
    'struct.radius_int': 'planet.R_int_override',
    'struct.mesh_convergence_interval': 'interior_struct.zalmoxis.mesh_convergence_interval',
    'struct.mesh_max_shift': 'interior_struct.zalmoxis.mesh_max_shift',
    'struct.update_dphi_abs': 'interior_struct.zalmoxis.update_dphi_abs',
    'struct.update_dtmagma_frac': 'interior_struct.zalmoxis.update_dtmagma_frac',
    'struct.update_interval': 'interior_struct.zalmoxis.update_interval',
    'struct.update_min_interval': 'interior_struct.zalmoxis.update_min_interval',
    # zalmoxis structure block: overlapping fields (mapped only when zalmoxis is
    # the active structure module; otherwise dropped as inactive). The 3.0
    # zalmoxis (PALEOS/Newton) differs from 2.0 (Seager2007), so the Seager-only
    # solver internals have no 3.0 home and are dropped under the summary warning.
    'struct.zalmoxis.core_eos': 'interior_struct.zalmoxis.core_eos',
    'struct.zalmoxis.mantle_eos': 'interior_struct.zalmoxis.mantle_eos',
    'struct.zalmoxis.ice_layer_eos': 'interior_struct.zalmoxis.ice_layer_eos',
    'struct.zalmoxis.mantle_mass_fraction': 'interior_struct.zalmoxis.mantle_mass_fraction',
    'struct.zalmoxis.num_levels': 'interior_struct.zalmoxis.num_levels',
    'struct.zalmoxis.tolerance_outer': 'interior_struct.zalmoxis.solver_tol_outer',
    'struct.zalmoxis.tolerance_inner': 'interior_struct.zalmoxis.solver_tol_inner',
    'struct.zalmoxis.max_iterations_outer': 'interior_struct.zalmoxis.solver_max_iter_outer',
    'struct.zalmoxis.max_iterations_inner': 'interior_struct.zalmoxis.solver_max_iter_inner',
    # interior, shared top-level
    'interior.F_initial': 'interior_energetics.flux_guess',
    'interior.grain_size': 'interior_energetics.grain_size',
    'interior.melting_dir': 'interior_struct.melting_dir',
    'interior.eos_dir': 'interior_struct.eos_dir',
    'interior.module': 'interior_energetics.module',
    'interior.radiogenic_heat': 'interior_energetics.heat_radiogenic',
    'interior.tidal_heat': 'interior_energetics.heat_tidal',
    'interior.rheo_phi_loc': 'interior_energetics.rfront_loc',
    'interior.rheo_phi_wid': 'interior_energetics.rfront_wid',
    # delivery, radiogenic + accretion + volatile mode
    'delivery.radio_K': 'interior_energetics.radio_K',
    'delivery.radio_Th': 'interior_energetics.radio_Th',
    'delivery.radio_U': 'interior_energetics.radio_U',
    'delivery.radio_tref': 'interior_energetics.radio_tref',
    'delivery.module': 'accretion.module',
    'delivery.initial': 'planet.volatile_mode',
    'delivery.elements.use_metallicity': 'planet.elements.use_metallicity',
    'delivery.elements.metallicity': 'planet.elements.metallicity',
    # outgas
    'outgas.calliope.T_floor': 'outgas.T_floor',
    'outgas.calliope.rtol': 'outgas.solver_rtol',
    'outgas.calliope.xtol': 'outgas.solver_atol',
    # atmosphere top-level relocations
    'atmos_clim.prevent_warming': 'planet.prevent_warming',
    'atmos_clim.tmp_maximum': 'atmos_clim.janus.tmp_maximum',
    # time-stepping flatten
    'params.dt.proportional.propconst': 'params.dt.propconst',
    'params.dt.adaptive.atol': 'params.dt.atol',
    'params.dt.adaptive.rtol': 'params.dt.rtol',
    'params.dt.adaptive.scale_incr': 'params.dt.scale_incr',
    'params.dt.adaptive.scale_decr': 'params.dt.scale_decr',
    'params.dt.adaptive.window': 'params.dt.window',
}

# Per-active-interior-module renames (the SPIDER / Aragog / dummy sub-block
# fields that feed the shared [interior_energetics] axis or move elsewhere).
INTERIOR_RENAMES = {
    'spider': {
        'interior.spider.conduction': 'interior_energetics.trans_conduction',
        'interior.spider.convection': 'interior_energetics.trans_convection',
        'interior.spider.gravitational_separation': 'interior_energetics.trans_grav_sep',
        'interior.spider.mixing': 'interior_energetics.trans_mixing',
        'interior.spider.num_levels': 'interior_energetics.num_levels',
        'interior.spider.tolerance': 'interior_energetics.atol',
        'interior.spider.tolerance_rel': 'interior_energetics.rtol',
        'interior.spider.tsurf_atol': 'interior_energetics.tmagma_atol',
        'interior.spider.tsurf_rtol': 'interior_energetics.tmagma_rtol',
        'interior.spider.mixing_length': 'interior_energetics.mixing_length',
        'interior.spider.solver_type': 'interior_energetics.spider.solver_type',
        'interior.spider.matprop_smooth_width': 'interior_energetics.spider.matprop_smooth_width',
        'interior.spider.tolerance_struct': 'interior_energetics.spider.tolerance_struct',
        'interior.spider.log_output': 'interior_energetics.spider.log_output',
    },
    'aragog': {
        'interior.aragog.conduction': 'interior_energetics.trans_conduction',
        'interior.aragog.convection': 'interior_energetics.trans_convection',
        'interior.aragog.gravitational_separation': 'interior_energetics.trans_grav_sep',
        'interior.aragog.mixing': 'interior_energetics.trans_mixing',
        'interior.aragog.num_levels': 'interior_energetics.num_levels',
        'interior.aragog.tolerance': 'interior_energetics.rtol',
        'interior.aragog.mass_coordinates': 'interior_energetics.aragog.mass_coordinates',
    },
    'dummy': {
        'interior.dummy.mantle_cp': 'interior_energetics.dummy.mantle_cp',
        'interior.dummy.mantle_tliq': 'interior_energetics.dummy.mantle_tliq',
        'interior.dummy.mantle_tsol': 'interior_energetics.dummy.mantle_tsol',
        'interior.dummy.H_radio': 'interior_energetics.dummy.heat_internal',
        'interior.dummy.tmagma_atol': 'interior_energetics.tmagma_atol',
        'interior.dummy.tmagma_rtol': 'interior_energetics.tmagma_rtol',
    },
}

# Value transforms keyed on the 2.0 path.
TRANSFORMS = {
    'version': lambda v: CURRENT_VERSION,
    'struct.module': _struct_module,
    'interior.spider.mixing_length': _mixing_length,
    'delivery.initial': _volatile_mode,
    'delivery.elements.use_metallicity': _to_bool,
    'orbit.instellation_method': lambda v: {'sma': 'distance'}.get(v, v),
    # 2.0 radius_int is in Earth radii; 3.0 R_int_override is in metres.
    'struct.radius_int': _radius_int_to_metres,
    # 2.0 used an empty string for "no ice layer"; 3.0 uses 'none'.
    'struct.zalmoxis.ice_layer_eos': lambda v: 'none' if v in ('', None) else v,
}

# 2.0 paths intentionally dropped (removed features / placeholders). Dropping a
# field the user set explicitly emits a warning; dropping a defaulted field is
# silent.
REMOVED = {
    'outgas.atmodeller.some_parameter',  # 2.0 placeholder, no 3.0 analogue
    'interior.dummy.mantle_rho',  # 3.0 derives the density from the structure
}

# New-in-3.0 fields whose 3.0 default changes behaviour relative to a 2.0 run
# that never had the field. Pinned to the value that reproduces 2.0, but only
# when the user did not set the field explicitly (an explicit choice wins).
OVERRIDES = {
    # 2.0 never passed -kappah_floor to SPIDER; the 3.0 default 10.0 would add a
    # near-solidus eddy-diffusivity floor that 2.0 runs did not apply.
    'interior_energetics.kappah_floor': 0.0,
    # 2.0 capped the time-step strictly at dt.maximum (timestep.py min(dt, max)).
    # 3.0 adds dt.maximum + maximum_rel * Time with a default maximum_rel of 1.0,
    # a time-growing cap 2.0 lacked. Pin 0.0 to recover the strict 2.0 cap.
    'params.dt.maximum_rel': 0.0,
    # 2.0 had no time-gating on bol_scale
    'star.bol_scale_start': 0.0,
    'star.bol_scale_duration': 100.0,
    # 2.0 sized escape from the unmodified XUV radius; the 3.0 default clips
    # it to the Hill radius. Pin off so migrated runs reproduce 2.0 rates.
    'escape.hill_clamp': False,
    # 2.0 had energy-limited escape only; the 3.4 default is the ZEPHYRUS regime
    # dispatcher. Pin the energy-limited scheme so migrated runs keep their 2.0 rates.
    'escape.zephyrus.scheme': 'el',
    # A 2.0 run holds the IW offset fixed throughout the evolution.
    'planet.fO2_source': 'user_constant',
    # 2.0 hardcoded a 4.0 K poststep-change cap when tidal heating was active
    # (not configurable); the 3.0 default of 10.0 K would relax that cap for
    # migrated tidal-heating runs. Pin 4.0 to reproduce 2.0 behaviour.
    'interior_energetics.tmagma_tides_step': 4.0,
    # 2.0 always ran VULCAN with vertical advection at updraft_const; the 3.0
    # default turns it off, which would drop a nonzero 2.0 updraft.
    'atmos_chem.vulcan.use_vz': True,
    # 2.0 finite-differenced the AGNI jacobian at every step; the 3.0 default
    # updates it with Broyden's method in between.
    'atmos_clim.agni.broyden': False,
    # 2.0 built the Aragog mesh uniform at both ends; the 3.0 defaults refine the CMB cell to
    # 3000 m and set the top cell by rule.
    'interior_energetics.aragog.cmb_cell_thickness': 0.0,
    'interior_energetics.aragog.surface_cell_thickness': 0.0,
}

# Element-budget fields consumed by the element handler (not mapped directly).
_ELEMENT_FIELDS = {
    'delivery.elements.H_ppmw',
    'delivery.elements.H_kg',
    'delivery.elements.H_oceans',
    'delivery.elements.CH_ratio',
    'delivery.elements.C_ppmw',
    'delivery.elements.C_kg',
    'delivery.elements.NH_ratio',
    'delivery.elements.N_ppmw',
    'delivery.elements.N_kg',
    'delivery.elements.SH_ratio',
    'delivery.elements.S_ppmw',
    'delivery.elements.S_kg',
}

# Initial-condition fields consumed by the temperature-mode handler.
_IC_FIELDS = {
    'interior.spider.ini_entropy',
    'interior.spider.ini_dsdr',
    'interior.aragog.ini_tmagma',
    'interior.dummy.ini_tmagma',
}

# Chemistry scheduling field consumed by the chemistry-schedule handler. The
# current schema replaced `when` with `mode` (whether) and `times` (which snapshots).
_CHEM_WHEN = 'atmos_chem.when'

# Orbit-evolution fields consumed by the orbit-dispatch handler: 2.0's bool
# flags do not reduce to a single rename, since 3.0 replaced each with a
# string-valued model choice (and split the satellite block out under
# [orbit.satellite]).
_ORBIT_FIELDS = {
    'orbit.evolve',
    'orbit.satellite',
    'orbit.mass_sat',
    'orbit.semimajoraxis_sat',
}

# Earth mass [kg]. 2.0 orbit.mass_sat and orbit.semimajoraxis_sat are in kg
# and m; 3.0's orbit.satellite.mass_sat and .semimajoraxis_sat are in Earth
# masses and Earth radii. Hard-coded to keep the value
# transform independent of an importable proteus at call time; verified
# against proteus.utils.constants.M_earth.
_M_EARTH_KG = 5.972e24

# Format version of the output.
CURRENT_VERSION = '3.4'

# Volatiles partial-pressure block: delivery.volatiles.X -> planet.gas_prs.X.
_VOLATILE_SPECIES = ('H2O', 'CO2', 'N2', 'S2', 'SO2', 'H2S', 'NH3', 'H2', 'CH4', 'CO')

# Grid/spectral fields that moved from the per-module atmosphere sub-block up to
# the shared [atmos_clim] level in 3.0. Hoisted from the active module's block.
_ATMOS_SHARED = (
    'spectral_group',
    'spectral_bands',
    'num_levels',
    'p_top',
    'p_obs',
    'overlap_method',
)

# The spectral file that 2.0 took when these fields were unset, as 3.0 and 3.1 do.
_SPECTRAL_UNSET = {'spectral_group': 'Honeyside', 'spectral_bands': '48'}


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------


def _flatten(d, prefix=''):
    """Flatten a nested dict into ``{dotted.path: value}``."""
    out = {}
    for k, v in d.items():
        p = f'{prefix}.{k}' if prefix else k
        if isinstance(v, dict):
            out.update(_flatten(v, p))
        else:
            out[p] = v
    return out


def _unflatten(flat):
    """Rebuild a nested dict from ``{dotted.path: value}``."""
    root = {}
    for path, val in flat.items():
        parts = path.split('.')
        node = root
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = val
    return root


def _normalise(v):
    """Normalise a value for default-equality comparison.

    Treats the string ``"none"`` and ``None`` as equal, and compares numbers by
    value so ``1`` and ``1.0`` match.
    """
    if v is None or (isinstance(v, str) and v.lower() == 'none'):
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    return v


class MigrationReport:
    """Record of what the translation did, for the user-facing summary."""

    def __init__(self):
        self.renamed = []
        self.pinned_divergent = []
        self.overridden = []
        self.dropped_inactive = []
        self.dropped_removed = set()
        self.dropped_unknown = []
        self.warnings = []

    def text(self):
        lines = []
        if self.warnings:
            lines.append('Warnings:')
            lines += [f'  ! {w}' for w in self.warnings]
        lines.append(f'Renamed/moved fields: {len(self.renamed)}')
        if self.pinned_divergent:
            lines.append('Pinned (2.0 value differs from 3.4 default):')
            lines += [f'  - {p} = {v!r}' for p, v in sorted(self.pinned_divergent)]
        if self.overridden:
            lines.append('Settings that preserve 2.0 behaviour:')
            lines += [f'  - {p} = {v!r}' for p, v in sorted(self.overridden)]
        if self.dropped_removed:
            lines.append(f'Dropped (removed in 3.0): {sorted(self.dropped_removed)}')
        if self.dropped_unknown:
            lines.append(f'Left out (not in the 2.0 schema): {self.dropped_unknown}')
        if self.dropped_inactive:
            lines.append(f'Dropped inactive-module fields: {len(self.dropped_inactive)}')
        return '\n'.join(lines)


# ----------------------------------------------------------------------------
# Core translation
# ----------------------------------------------------------------------------


def _load_v2_defaults():
    with open(_DATA / 'v2_defaults.json') as f:
        return json.load(f)


def _stub_pipeline():
    """Stand in for ``proteus.proteus`` so importing ``proteus.config`` does not start Julia."""
    import types

    if 'proteus.proteus' not in sys.modules:
        stub = types.ModuleType('proteus.proteus')
        stub.Proteus = object
        sys.modules['proteus.proteus'] = stub


def _v3_defaults():
    """Return the live 3.4 schema defaults as a flat dict (stub-import safe)."""
    _stub_pipeline()
    import typing

    import attr

    from proteus.config._config import Config

    def sub(f):
        fac = getattr(f.default, 'factory', None)
        if fac is not None and attr.has(fac):
            return fac
        t = f.type
        if isinstance(t, str) or t is None:
            return None
        if attr.has(t):
            return t
        for a in typing.get_args(t) or ():
            if attr.has(a):
                return a
        return None

    none_ok = set()

    def accepts_none(f):
        """True if the field maps the string 'none' to None (none_if_none)."""
        conv = f.converter
        if conv is None:
            return False
        try:
            return conv('none') is None
        except Exception:
            return False

    def walk(cls, prefix='', seen=frozenset()):
        try:
            attr.resolve_types(cls)
        except Exception:
            pass
        out = {}
        for f in attr.fields(cls):
            p = f'{prefix}.{f.name}' if prefix else f.name
            s = sub(f)
            if s is not None and s not in seen:
                out.update(walk(s, p, seen | {s}))
                continue
            if accepts_none(f):
                none_ok.add(p)
            d = f.default
            fac = getattr(d, 'factory', None)
            if d is attr.NOTHING:
                out[p] = '<REQUIRED>'
            elif fac is not None:
                try:
                    out[p] = fac()
                except Exception:
                    out[p] = '<FACTORY>'
            else:
                out[p] = d
        return out

    return walk(Config), none_ok


def _active_modules(eff_v2):
    return {
        'struct': _struct_module(eff_v2.get('struct.module')),
        'interior': eff_v2.get('interior.module'),
        'atmos_clim': eff_v2.get('atmos_clim.module'),
        'outgas': eff_v2.get('outgas.module'),
        'escape': eff_v2.get('escape.module'),
        'star': eff_v2.get('star.module'),
    }


def _inactive_prefixes(active):
    """Sub-block prefixes to drop because their module is not active."""
    drop = []
    # structure: zalmoxis block + zalmoxis-only struct knobs unless zalmoxis active
    if active['struct'] != 'zalmoxis':
        drop += ['struct.zalmoxis.', 'struct.mesh_', 'struct.update_']
    # interior energetics: the non-active solver sub-blocks
    for mod in ('spider', 'aragog', 'dummy', 'boundary'):
        if active['interior'] != mod:
            drop.append(f'interior.{mod}.')
    # atmosphere: the two non-active sub-blocks
    for mod in ('agni', 'janus', 'dummy'):
        if active['atmos_clim'] != mod:
            drop.append(f'atmos_clim.{mod}.')
    # star / escape / outgas inactive sub-blocks
    for mod in ('mors', 'dummy'):
        if active['star'] != mod:
            drop.append(f'star.{mod}.')
    for mod in ('zephyrus', 'dummy', 'boreas'):
        if active['escape'] != mod:
            drop.append(f'escape.{mod}.')
    for mod in ('calliope', 'atmodeller'):
        if active['outgas'] != mod:
            drop.append(f'outgas.{mod}.')
    return tuple(drop)


def _handle_elements(eff_v2, explicit, v3, report):
    """Derive planet.elements.* mode/budget pairs from the 2.0 element block."""

    def g(name):
        return eff_v2.get(f'delivery.elements.{name}', 0.0) or 0.0

    # Hydrogen: oceans/kg are absolute (additive in 2.0), ppmw is relative.
    h_oceans, h_kg, h_ppmw = g('H_oceans'), g('H_kg'), g('H_ppmw')
    if h_ppmw and (h_oceans or h_kg):
        report.warnings.append(
            'H set by both ppmw and absolute (oceans/kg) in 2.0; using ppmw. '
            'Check planet.elements.H_*.'
        )
    if h_ppmw:
        v3['planet.elements.H_mode'], v3['planet.elements.H_budget'] = 'ppmw', h_ppmw
    elif h_oceans and h_kg:
        report.warnings.append(
            'H set by both oceans and kg in 2.0 (additive); 3.0 supports one '
            'mode. Using oceans; fold kg into it if needed.'
        )
        v3['planet.elements.H_mode'], v3['planet.elements.H_budget'] = 'oceans', h_oceans
    elif h_kg:
        v3['planet.elements.H_mode'], v3['planet.elements.H_budget'] = 'kg', h_kg
    elif h_oceans:
        v3['planet.elements.H_mode'], v3['planet.elements.H_budget'] = 'oceans', h_oceans
    else:
        v3['planet.elements.H_mode'], v3['planet.elements.H_budget'] = 'oceans', 0.0

    # C / N / S: ratio-to-H takes precedence, then ppmw, then kg.
    for el, ratio_key, ratio_mode in (
        ('C', 'CH_ratio', 'C/H'),
        ('N', 'NH_ratio', 'N/H'),
        ('S', 'SH_ratio', 'S/H'),
    ):
        ratio, ppmw, kg = g(ratio_key), g(f'{el}_ppmw'), g(f'{el}_kg')

        # Candidate terms in precedence order: a ratio outranks ppmw, which
        # outranks kg. The first one the user set is the one 3.0 carries.
        candidates = (
            (ratio_key, ratio, ratio_mode),
            (f'{el}_ppmw', ppmw, 'ppmw'),
            (f'{el}_kg', kg, 'kg'),
        )
        chosen = [c for c in candidates if c[1]]
        if chosen:
            kept_key, budget, mode = chosen[0]
        else:
            mode, budget = ratio_mode, 0.0

        # 2.0 sums the ppmw (relative) and kg (absolute) terms, so a config
        # setting both carries a budget 3.0's single mode cannot reproduce.
        # Quote the term that actually reached the migrated config, and list
        # the ones left out: naming a term the output ignores sends the user to
        # fold their budget into a field the run never reads.
        if ppmw and kg:
            dropped = ', '.join(f'{key}={val}' for key, val, _ in chosen[1:])
            report.warnings.append(
                f'{el} set by both ppmw and kg in 2.0 (which sums them); 3.0 '
                f'supports one mode. Using {kept_key}={budget} as '
                f'{el}_mode="{mode}"; fold in by hand if it matters: {dropped}.'
            )

        v3[f'planet.elements.{el}_mode'] = mode
        v3[f'planet.elements.{el}_budget'] = budget

    # Oxygen: no 2.0 field. ic_chemistry reproduces the buffered 2.0 behaviour.
    v3['planet.elements.O_mode'] = 'ic_chemistry'
    v3['planet.elements.O_budget'] = 0.0

    # use_metallicity: 2.0 scaled N/S from metallicity only when NH_ratio/SH_ratio
    # were > 0; 3.0 scales them unconditionally. The gating field is gone, so a
    # 2.0 config that relied on it cannot be reproduced exactly.
    if _to_bool(eff_v2.get('delivery.elements.use_metallicity', False)):
        report.warnings.append(
            'use_metallicity = true: 3.0 scales N and S from metallicity '
            'unconditionally (2.0 gated this on NH_ratio/SH_ratio > 0). Verify '
            'the intended N and S inclusion in the translated run.'
        )


def _handle_atmos_hoist(eff_v2, explicit, v3, active, report):
    """Hoist the active atmosphere module's grid/spectral fields to atmos_clim.

    In 2.0 spectral_group/spectral_bands/num_levels/p_top/p_obs/overlap_method
    lived under [atmos_clim.agni] and [atmos_clim.janus] separately; in 3.0 they
    are shared fields on [atmos_clim], taken from the active module.
    """
    mod = active['atmos_clim']
    if mod not in ('agni', 'janus'):
        return
    for field in _ATMOS_SHARED:
        src = f'atmos_clim.{mod}.{field}'
        if src in eff_v2:
            v3[f'atmos_clim.{field}'] = eff_v2[src]
    for field, old in _SPECTRAL_UNSET.items():
        path = f'atmos_clim.{field}'
        if _normalise(v3.get(path)) is None:
            v3[path] = old


def _handle_temperature_mode(eff_v2, explicit, v3, active, report):
    """Infer planet.temperature_mode and the initial-condition fields."""
    mod = active['interior']
    if mod == 'spider':
        ini_s = eff_v2.get('interior.spider.ini_entropy')
        if ini_s not in (None, 'none'):
            v3['planet.temperature_mode'] = 'isentropic'
            v3['planet.ini_entropy'] = ini_s
            dsdr = eff_v2.get('interior.spider.ini_dsdr')
            if dsdr not in (None, 'none'):
                v3['planet.ini_dsdr'] = dsdr
        else:
            report.warnings.append(
                'SPIDER interior without ini_entropy; temperature_mode left at '
                'the 3.4 default. Set planet.temperature_mode explicitly.'
            )
    elif mod in ('aragog', 'dummy'):
        ini_t = eff_v2.get(f'interior.{mod}.ini_tmagma')
        if ini_t not in (None, 'none'):
            v3['planet.temperature_mode'] = 'isothermal'
            v3['planet.tsurf_init'] = ini_t
        if mod == 'aragog':
            report.warnings.append(
                'Aragog energetics was redesigned in 3.0. The initial condition '
                'is mapped as isothermal from ini_tmagma; review '
                'planet.temperature_mode and the [interior_energetics] block.'
            )


def _handle_chem_schedule(eff_v2, v3, report):
    """Map 2.0 atmos_chem.when onto 3.0 atmos_chem.mode and atmos_chem.times.

    'manually' ran nothing and 'offline' ran once on the final state.
    'online' ran on each snapshot from inside the main loop while the planet
    was not desiccated. mode 'offline' with times 'all' runs on the same
    snapshots after the simulation, and on the final state too. The results
    can differ: the climate-profile initial composition was read upside down
    before, and is now read the right way up.
    """
    when = eff_v2.get(_CHEM_WHEN, 'manually')
    module = eff_v2.get('atmos_chem.module')
    if (when == 'manually') or (module in (None, 'none')):
        v3['atmos_chem.mode'] = 'none'
        v3['atmos_chem.times'] = 'end'
    elif when == 'offline':
        v3['atmos_chem.mode'] = 'offline'
        v3['atmos_chem.times'] = 'end'
    else:
        v3['atmos_chem.mode'] = 'offline'
        v3['atmos_chem.times'] = 'all'
        report.warnings.append(
            "atmos_chem.when = 'online' became mode = 'offline' with times = 'all': "
            'every snapshot with an atmosphere is post-processed after the '
            'simulation, not during it, and the results can differ from the old ones.'
        )


def _handle_orbit_dispatch(eff_v2, explicit, v3, report):
    """Map 2.0's boolean orbit.evolve/orbit.satellite flags to 3.0's
    string-valued star_planet_model/planet_satellite_model dispatch.

    2.0 had exactly one orbital-evolution model and one satellite model;
    3.0 offers several per family (sp0d/sp1d; ps0d/ps1d/ps1d_evec). The
    simplest 3.0 model in each family (sp0d, ps0d) is the closest analogue
    to what 2.0 actually ran, so a set 2.0 flag maps to that rather than a
    guess at which richer 3.0 model the user would have wanted.
    """
    if eff_v2.get('orbit.evolve'):
        v3['orbit.star_planet_model'] = 'sp0d'
        if 'orbit.evolve' in explicit:
            report.warnings.append(
                'orbit.evolve mapped to orbit.star_planet_model="sp0d" (the '
                'simplest 3.0 orbital-evolution model); review whether sp1d '
                'better matches the intended run.'
            )
    if eff_v2.get('orbit.satellite'):
        v3['orbit.planet_satellite_model'] = 'ps0d'
        v3['orbit.satellite.include_satellite'] = True
        mass_sat = eff_v2.get('orbit.mass_sat')
        if mass_sat not in (None, 'none'):
            v3['orbit.satellite.mass_sat'] = float(mass_sat) / _M_EARTH_KG
        sma_sat = eff_v2.get('orbit.semimajoraxis_sat')
        if sma_sat not in (None, 'none'):
            v3['orbit.satellite.semimajoraxis_sat'] = float(sma_sat) / _R_EARTH_M
        if 'orbit.satellite' in explicit:
            report.warnings.append(
                'orbit.satellite mapped to orbit.planet_satellite_model="ps0d" '
                '(the simplest 3.0 satellite model); review whether ps1d or '
                'ps1d_evec better matches the intended run.'
            )


def translate(v2_toml: dict):
    """Translate a parsed 2.0 config dict into a validated 3.4 config dict.

    Parameters
    ----------
    v2_toml : dict
        The parsed 2.0 TOML (``tomllib.load`` output).

    Returns
    -------
    nested_v3 : dict
        The 3.4 config as a nested dict, validated through the 3.4 schema.
    report : MigrationReport
        What the translation renamed, pinned, overrode, dropped, and warned on.

    Raises
    ------
    UnknownConfigKeyError
        If the translation produces a key or section the 3.4 schema cannot accept.
    """
    report = MigrationReport()
    v2_defaults = _load_v2_defaults()
    v3_defaults, none_ok = _v3_defaults()

    explicit = set(_flatten(v2_toml))
    # Materialise: 2.0 defaults overlaid with explicit user values. User fields
    # absent from the snapshot (real 2.0 configs may carry fields beyond the
    # snapshot's schema revision) are still included so the mapper can place
    # them; if they have no 3.0 home the mapper warns rather than silently drops.
    eff_v2 = dict(v2_defaults)
    eff_v2.update(_flatten(v2_toml))

    active = _active_modules(eff_v2)
    if active['interior'] == 'aragog':
        report.warnings.append(
            'Active interior module is aragog; 3.4 aragog differs from 2.0. '
            'Faithful reproduction is not guaranteed; review the result.'
        )
    if active['struct'] == 'zalmoxis':
        report.warnings.append(
            'Active structure module is zalmoxis; 3.4 zalmoxis (PALEOS/Newton) '
            'differs from 2.0 (Seager2007). Review interior_struct.zalmoxis.'
        )

    inactive = _inactive_prefixes(active)
    inactive_bare = {p[:-1] for p in inactive}  # bare block leaves (Optional=None)
    interior_renames = INTERIOR_RENAMES.get(active['interior'], {})

    v3 = {}  # flat 3.4 path -> value
    provenance_explicit = set()  # 3.4 paths originating from explicit 2.0 fields

    def emit(v3_path, value, src_path):
        v3[v3_path] = value
        if src_path in explicit:
            provenance_explicit.add(v3_path)

    atmos_hoist_src = {f'atmos_clim.{active["atmos_clim"]}.{field}' for field in _ATMOS_SHARED}
    for v2_path, val in eff_v2.items():
        # consumed by special handlers
        if (
            v2_path in _ELEMENT_FIELDS
            or v2_path in _IC_FIELDS
            or v2_path in atmos_hoist_src
            or v2_path in _ORBIT_FIELDS
            or v2_path == _CHEM_WHEN
        ):
            continue
        if v2_path.startswith('delivery.volatiles.'):
            sp = v2_path.split('.')[-1]
            if sp in _VOLATILE_SPECIES:
                emit(f'planet.gas_prs.{sp}', val, v2_path)
            elif v2_path in explicit and v2_path not in v2_defaults:
                report.dropped_unknown.append(v2_path)
            continue
        if v2_path in REMOVED:
            if v2_path in explicit:
                report.dropped_removed.add(v2_path)
            continue
        if v2_path.startswith(inactive) or v2_path in inactive_bare:
            if v2_path in explicit:
                known = v2_path in v2_defaults
                (report.dropped_inactive if known else report.dropped_unknown).append(v2_path)
            continue
        if v2_path == 'atmos_clim.albedo_pl' and isinstance(val, str):
            # 2.0 accepted either a constant or a path to a CSV lookup table;
            # 3.0 narrowed the field to a float and removed the lookup. Copying
            # the path through would emit a 3.0 config that fails validation, and
            # substituting a number would silently change the physics, so leave
            # the field at its 3.0 default and say so.
            report.warnings.append(
                'atmos_clim.albedo_pl was a lookup-table path in 2.0 '
                f'({val!r}); 3.4 accepts a constant only and the lookup has '
                'been removed. Left at the 3.4 default. Set a constant bond '
                'albedo by hand to approximate the 2.0 run.'
            )
            continue
        # transform value if a transform is registered
        tval = TRANSFORMS[v2_path](val) if v2_path in TRANSFORMS else val
        # destination
        if v2_path in interior_renames:
            dst = interior_renames[v2_path]
        elif v2_path in RENAMES:
            dst = RENAMES[v2_path]
        elif v2_path in v3_defaults:  # identical path in 3.0
            dst = v2_path
        else:
            # No 3.0 home: a key outside the 2.0 schema is listed, a 2.0 field is warned about
            # unless its redesigned zalmoxis/aragog block already has one summary warning.
            if v2_path in explicit:
                if v2_path not in v2_defaults:
                    report.dropped_unknown.append(v2_path)
                elif not v2_path.startswith(('struct.zalmoxis.', 'interior.aragog.')):
                    report.warnings.append(f'Unmapped 2.0 field (left out): {v2_path}')
            continue
        emit(dst, tval, v2_path)
        if v2_path != dst:
            report.renamed.append((v2_path, dst))

    # special handlers
    _handle_elements(eff_v2, explicit, v3, report)
    _handle_atmos_hoist(eff_v2, explicit, v3, active, report)
    _handle_temperature_mode(eff_v2, explicit, v3, active, report)
    _handle_orbit_dispatch(eff_v2, explicit, v3, report)
    _handle_chem_schedule(eff_v2, v3, report)

    # derived fields with no 2.0 source
    if v3.get('interior_struct.module') == 'spider':
        # 2.0 "self" structure used corefrac as a radius fraction, and the 3.0
        # spider structure module only supports radius mode.
        v3['interior_struct.core_frac_mode'] = 'radius'
    # mark element/IC outputs that came from explicit user fields
    for src in _ELEMENT_FIELDS | _IC_FIELDS:
        if src in explicit:
            provenance_explicit |= {
                p
                for p in v3
                if p.startswith(
                    (
                        'planet.elements.',
                        'planet.ini_',
                        'planet.tsurf',
                        'planet.temperature_mode',
                        'planet.gas_prs.',
                    )
                )
            }

    # new-field behavioural overrides (skip when the user set the field
    # explicitly: an explicit 2.0 choice wins over the backwards-compat pin)
    for path, value in OVERRIDES.items():
        if path in provenance_explicit:
            continue
        v3[path] = value
        report.overridden.append((path, value))

    # emit only deviations-from-3.0-default, explicit user choices, and overrides
    keep = {}
    for path, val in v3.items():
        v3def = v3_defaults.get(path, '<MISSING>')
        nval, ndef = _normalise(val), _normalise(v3def)
        if nval is None:
            if path in none_ok:
                # The 3.0 field accepts 'none'. Preserve the 2.0 none only when
                # the 3.0 default is a concrete value (so the default would not
                # reproduce the 2.0 unset state); otherwise it matches the
                # default and is written only if the user set it explicitly.
                if ndef is None:
                    if path in provenance_explicit:
                        keep[path] = 'none'
                else:
                    keep[path] = 'none'
                    if path not in provenance_explicit and path not in OVERRIDES:
                        report.pinned_divergent.append((path, 'none'))
                continue
            # Field cannot hold 'none' (e.g. a positive-float quantity): the 2.0
            # 'none' meant unset/auto, so let the 3.0 default apply.
            if path == 'planet.mass_tot':
                report.warnings.append(
                    'Structure was radius-specified in 2.0 (mass_tot unset). '
                    'planet.mass_tot is left at the 3.4 default and '
                    'planet.R_int_override carries the radius; verify the '
                    'intended planet mass.'
                )
            continue
        deviates = nval != ndef
        if deviates or path in provenance_explicit or path in OVERRIDES:
            keep[path] = val
            if deviates and path not in provenance_explicit and path not in OVERRIDES:
                report.pinned_divergent.append((path, val))
    keep['config_version'] = CURRENT_VERSION

    nested = _unflatten(keep)
    _validate(nested)
    return nested, report


def _validate(nested_v3):
    """Account for every key of the nested 3.4 dict, then structure it through the schema.

    Raises
    ------
    UnknownConfigKeyError
        If the translation produced a key or section the 3.4 schema cannot accept;
        ``cattrs`` would otherwise drop it and the field would sit at its default.
    """
    _stub_pipeline()
    from proteus.config import converter
    from proteus.config._config import Config
    from proteus.config.orphans import (
        UnknownConfigKeyError,
        find_key_problems,
        format_orphan_message,
    )

    orphans, mistyped = find_key_problems(nested_v3)
    if orphans or mistyped:
        raise UnknownConfigKeyError(
            format_orphan_message(orphans, 'the migrated 3.4 config', mistyped)
        )
    converter.structure(nested_v3, Config)


# ----------------------------------------------------------------------------
# Grid-config translation
# ----------------------------------------------------------------------------

# 2.0 fields whose 3.4 counterpart depends on other fields: the next step for a grid.
_INI_TMAGMA = 'sweep planet.tsurf_init with planet.temperature_mode = "isothermal" in the base'
_GRID_ADVICE = {
    'interior.spider.ini_entropy': 'sweep planet.ini_entropy with planet.temperature_mode = '
    '"isentropic" in the base',
    'interior.spider.ini_dsdr': 'sweep planet.ini_dsdr with planet.temperature_mode = '
    '"isentropic" in the base',
    'interior.aragog.ini_tmagma': _INI_TMAGMA,
    'interior.dummy.ini_tmagma': _INI_TMAGMA,
    'delivery.elements.use_metallicity': 'set planet.elements.use_metallicity in the base, '
    'one grid for each value',
    _CHEM_WHEN: 'sweep atmos_chem.mode and set atmos_chem.times in the base',
    'orbit.evolve': 'sweep orbit.star_planet_model, for example "none" and "sp0d"',
    'orbit.satellite': 'set orbit.planet_satellite_model and '
    'orbit.satellite.include_satellite in the base',
}

# Every 2.0 field that has another path in 3.4, and the conversions of its values.
_GRID_RENAMES = {
    **RENAMES,
    **{old: new for renames in INTERIOR_RENAMES.values() for old, new in renames.items()},
    **{
        f'atmos_clim.{m}.{f}': f'atmos_clim.{f}'
        for m in ('agni', 'janus')
        for f in _ATMOS_SHARED
    },
    **{f'delivery.volatiles.{gas}': f'planet.gas_prs.{gas}' for gas in _VOLATILE_SPECIES},
    'orbit.mass_sat': 'orbit.satellite.mass_sat',
    'orbit.semimajoraxis_sat': 'orbit.satellite.semimajoraxis_sat',
}
_GRID_TRANSFORMS = {
    **TRANSFORMS,
    **{
        f'atmos_clim.{module}.{field}': lambda v, unset=unset: (
            unset if _normalise(v) is None else v
        )
        for module in ('agni', 'janus')
        for field, unset in _SPECTRAL_UNSET.items()
    },
    'orbit.mass_sat': lambda v: v / _M_EARTH_KG if isinstance(v, (int, float)) else v,
    'orbit.semimajoraxis_sat': lambda v: v / _R_EARTH_M if isinstance(v, (int, float)) else v,
}


def _translate_grid_axis(key, table, report):
    """Return the 3.4 path and table of one 2.0 grid axis.

    Parameters
    ----------
    key : str
        Dotted path of the axis, a field of the 2.0 or the 3.4 schema.
    table : dict
        The axis table with its ``method`` and the keys that method reads.
    report : MigrationReport
        Receives a warning for a field of one module that 3.4 shares between modules.

    Raises
    ------
    ValueError
        If the axis has no single 3.4 field, or its values cannot be converted.
    """
    from proteus.config.orphans import field_path_kind

    if key in _GRID_ADVICE:
        raise ValueError(f'grid axis {key} cannot be translated: {_GRID_ADVICE[key]}')
    new = _GRID_RENAMES.get(key, key)
    if field_path_kind(new) != 'field':
        raise ValueError(
            f'grid axis {key} has no 3.4 counterpart: remove it, or sweep a field of the '
            '3.4 configuration reference'
        )
    if not isinstance(table, dict):
        raise ValueError(f'grid axis {key} is not a table with a method')
    module = key.split('.')[1]
    if module in ('spider', 'aragog', 'dummy', 'agni', 'janus', 'calliope'):
        if f'.{module}.' not in new:
            report.warnings.append(
                f'{new} applies to every module in 3.4. In 2.0, {key} applied only to '
                f'"{module}": keep the axis only if the base selects that module.'
            )
    values = table.get('values') if table.get('method') == 'direct' else None
    values = values if isinstance(values, list) else []
    if key == 'atmos_clim.albedo_pl' and any(isinstance(v, str) for v in values):
        raise ValueError(f'grid axis {key} must hold constants: 3.4 reads no albedo table')
    if key in _GRID_TRANSFORMS:
        if not values or any(isinstance(v, (bool, dict, list)) for v in values):
            raise ValueError(
                f'grid axis {key} has other values in 3.4: list its 2.0 values '
                'with method = "direct" to convert them'
            )
        table = {**table, 'values': [_GRID_TRANSFORMS[key](v) for v in values]}
    return new, table


def _check_grid_base(grid, axes):
    """Refuse a budget when a second term or a switch changes its meaning."""
    ref = grid.get('ref_config')
    if not isinstance(ref, str) or not ref:
        raise ValueError(f'{axes[0]} requires ref_config')
    path = Path(ref)
    root_path = _DATA.parents[1] / path
    if root_path.is_file():
        if path.is_file() and not path.samefile(root_path):
            raise ValueError(f'{axes[0]} has two possible base files. Use an absolute path.')
        path = root_path
    try:
        with path.open('rb') as stream:
            base = _flatten(tomllib.load(stream))
    except (OSError, ValueError) as exc:
        raise ValueError(f'Cannot check {axes[0]} against {ref}: {exc}') from exc
    if str(base.get('version')) != '2.0':
        version = base.get('version', base.get('config_version', 'unknown'))
        raise ValueError(
            f'{axes[0]} reads {path.resolve()} (version {version}). '
            'Point ref_config at the original 2.0 file.'
        )
    initial = base.get('delivery.initial', 'elements')
    if initial != 'elements':
        raise ValueError(
            f'{axes[0]} requires a 2.0 base with element delivery. '
            f'ref_config points to {path.resolve()} with delivery.initial = {initial!r}.'
        )
    for switch in (
        'delivery.initial',
        'planet.volatile_mode',
        'planet.elements.use_metallicity',
    ):
        if switch in grid:
            raise ValueError(f'Cannot combine {axes[0]} with {switch}')
    for key in axes:
        element = key.rsplit('.', 1)[1][0]
        if element != 'H' and base.get('delivery.elements.use_metallicity'):
            raise ValueError(f'{key} conflicts with use_metallicity in {ref}')
        conflicts = sorted(
            other
            for other in _ELEMENT_FIELDS - {key}
            if other.startswith(f'delivery.elements.{element}') and base.get(other)
        )
        if conflicts:
            message = f'{key} conflicts with {", ".join(conflicts)} in {path.resolve()}.'
            if key == 'delivery.elements.CH_ratio' and 'delivery.elements.C_kg' in conflicts:
                message += (
                    ' In 2.0, C_kg has no effect if every CH_ratio is above 1e-10. '
                    'Only in that case can you omit C_kg from a copy of the base.'
                )
            raise ValueError(message)


def translate_grid(grid_toml: dict):
    """Translate a 2.0 grid to 3.4 and check its axes against the original base."""
    _stub_pipeline()
    from proteus.config.orphans import field_path_kind

    report = MigrationReport()
    out = {'config_version': CURRENT_VERSION}
    owners = {}
    axes = []

    def add(key, target, value):
        """Keep exactly one source for each output field."""
        if target in owners:
            raise ValueError(f'{owners[target]} and {key} both set {target}')
        owners[target] = key
        out[target] = value

    for key, val in grid_toml.items():
        if key in ('version', 'config_version'):
            continue
        new_key = key
        if key in _ELEMENT_FIELDS:
            axes.append(key)
            name = key.rsplit('.', 1)[1]
            prefix = f'planet.elements.{name[0]}'
            unit = name.split('_')[1]
            mode = f'{name[0]}/H' if unit == 'ratio' else unit
            new_key = f'{prefix}_budget'
            add(key, f'{prefix}_mode', {'method': 'direct', 'values': [mode]})
            report.warnings.append(f'{new_key} uses {prefix}_mode = "{mode}".')
        elif '.' in key:
            new_key, val = _translate_grid_axis(key, val, report)
        elif key in ('struct', 'interior', 'delivery') or field_path_kind(key) == 'section':
            raise ValueError(f'{key} is a section: quote each axis, as in ["struct.mass_tot"]')
        add(key, new_key, val)
        if new_key != key:
            report.renamed.append((key, new_key))
    if axes:
        _check_grid_base(grid_toml, axes)
    if grid_toml.get('ref_config'):
        report.warnings.append('Migrate the base separately and point ref_config to that file.')
    return out, report


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------


def _dump_toml(nested, path):
    import tomlkit

    with open(path, 'w') as f:
        tomlkit.dump(_replace_none(nested), f)


def _replace_none(d):
    """Replace None with the string 'none' so the result round-trips as TOML."""
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out[k] = _replace_none(v)
        elif v is None:
            out[k] = 'none'
        else:
            out[k] = v
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description='Migrate a PROTEUS config from 2.0 to 3.4.')
    ap.add_argument('input', type=Path, help='2.0 TOML config (or grid config with --grid)')
    ap.add_argument('-o', '--output', type=Path, default=None, help='output path')
    ap.add_argument('--grid', action='store_true', help='input is a grid config')
    args = ap.parse_args(argv)

    with open(args.input, 'rb') as f:
        data = tomllib.load(f)

    _stub_pipeline()
    from proteus.config.orphans import UnknownConfigKeyError

    try:
        nested, report = translate_grid(data) if args.grid else translate(data)
    except UnknownConfigKeyError as exc:
        print(
            f'Not written: the migration of {args.input} produced keys the 3.4 schema '
            f'rejects. This is a fault in the migration tables, not in the input.\n{exc}',
            file=sys.stderr,
        )
        return 1
    except ValueError as exc:
        if not args.grid:
            raise
        print(f'Cannot migrate {args.input}: {exc}', file=sys.stderr)
        return 1

    out = args.output or args.input.with_suffix('.v3.toml')
    _dump_toml(nested, out)
    print(f'Wrote {out}')
    clim = data.get('atmos_clim', {})
    if (
        (args.grid or clim.get('module', 'agni') == 'agni')
        and 'continua' not in clim
        and 'atmos_clim.continua' not in data
    ):
        print(
            'AGNI now includes the gas continuum by default (atmos_clim.continua), '
            'so AGNI runs with a spectral file give different results.'
        )
    print(report.text())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
