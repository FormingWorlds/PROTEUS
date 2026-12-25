from __future__ import annotations

import math

from attrs import define, field
from attrs.validators import ge, gt, in_, lt

from ._converters import none_if_none


def valid_use_vm_mol(instance, attribute, value):
    """Refuse the upwind molecular-diffusion scheme, which VULCAN aborts on."""
    if value:
        raise ValueError(
            f'{attribute.name}=true is not supported; '
            'VULCAN upwind scheme for molecular diffusion is in development'
        )


def valid_ini_mix(instance, attribute, value):
    """Refuse `ini_mix = 'previous'` unless the surface mixing ratios are fixed."""
    if (value == 'previous') and not instance.fix_surf:
        raise ValueError(f"{attribute.name} = 'previous' requires fix_surf = true")


def valid_escape_bc(instance, attribute, value):
    """Refuse `escape_bc = true` unless the surface mixing ratios are fixed.

    Escape removes elements selectively at the top, so a zero-flux bottom would let the
    column drain without reaching a steady state.
    """
    if value and not instance.fix_surf:
        raise ValueError(
            f'`Setting {attribute.name} = true` requires `fix_surf = true` in order to conserve mass.'
        )


def valid_mode(instance, attribute, value):
    """Refuse coupled chemistry, and automatic chemistry without a module."""
    if value == 'online':
        raise ValueError(
            "atmos_chem.mode = 'online' is not yet implemented; use 'offline' or 'none'"
        )
    if (value == 'offline') and (instance.module is None):
        raise ValueError("atmos_chem.mode = 'offline' requires atmos_chem.module != 'none'")


def valid_photo_on(instance, attribute, value):
    """Refuse VULCAN's SNCHO network without photochemistry, which VULCAN does not have."""
    if instance.module == 'vulcan' and instance.vulcan.network == 'SNCHO' and not value:
        raise ValueError(
            "atmos_chem.photo_on = false is not available with the VULCAN network 'SNCHO', "
            'which VULCAN has only with photochemistry; use CHO or NCHO without it'
        )


def valid_moldiff_on(instance, attribute, value):
    """Refuse VULCAN condensation, with or without settling, when molecular diffusion is off."""
    if value or instance.module != 'vulcan' or not instance.vulcan.use_condense:
        return
    if instance.vulcan.use_settling:
        raise ValueError(
            'atmos_chem.vulcan.use_settling = true needs atmos_chem.moldiff_on = true, because '
            'VULCAN ignores the settling velocity without molecular diffusion; switch '
            'molecular diffusion on, which condensation needs too, or settling off'
        )
    raise ValueError(
        'atmos_chem.vulcan.use_condense = true needs atmos_chem.moldiff_on = true, because '
        'VULCAN condenses no gas without molecular diffusion; switch molecular diffusion on '
        'or condensation off'
    )


def _number(value) -> float:
    """A chemistry time or target value as a float; true and false are refused."""
    if isinstance(value, bool):
        raise ValueError(f'atmos_chem.times values must be numbers, got {value}')
    return float(value)


def times_to_floats(value):
    """Convert chemistry times [yr] or targets to floats; leave strings as they are.

    A list of times becomes a list of floats. A table of helpfile keys becomes a dict of
    float lists, a single number becoming a one-element list; its `end` entry is kept.
    """
    if isinstance(value, (list, tuple)):
        return [_number(t) for t in value]
    if isinstance(value, dict):
        out = {}
        for key, vals in value.items():
            if key == 'end':
                out[key] = vals
            elif isinstance(vals, (list, tuple)):
                out[key] = [_number(v) for v in vals]
            else:
                out[key] = [_number(vals)]
        return out
    return value


def _valid_target_table(table: dict) -> None:
    """Accept a table of helpfile keys, each with a non-empty list of finite values.

    `Time` values are at least 0 yr. The key `end` takes a bool and adds the final state.
    The table must select something.
    """
    from proteus.utils.coupler import GetHelpfileKeys

    if 'end' in table and not isinstance(table['end'], bool):
        raise ValueError(
            f'atmos_chem.times table: end must be true or false, got {table["end"]}'
        )
    keys = [k for k in table if k != 'end']
    if not keys and not table.get('end', False):
        raise ValueError('atmos_chem.times table selects no targets')
    known = set(GetHelpfileKeys())
    for key in keys:
        if key not in known:
            raise ValueError(f"atmos_chem.times table: '{key}' is not a helpfile column")
        vals = table[key]
        if len(vals) == 0:
            raise ValueError(f'atmos_chem.times table: {key} has no values')
        if not all(math.isfinite(v) for v in vals):
            raise ValueError(f'atmos_chem.times table: {key} values must be finite, got {vals}')
        if key == 'Time' and min(vals) < 0:
            raise ValueError(f'atmos_chem.times table: Time values must be >= 0 yr, got {vals}')


def valid_times(instance, attribute, value):
    """Accept 'end', 'all', a non-empty list of finite times >= 0 [yr], or a target table."""
    if isinstance(value, dict):
        _valid_target_table(value)
        return
    if isinstance(value, str):
        if value not in ('end', 'all'):
            raise ValueError(
                f"atmos_chem.times must be 'end', 'all' or a list of times, or a table of helpfile keys, got '{value}'"
            )
        return
    if not isinstance(value, list):
        raise ValueError(
            f"atmos_chem.times must be 'end', 'all' or a list of times, or a table of helpfile keys, got {value}"
        )
    if len(value) == 0:
        raise ValueError('atmos_chem.times must not be an empty list')
    for t in value:
        if not (math.isfinite(t) and (t >= 0)):
            raise ValueError(f'atmos_chem.times must be finite and >= 0 yr, got {t}')


@define
class Vulcan:
    """VULCAN chemistry module.

    Attributes
    ----------
    clip_fl : float
        Stellar flux floor [ergs cm-2 s-1 nm-1].
    clip_vmr : float
        Neglect species with surface VMR < clip_vmr.
    make_funs : bool
        Make functions from chemical network.
    ini_mix : str
        Initial mixing ratios. Options: profile (the climate profile), outgas (the surface mixing ratios at every level), previous (the result of the latest earlier chemistry snapshot, interpolated in log pressure; needs fix_surf = true; falls back to profile when there is none).
    fix_surf : bool
        Fix the surface mixing ratios based on outgassed composition.
    escape_bc : bool
        Upper boundary condition. If true, each atom in the network leaves the top layer at the PROTEUS escape rate; requires fix_surf = true. If false, no gas crosses the top.
    network : str
        Chemical network. Options: CHO, NCHO, SNCHO.
    save_frames : bool
        Save simulation state as plots.
    yconv_cri : float
        Steady state - max change in mixing ratio over test period
    slope_cri : float
        Steady state - max rate of change of mixing ratio over test period
    yconv_min : float
        Steady state - alternative max change in mixing ratio, accepted when the rate of change is also below VULCAN's diffusion-limited slope.
    st_factor : float
        Steady state - the test period starts at this fraction of the elapsed model time, in (0, 1).
    conv_step : int
        Steady state - maximum number of solver steps the test period reaches back.
    use_vm_mol : bool
        Use the upwind scheme for molecular diffusion. Must be false, because VULCAN does not support it yet.
    use_vz : bool
        Include vertical advection at the constant updraft velocity `atmos_chem.updraft_const`.
    use_condense : bool
        Include condensation of every gas that the selected network can condense. Needs `atmos_chem.moldiff_on = true`, because VULCAN condenses no gas without molecular diffusion.
    use_settling : bool
        Include gravitational settling of the condensate particles. Has an effect only with `use_condense`, and then needs `atmos_chem.moldiff_on = true`, because VULCAN ignores the settling velocity without molecular diffusion.
    r_p : float
        Default radius of every condensate particle [cm].
    runtime : float
        Maximum integrated model time [s].
    dttry : float
        Initial solver timestep [s].
    dt_min : float
        Minimum solver timestep [s].
    atol : float
        Absolute tolerance on number density [cm-3].
    mtol : float
        Mixing ratio below which a species is ignored in the truncation error.
    mtol_conv : float
        Mixing ratio below which a species is ignored in the steady-state test.
    flux_atol : float
        Absolute tolerance on the actinic flux [photons cm-2 s-1 nm-1].
    rtol : float
        Relative tolerance for adjusting the solver step size.
    post_conden_rtol : float
        Relative tolerance used once condensation stops.
    couple_agni : bool
        Solve the climate again with AGNI while the chemistry runs, from the composition VULCAN computes, until the temperature and the chemistry agree. The eddy diffusion then also comes from AGNI, unless `atmos_chem.Kzz_const` is set. Needs `atmos_clim.module = 'agni'` with `atmos_clim.agni.solve_energy = true`.
    agni_call_frq : int
        With `couple_agni`, VULCAN solver steps between climate updates; 0 updates the climate only when the chemistry reaches a steady state.
    agni_T_rtol : float
        With `couple_agni`, the run ends when the climate update made at a steady state changes the temperature by at most this fraction in every layer.
    agni_max_calls : int
        With `couple_agni`, climate updates made at steady states before VULCAN stops with the temperature still changing.
    """

    clip_fl: float = field(default=1e-20)
    clip_vmr: float = field(default=1e-10)
    make_funs: bool = field(default=True)
    ini_mix: str = field(
        default='profile',
        validator=(in_(('profile', 'outgas', 'previous')), valid_ini_mix),
    )
    fix_surf: bool = field(default=False)
    escape_bc: bool = field(default=False, validator=valid_escape_bc)
    network: str = field(default='SNCHO', validator=in_(('CHO', 'NCHO', 'SNCHO')))
    save_frames: bool = field(default=False)
    yconv_cri: float = field(default=0.05)
    slope_cri: float = field(default=1e-4)
    yconv_min: float = field(default=0.5, validator=gt(0))
    st_factor: float = field(default=0.5, validator=(gt(0), lt(1)))
    conv_step: int = field(default=100, validator=gt(0))
    use_vm_mol: bool = field(default=False, validator=valid_use_vm_mol)
    use_vz: bool = field(default=False)
    use_condense: bool = field(default=False)
    use_settling: bool = field(default=False)
    r_p: float = field(default=5e-3, validator=gt(0))
    runtime: float = field(default=1e22, validator=gt(0))
    dttry: float = field(default=1e-8, validator=gt(0))
    dt_min: float = field(default=1e-10, validator=gt(0))
    atol: float = field(default=0.1, validator=gt(0))
    mtol: float = field(default=1e-22, validator=gt(0))
    mtol_conv: float = field(default=1e-20, validator=gt(0))
    flux_atol: float = field(default=1.0, validator=gt(0))
    rtol: float = field(default=0.9, validator=gt(0))
    post_conden_rtol: float = field(default=0.1, validator=gt(0))
    couple_agni: bool = field(default=False)
    agni_call_frq: int = field(default=0, validator=ge(0))
    agni_T_rtol: float = field(default=1e-2, validator=gt(0))
    agni_max_calls: int = field(default=10, validator=gt(0))


@define
class AtmosChem:
    """Atmosphere chemistry parameters, model selection.

    Attributes
    ----------
    module : str
        Chemistry module
    vulcan : Vulcan
        VULCAN  module options
    mode : str
        When to run the chemistry module automatically. Options: none (only with `proteus offchem`), offline (after the simulation ends), online (not yet implemented).
    times : str | list[float] | dict[str, list[float] | bool]
        Snapshots to run the chemistry on, with `mode = 'offline'` or `proteus offchem`. Options: end (the final state), all (every atmosphere snapshot), a list of times [yr], each selecting the first helpfile row at or after it, or a table of helpfile keys, each with a list of values in the unit of that column, such as `{Time = [1e2, 1e3], Phi_global = [0.01], T_surf = [1500]}`; each value selects every helpfile row at which its column reaches or crosses it, and `end = true` in the table adds the final state. With a list or a table, the run also writes an atmosphere snapshot at each target row; the chemistry of a target uses the latest atmosphere snapshot at or before its row.
    photo_on : bool
        Use photochemistry. Required with the VULCAN network SNCHO, which VULCAN has only with photochemistry.
    Kzz_on : bool
        Use Kzz.
    Kzz_const : float
        Constant Kzz value [cm2/s]. If 'none', Kzz is read from NetCDF file.
    moldiff_on : bool
        Use molecular diffusion. Required with `atmos_chem.vulcan.use_condense`, because without it VULCAN condenses no gas and ignores the settling velocity of the particles.
    updraft_const : float
        Updraft velocity [cm/s].

    """

    module: str | None = field(
        default='none', validator=in_((None, 'vulcan', 'dummy')), converter=none_if_none
    )

    vulcan: Vulcan = field(factory=Vulcan)

    mode: str | None = field(
        default='none',
        validator=(in_((None, 'offline', 'online')), valid_mode),
        converter=none_if_none,
    )
    times: str | list[float] | dict[str, list[float] | bool] = field(
        default='end', validator=valid_times, converter=times_to_floats
    )
    photo_on: bool = field(default=True, validator=valid_photo_on)
    Kzz_on: bool = field(default=True)
    Kzz_const: float | str | None = field(default=None, converter=none_if_none)
    moldiff_on: bool = field(default=True, validator=valid_moldiff_on)
    updraft_const: float = field(default=0.0)
