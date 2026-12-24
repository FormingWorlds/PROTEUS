"""Ocean and high-pressure ice in the condensed water of a planet (``outgas.water_layer``).

AGNI condenses water at the surface and returns the mass per area as ``H2O_ocean``. A deep
ocean freezes at its base, because the melting temperature of the ices V, VI and VII rises
faster with pressure than the temperature of the water. After each atmosphere step this
module splits the condensed water into a liquid ocean and the ice below it, writes the
result to the helpfile and warns once when ice would form. It reports only: no other module
reads its columns.

Every property comes from the PALEOS water table (Attia et al. 2026, A&A 713, A225), a
regridded AQUA equation of state (Haldemann et al. 2020, A&A 643, A105):

- The melting line is the boundary between the liquid and the solid nodes of the table.
- The ocean follows the isentrope from the sea surface at (``P_gas``, ``T_surf``).
- Ice starts where the isentrope meets the melting line. The ice below it has the density
  of the solid nodes next to the melting line.
- The layer is a spherical shell on the rock surface ``R_int`` with the constant gravity of
  the row, ``dP = rho g dz`` and ``dM = 4 pi r**2 rho dz``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import brentq

from proteus.utils.constants import element_mmw, gas_list

if TYPE_CHECKING:
    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)

WATER_TABLE = 'paleos_water_eos_table_pt.dat'
# Range of the table used here: every ocean isentrope below 40 GPa stays inside it.
P_RANGE = (1.0e2, 4.0e10)  # [Pa]
T_RANGE = (240.0, 2500.0)  # [K]
P_DEEP = 1.0e7  # [Pa] above this, a liquid node followed by a solid one is on the line
# Nodes this near to a phase boundary hold a mean of 2 phases: (pressure, temperature) nodes.
MIXED = (6, 2)
BEYOND_LINE = 2.0  # the liquid goes on to this multiple of its last pure pressure

NOT_EVALUATED, NO_WATER, OCEAN, ICE_BELOW_OCEAN, ICE_UNDER_GAS = range(5)

H_IN_WATER = 2.0 * element_mmw['H'] / (2.0 * element_mmw['H'] + element_mmw['O'])


@dataclass(frozen=True)
class WaterTable:
    """Liquid water, ice and the melting line of the PALEOS water table.

    Attributes
    ----------
    P, T : np.ndarray
        Pressure [Pa] and temperature [K] nodes, ascending. ``T`` holds the nodes with liquid.
    rho_liquid, s_liquid : np.ndarray
        Density [kg m-3] and specific entropy [J kg-1 K-1] of the liquid, shape (P, T).
        Outside the pure liquid nodes both are extrapolated in pressure.
    P_liquid : np.ndarray
        Largest pressure [Pa] at which each temperature node may be used as liquid.
    rho_ice : np.ndarray
        Density [kg m-3] of the warmest pure ice at each pressure node.
    line_T, line_P : np.ndarray
        Melting line of the ices III, V, VI and VII: temperature [K] and pressure [Pa].
    ice_Ih_T : np.ndarray
        Melting temperature [K] of ice Ih at each pressure node, 0 where it does not exist.
    """

    P: np.ndarray
    T: np.ndarray
    rho_liquid: np.ndarray
    s_liquid: np.ndarray
    P_liquid: np.ndarray
    rho_ice: np.ndarray
    line_T: np.ndarray
    line_P: np.ndarray
    ice_Ih_T: np.ndarray

    def melting_pressure(self, T):
        """Pressure [Pa] at which water at ``T`` [K] turns to ice: 0 below the line, inf above."""
        x, y = np.log(self.line_T), np.log(self.line_P)
        return np.exp(np.interp(np.log(T), x, y, left=-np.inf, right=np.inf))

    def melting_temperature(self, P):
        """Melting temperature [K] of the ice at ``P`` [Pa], 0 below the start of the line."""
        x, y = np.log(self.line_P), np.log(self.line_T)
        return np.exp(np.interp(np.log(P), x, y, left=-np.inf))

    def is_frozen(self, P: float, T: float) -> bool:
        """True when water at ``P`` [Pa] and ``T`` [K] is ice."""
        T_Ih = np.interp(np.log(P), np.log(self.P), self.ice_Ih_T)
        return bool(P >= self.melting_pressure(T) or T < T_Ih)

    def isentrope(self, P_top: float, T_top: float):
        """Liquid isentrope from (``P_top`` [Pa], ``T_top`` [K]) down to the end of the table.

        Returns
        -------
        P, T, rho : np.ndarray
            Pressure [Pa], temperature [K] and density [kg m-3]; the first point is the top.
        """
        lnP, lnT = np.log(self.P), np.log(self.T)
        i = int(np.clip(np.searchsorted(self.P, P_top, side='right') - 1, 0, self.P.size - 2))
        w = (np.log(P_top) - lnP[i]) / (lnP[i + 1] - lnP[i])
        s_top, rho_top = (
            np.interp(np.log(T_top), lnT, (1.0 - w) * grid[i] + w * grid[i + 1])
            for grid in (self.s_liquid, self.rho_liquid)
        )
        below = np.flatnonzero(self.P > P_top)
        first = np.searchsorted(self.P_liquid, self.P[below])
        x = [np.interp(s_top, self.s_liquid[k, j:], lnT[j:]) for k, j in zip(below, first)]
        rho = [np.interp(v, lnT, self.rho_liquid[k]) for k, v in zip(below, x)]
        P = np.append(P_top, self.P[below])
        return P, np.append(T_top, np.exp(x)), np.append(rho_top, rho)


@dataclass(frozen=True)
class WaterLayer:
    """Split of the condensed water: masses [kg], depths [m], pressures [Pa], temperature [K].

    ``state`` is ``NOT_EVALUATED``, ``NO_WATER``, ``OCEAN``, ``ICE_BELOW_OCEAN`` or
    ``ICE_UNDER_GAS``. Without ice, ``P_ice_top`` and ``T_ice_top`` are 0.
    """

    state: int
    M_ocean: float = 0.0
    M_ice: float = 0.0
    D_ocean: float = 0.0
    D_ice: float = 0.0
    P_ice_top: float = 0.0
    T_ice_top: float = 0.0
    P_base: float = 0.0


def _grow(mask: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """``mask`` with each True node spread over ``rows`` pressure and ``cols`` temperature nodes."""
    out = mask.copy()
    for k in range(1, rows + 1):
        out[k:] |= mask[:-k]
        out[:-k] |= mask[k:]
    spread = out.copy()
    for k in range(1, cols + 1):
        spread[:, k:] |= out[:, :-k]
        spread[:, :-k] |= out[:, k:]
    return spread


def _extend(P: np.ndarray, column: np.ndarray, pure: np.ndarray) -> np.ndarray:
    """``column`` with the nodes outside the pure liquid replaced by an extrapolation.

    It is linear in P towards low pressure and in sqrt(P) towards high pressure, where the
    slopes of density and entropy fall about as P**-0.5.
    """
    n = np.flatnonzero(pure)
    lo, hi, out = n[0], n[-1], column.copy()
    reach = min(6, hi - lo)
    for edge, inner, side, x in (
        (lo, lo + reach, slice(0, lo), P),
        (hi, hi - reach, slice(hi + 1, None), np.sqrt(P)),
    ):
        slope = (column[inner] - column[edge]) / (x[inner] - x[edge])
        out[side] = column[edge] + slope * (x[side] - x[edge])
    return out


def _melting_line(P: np.ndarray, T: np.ndarray, liquid: np.ndarray, solid: np.ndarray):
    """Melting line [K, Pa] between the liquid and the solid nodes above ``P_DEEP``.

    PALEOS regrids the coarser AQUA grid, so 1 to 3 neighbouring temperature nodes have the
    same pressure bracket. One point per bracket, at its mean ln P and at the mean ln T of
    these nodes, removes the stair steps.
    """
    points = {}
    for j in range(T.size):
        i = np.flatnonzero(liquid[:-1, j] & solid[1:, j] & (P[:-1] > P_DEEP))
        if i.size:
            points.setdefault(int(i[0]), []).append(np.log(T[j]))
    if len(points) < 2 or list(points) != sorted(points):
        raise ValueError('The water table has no melting line that rises with temperature.')
    line_P = [np.sqrt(P[i] * P[i + 1]) for i in points]
    return np.exp([np.mean(lnT) for lnT in points.values()]), np.array(line_P)


def build_water_table(P, T, rho, s, phase) -> WaterTable:
    """Build a :class:`WaterTable` from the columns of the PALEOS water table.

    Parameters
    ----------
    P, T, rho, s : array_like
        Pressure [Pa], temperature [K], density [kg m-3] and specific entropy [J kg-1 K-1] of
        each node, in any order. The nodes form a full rectangle.
    phase : array_like of str
        PALEOS phase name of each node.

    Returns
    -------
    WaterTable
        The liquid, the ice and the melting line inside ``P_RANGE`` and ``T_RANGE``.
    """
    P, T = np.asarray(P, float), np.asarray(T, float)
    keep = (P >= P_RANGE[0]) & (P <= P_RANGE[1]) & (T >= T_RANGE[0]) & (T <= T_RANGE[1])
    (P, i), (T, j) = (np.unique(x[keep], return_inverse=True) for x in (P, T))
    if keep.sum() != P.size * T.size:
        raise ValueError('The water table is not a full rectangle in pressure and temperature.')

    def grid(column):
        column = np.asarray(column)[keep]
        out = np.empty((P.size, T.size), dtype=column.dtype)
        out[i, j] = column
        return out

    rho, s, phase = grid(rho), grid(s), grid(phase)
    solid = np.char.startswith(phase, 'solid')
    liquid = (phase == 'liquid') | (phase == 'supercritical')
    line_T, line_P = _melting_line(P, T, liquid, solid)

    pure = liquid & ~_grow(~liquid, *MIXED)
    wet = np.flatnonzero(pure.sum(axis=0) > 1)
    last = P.size - 1 - np.argmax(pure[::-1, wet], axis=0)
    ice = solid & ~_grow(~solid, *MIXED)
    warmest = T.size - 1 - np.argmax(ice[:, ::-1], axis=1)
    n_Ih = np.count_nonzero(phase == 'solid-ice-Ih', axis=1)
    return WaterTable(
        P=P,
        T=T[wet],
        rho_liquid=np.array([_extend(P, rho[:, k], pure[:, k]) for k in wet]).T,
        s_liquid=np.array([_extend(P, s[:, k], pure[:, k]) for k in wet]).T,
        P_liquid=np.maximum.accumulate(BEYOND_LINE * P[last]),
        rho_ice=rho[np.arange(P.size), warmest],
        line_T=line_T,
        line_P=line_P,
        ice_Ih_T=np.where(n_Ih > 0, np.sqrt(T[n_Ih - 1] * T[n_Ih]), 0.0),
    )


def read_water_table(path: str) -> WaterTable:
    """Read the PALEOS water table at ``path``."""
    from zalmoxis.eos.interpolation import read_table_columns

    kind = [('P', float), ('T', float), ('rho', float), ('s', float), ('phase', 'U16')]
    data = read_table_columns(path, usecols=(0, 1, 2, 4, 9), dtype=kind)
    return build_water_table(*(data[name] for name, _ in kind))


def _shell(load, volume, base: float, radius: float, gravity: float):
    """Load [Pa], depth [m] and mass above [kg] at the levels of a shell on ``radius``.

    ``load`` is the pressure less the pressure at the top of the shell and ``volume`` the
    specific volume [m3 kg-1] at each level. The shell ends at the load ``base``, the last
    level returned. Exact where the volume is constant between levels.
    """
    n = int(np.searchsorted(load, base))
    x = np.append(load[:n], base)
    v = np.append(volume[:n], np.interp(base, load, volume))
    dP = np.diff(x)
    depth = np.append(0.0, np.cumsum(0.5 * dP * (v[1:] + v[:-1]))) / gravity
    r = radius + depth[-1] - depth
    area = 4.0 * np.pi * (r[1:] ** 2 + r[1:] * r[:-1] + r[:-1] ** 2) / 3.0
    return x, depth, np.append(0.0, np.cumsum(area * dP)) / gravity


def _column(table: WaterTable, P_top: float, T_top: float):
    """Pressure [Pa] and specific volume [m3 kg-1] down the water, and the top of the ice.

    The top of the ice [Pa, K] is (inf, 0) where the isentrope stays liquid. The pressure at
    the top of ice below an ocean stands twice, with the volume of the water and of the ice.
    """
    if table.is_frozen(P_top, T_top):
        P = np.append(P_top, table.P[table.P > P_top])
        return P, 1.0 / np.interp(P, table.P, table.rho_ice), P_top, T_top
    P, T, rho = table.isentrope(P_top, T_top)
    excess = table.melting_temperature(P) - T
    cold = 1 + np.flatnonzero(excess[1:] >= 0.0)
    if not cold.size:
        return P, 1.0 / rho, np.inf, 0.0
    k = cold[0]
    w = np.clip(excess[k - 1] / (excess[k - 1] - excess[k]), 0.0, 1.0)
    P_ice = float(P[k - 1] * (P[k] / P[k - 1]) ** w)
    deep = np.append(P_ice, table.P[table.P > P_ice])
    volume = np.append(1.0 / rho[:k], np.interp(P_ice, P, 1.0 / rho))
    volume = np.append(volume, 1.0 / np.interp(deep, table.P, table.rho_ice))
    return (
        np.concatenate([P[:k], [P_ice], deep]),
        volume,
        P_ice,
        float(table.melting_temperature(P_ice)),
    )


def split_water(
    table: WaterTable, mass: float, P_gas: float, T_surf: float, radius: float, gravity: float
) -> WaterLayer | None:
    """Split condensed water into a liquid ocean and the ice below it.

    Parameters
    ----------
    table : WaterTable
        Properties of water.
    mass : float
        Condensed water [kg]. Less than 1 kg counts as no water.
    P_gas : float
        Pressure at the sea surface, the weight of the gas above it [Pa].
    T_surf : float
        Temperature of the sea surface [K].
    radius : float
        Radius of the rock surface [m], the base of the water.
    gravity : float
        Gravity [m s-2], constant over the layer.

    Returns
    -------
    WaterLayer or None
        The split, or None when the water goes deeper than the table (40 GPa).

    Notes
    -----
    Water that is ice at (``P_gas``, ``T_surf``) counts as ice in full. Below 273 K this is an
    upper limit, because an ocean can lie under a lid of ice Ih.
    """
    if mass < 1.0:
        return WaterLayer(state=NO_WATER)
    P_top = max(P_gas, table.P[0])
    P, volume, P_ice, T_ice = _column(table, P_top, T_surf)

    load, load_ice = P - P_top, P_ice - P_top

    def missing(base):
        return _shell(load, volume, base, radius, gravity)[2][-1] - mass

    if missing(load[-1]) < 0.0:
        return None
    plane = mass * gravity / (4.0 * np.pi * radius**2)  # the load without curvature
    base = brentq(missing, 0.0, load[-1], xtol=1e-12 * plane, rtol=1e-14)
    x, depth, above = _shell(load, volume, base, radius, gravity)
    P_base = P_top + base
    if base <= load_ice:
        layer = WaterLayer(OCEAN, M_ocean=mass, D_ocean=float(depth[-1]), P_base=P_base)
    else:
        top = int(np.searchsorted(x, load_ice))
        layer = WaterLayer(
            state=ICE_BELOW_OCEAN if top else ICE_UNDER_GAS,
            M_ocean=float(above[top]),
            M_ice=float(above[-1] - above[top]),
            D_ocean=float(depth[top]),
            D_ice=float(depth[-1] - depth[top]),
            P_ice_top=P_ice,
            T_ice_top=T_ice,
            P_base=P_base,
        )
    _assert_layer(layer, mass, P_top)
    return layer


def _assert_layer(layer: WaterLayer, mass: float, P_top: float) -> None:
    """Raise when a split loses mass or has its pressures in the wrong order."""
    P_ice = layer.P_ice_top if layer.M_ice > 0.0 else P_top
    closed = abs(layer.M_ocean + layer.M_ice - mass) <= 1e-9 * mass
    if not (closed and P_top <= P_ice <= layer.P_base and min(layer.M_ocean, layer.M_ice) >= 0):
        raise RuntimeError(f'Inconsistent water layer for {mass:.6e} kg of water: {layer}')


def _condensed_water(hf_row: dict) -> tuple[float, float]:
    """Condensed water [kg] and the pressure of the gas above it [Pa] of a solved row.

    AGNI gives each condensate as mass per area on ``R_int`` [kg m-2]. ``P_surf`` [bar] is
    the weight of all volatiles, so the gas has this pressure less the weight of the
    condensates. The condensed water is at most the water outside the interior.
    """
    area = 4.0 * np.pi * hf_row['R_int'] ** 2
    load = sum(hf_row[f'{gas}_ocean'] for gas in gas_list)
    P_gas = max(hf_row['P_surf'] * 1e5 - hf_row['gravity'] * load, 0.0)
    return min(hf_row['H2O_ocean'] * area, hf_row['H2O_kg_atm']), P_gas


def _warn_once(warned: set, name: str, text: str) -> None:
    """Log ``text`` as a warning unless ``name`` is in ``warned`` already."""
    if name not in warned:
        warned.add(name)
        log.warning(text)


@lru_cache(maxsize=1)
def _installed_table(offline: bool) -> WaterTable:
    """The water table of the data folder, fetched first unless ``offline``.

    The first call takes about 5 s and later calls return its result. fwl-io hashes the whole
    file on each fetch, so the fetch is part of what is kept.
    """
    from proteus.data import EOS_PALEOS_H2O, dataset_dir, fetch_dataset_file

    if not offline:
        fetch_dataset_file(EOS_PALEOS_H2O, WATER_TABLE)
    return read_water_table(str(dataset_dir(EOS_PALEOS_H2O) / WATER_TABLE))


def _load_table(offline: bool, warned: set) -> WaterTable | None:
    """The installed water table, or None after 1 warning when it cannot be read."""
    from zalmoxis.eos.registry_guard import StaleTableError

    from proteus.data import EOS_PALEOS_H2O
    from proteus.utils.data import _fetch_errors

    if 'table' in warned:
        return None
    try:
        return _installed_table(offline)
    except (*_fetch_errors(), StaleTableError, ValueError) as exc:
        _warn_once(
            warned,
            'table',
            f'Water condenses, but the PALEOS water table cannot be read ({exc}). The split '
            'into ocean and ice is not reported. To get the table (240 MB), run '
            f'"fwl-io fetch --key {EOS_PALEOS_H2O}".',
        )
        return None


def _split_row(config: Config, hf_row: dict, warned: set) -> tuple[WaterLayer, float]:
    """The split of a solved row and the pressure of the gas above it [Pa].

    The state is ``NOT_EVALUATED``, with the pressure 0, with the option off, without AGNI,
    without the water table, for water deeper than 40 GPa and for a row with a value that is
    not finite.
    """
    skipped = WaterLayer(state=NOT_EVALUATED), 0.0
    if config.outgas.water_layer == 'off' or config.atmos_clim.module != 'agni':
        return skipped
    mass, P_gas = _condensed_water(hf_row)
    if not np.all(np.isfinite([mass, P_gas, hf_row['T_surf']])):
        return skipped
    if mass < 1.0:
        return WaterLayer(state=NO_WATER), P_gas
    table = _load_table(config.params.offline, warned)
    if table is None:
        return skipped
    layer = split_water(
        table, mass, P_gas, hf_row['T_surf'], hf_row['R_int'], hf_row['gravity']
    )
    if layer is None:
        text = 'The condensed water goes deeper than 40 GPa. Its ice is not reported.'
        _warn_once(warned, 'deep', text)
        return skipped
    return layer, P_gas


def report_water_layer(config: Config, hf_row: dict, warned: set) -> None:
    """Write the water columns of a solved atmosphere step and warn once when ice would form.

    Parameters
    ----------
    config : Config
        PROTEUS configuration; read for ``outgas.water_layer``, ``atmos_clim.module`` and
        ``params.offline``.
    hf_row : dict
        Current helpfile row. Read: the ``<gas>_ocean`` columns [kg m-2], ``H2O_kg_atm`` [kg],
        ``P_surf`` [bar], ``T_surf`` [K], ``R_int`` [m] and ``gravity`` [m s-2]. Written: the 9
        columns below. They are 0 in a row that the report does not evaluate.
    warned : set
        Names of the warnings that this run has logged; new names are added.
    """
    layer, P_gas = _split_row(config, hf_row, warned)
    hf_row['P_gas'] = P_gas * 1e-5  # [bar]
    hf_row['H_kg_ocean'] = layer.M_ocean * H_IN_WATER
    hf_row['O_kg_ocean'] = layer.M_ocean * (1.0 - H_IN_WATER)
    hf_row['H_kg_ice'] = layer.M_ice * H_IN_WATER
    hf_row['O_kg_ice'] = layer.M_ice * (1.0 - H_IN_WATER)
    hf_row['P_ice_top'] = layer.P_ice_top
    hf_row['T_ice_top'] = layer.T_ice_top
    hf_row['D_ice_layer'] = layer.D_ice
    hf_row['water_state'] = float(layer.state)
    if layer.M_ice > 0.0:
        under_gas = layer.state == ICE_UNDER_GAS
        place = 'directly under the gas' if under_gas else 'below the ocean'
        text = (
            f'Ice would form {place}: {layer.M_ice:.2e} kg, {layer.D_ice / 1e3:.1f} km thick, '
            f'from {layer.P_ice_top / 1e9:.3g} GPa and {layer.T_ice_top:.0f} K. PROTEUS only '
            'reports this ice: the interior, the outgassing and the heat flow do not see it.'
        )
        _warn_once(warned, 'ice', text)
