"""Ocean and high-pressure ice in the condensed water of a planet (``outgas.water_layer``).

AGNI condenses water at the surface and returns the mass per area as ``H2O_ocean``. A deep
ocean freezes at its base, because the melting temperature of the ices V, VI and VII rises
faster with pressure than the temperature of the water. After each atmosphere step this
module splits the condensed water into a liquid ocean and the ice below it, writes the
result to the helpfile and warns once when ice would form. It reports only: no other module
reads its columns.

Density and entropy come from the PALEOS water table (Attia et al. 2026, A&A 713, A225), a
regridded AQUA equation of state (Haldemann et al. 2020, A&A 643, A105):

- The melting line of the ices V, VI and VII is the boundary between the liquid and the solid
  nodes of the table. Ice III, where the table has 1 temperature for the edge, melts at the
  pressure of IAPWS R14-08.
- The sea surface is liquid below the critical temperature while the gas has at least the
  vapour pressure of water (IAPWS).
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
from scipy.ndimage import binary_dilation
from scipy.optimize import brentq

from proteus.utils.constants import element_mmw, gas_list

if TYPE_CHECKING:
    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)

WATER_TABLE = 'paleos_water_eos_table_pt.dat'
# Range of the table used here. The melting line ends at 38 GPa, and so does the split.
P_RANGE = (1.0e2, 4.0e10)  # [Pa]
T_RANGE = (240.0, 2500.0)  # [K]
P_DEEP = 1.0e7  # [Pa] above this, a liquid node followed by a solid one is on the line
# Nodes this near to a phase boundary hold a mean of 2 phases: (pressure, temperature) nodes.
MIXED = (6, 2)
BEYOND_LINE = 2.0  # the liquid goes on to this multiple of its last pure pressure
T_COLDEST = 100.0  # [K] lowest temperature of the PALEOS water table
T_CRITICAL, P_CRITICAL = 647.096, 22.064e6  # [K], [Pa] critical point of water
BOILS = 1.01  # water boils when its vapour pressure is above this multiple of the pressure

NOT_EVALUATED, NO_WATER, OCEAN, ICE_BELOW_OCEAN, ICE_UNDER_GAS = range(5)

H_IN_WATER = 2.0 * element_mmw['H'] / (2.0 * element_mmw['H'] + element_mmw['O'])


def vapour_pressure(T):
    """Vapour pressure [Pa] of liquid water at ``T`` [K], from 273.16 K to ``T_CRITICAL``.

    Wagner & Pruss (2002, J. Phys. Chem. Ref. Data 31, 387), Eq. 2.5 (p. 398), the IAPWS
    equation. The saturation curve of AGNI is the same to 1e-6.
    """
    x = 1.0 - np.asarray(T, float) / T_CRITICAL
    a = (-7.85951783, 1.84408259, -11.7866497, 22.6807411, -15.9618719, 1.80122502)
    series = sum(c * x**n for c, n in zip(a, (1.0, 1.5, 3.0, 3.5, 4.0, 7.5)))
    return P_CRITICAL * np.exp(T_CRITICAL / T * series)


def _ice_III_line():
    """Melting line [K, Pa] of ice III, 251.165 to 256.164 K: IAPWS R14-08(2011), Eq. 2."""
    T = np.linspace(251.165, 256.164, 11)
    return T, 208.566e6 * (1.0 - 0.299948 * (1.0 - (T / 251.165) ** 60))


@dataclass(frozen=True)
class WaterTable:
    """Liquid water, ice and the melting line of the PALEOS water table.

    Attributes
    ----------
    P, T : np.ndarray
        Pressure [Pa] and temperature [K] nodes, ascending. ``P`` ends below the last point of
        the melting line. ``T`` holds the lower end of ``T_RANGE`` and the nodes with liquid.
    rho_liquid, s_liquid : np.ndarray
        Density [kg m-3] and specific entropy [J kg-1 K-1] of the liquid, shape (P, T).
        Outside the pure liquid nodes both are extrapolated in pressure, and below the coldest
        of them in ln T.
    P_liquid : np.ndarray
        Largest pressure [Pa] at which each temperature node may be used as liquid.
    rho_ice : np.ndarray
        Density [kg m-3] of the warmest pure ice at each pressure node, or at the next higher
        node that has pure ice.
    line_T, line_P : np.ndarray
        Melting line, temperature [K] and pressure [Pa]: ice III from its equation, then the
        ices V, VI and VII from the nodes.
    cold_T : np.ndarray
        Temperature [K] below which water is ice at each pressure node: the edge of ice Ih, and
        the first ``line_T`` from the start of the melting line. At low pressure, where the ice
        of the table borders the vapour, it is the value of the first pressure node with both
        ice and liquid.
    """

    P: np.ndarray
    T: np.ndarray
    rho_liquid: np.ndarray
    s_liquid: np.ndarray
    P_liquid: np.ndarray
    rho_ice: np.ndarray
    line_T: np.ndarray
    line_P: np.ndarray
    cold_T: np.ndarray

    def melting_pressure(self, T):
        """Pressure [Pa] at which water at ``T`` [K] turns to ice: inf above the line. Below the
        line it is the start of the line, where every colder water is ice."""
        x, y = np.log(self.line_T), np.log(self.line_P)
        return np.exp(np.interp(np.log(T), x, y, right=np.inf))

    def melting_temperature(self, P):
        """Melting temperature [K] of the ice at ``P`` [Pa], 0 below the start of the line."""
        x, y = np.log(self.line_P), np.log(self.line_T)
        return np.exp(np.interp(np.log(P), x, y, left=-np.inf))

    def is_frozen(self, P: float, T: float) -> bool:
        """True when water at ``P`` [Pa] and ``T`` [K] is ice."""
        cold_T = np.interp(np.log(P), np.log(self.P), self.cold_T)
        return bool(P >= self.melting_pressure(T) or T < cold_T)

    def ice(self, P_top: float):
        """Pressure [Pa] and specific volume [m3 kg-1] of ice from ``P_top`` [Pa] down."""
        P = np.append(P_top, self.P[self.P > P_top])
        return P, 1.0 / np.interp(P, self.P, self.rho_ice)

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


def _grow(mask: np.ndarray) -> np.ndarray:
    """``mask`` with each True node spread over the ``MIXED`` nodes on each side of it."""
    return binary_dilation(mask, np.ones([2 * n + 1 for n in MIXED]))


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
    line_T, line_P = map(np.append, _ice_III_line(), _melting_line(P, T, liquid, solid))

    keep = P < line_P[-1]
    P, rho, s, phase, solid, liquid = (x[keep] for x in (P, rho, s, phase, solid, liquid))
    pure = liquid & ~_grow(~liquid)
    wet = np.flatnonzero(pure.sum(axis=0) > 1)
    last = P.size - 1 - np.argmax(pure[::-1, wet], axis=0)
    pure_ice = solid & ~_grow(~solid)
    warmest_ice, warmest_pure_ice = (
        T.size - 1 - np.argmax(ice[:, ::-1], axis=1) for ice in (solid, pure_ice)
    )
    icy = np.flatnonzero(pure_ice.any(axis=1))
    icy = icy[np.minimum(np.searchsorted(icy, np.arange(P.size)), icy.size - 1)]
    cold_T = np.where(P < line_P[0], 0.0, line_T[0])
    cold = np.flatnonzero((P < line_P[0]) & solid.any(axis=1) & liquid.any(axis=1))
    cold_T[cold] = np.sqrt(T[warmest_ice[cold]] * T[warmest_ice[cold] + 1])
    if cold.size:
        cold_T[: cold[0]] = cold_T[cold[0]]
    T_liquid = np.append(T_RANGE[0], T[wet])
    slope = np.log(T_liquid[0] / T_liquid[1]) / np.log(T_liquid[2] / T_liquid[1])

    def fill(column):
        """The liquid at each node of ``T_liquid``, the first one on the line of the next 2."""
        out = np.array([_extend(P, column[:, k], pure[:, k]) for k in wet]).T
        return np.column_stack([out[:, 0] + slope * (out[:, 1] - out[:, 0]), out])

    return WaterTable(
        P=P,
        T=T_liquid,
        rho_liquid=fill(rho),
        s_liquid=fill(s),
        P_liquid=np.maximum.accumulate(BEYOND_LINE * P[np.append(last[0], last)]),
        rho_ice=rho[icy, warmest_pure_ice[icy]],
        line_T=line_T,
        line_P=line_P,
        cold_T=cold_T,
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
    level returned. A load that stands twice is a phase change, and a shell that ends there has
    the volume of the upper phase. Exact where the volume is constant between levels.
    """
    n = int(np.searchsorted(load, base))
    x = np.append(load[:n], base)
    last = slice(max(n - 1, 0), n + 1)
    v = np.append(volume[:n], np.interp(base, load[last], volume[last]))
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
        return *table.ice(P_top), P_top, T_top
    P, T, rho = table.isentrope(P_top, T_top)
    excess = table.melting_temperature(P) - T
    cold = 1 + np.flatnonzero(excess[1:] >= 0.0)
    if not cold.size:
        return P, 1.0 / rho, np.inf, 0.0
    k = cold[0]
    w = np.clip(excess[k - 1] / (excess[k - 1] - excess[k]), 0.0, 1.0)
    P_ice = float(P[k - 1] * (P[k] / P[k - 1]) ** w)
    deep, volume = table.ice(P_ice)
    liquid = 1.0 / rho
    return (
        np.concatenate([P[:k], [P_ice], deep]),
        np.concatenate([liquid[:k], [np.interp(P_ice, P, liquid)], volume]),
        P_ice,
        float(table.melting_temperature(P_ice)),
    )


def _in_range(table: WaterTable, P_top: float, T_surf: float, P_sea: float) -> bool:
    """True when water at the sea surface is ice or liquid and inside the table.

    ``P_top`` [Pa] is the pressure in the table and ``P_sea`` [Pa] the one that keeps the water
    from boiling.
    """
    if T_surf < T_COLDEST or table.is_frozen(P_top, T_surf):
        return T_surf >= T_COLDEST
    return T_surf <= T_CRITICAL and bool(vapour_pressure(T_surf) <= BOILS * P_sea)


def split_water(
    table: WaterTable,
    mass: float,
    P_gas: float,
    T_surf: float,
    radius: float,
    gravity: float,
    P_column: float = 0.0,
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
    P_column : float
        Surface pressure of the atmosphere column [Pa]. The water boils when its vapour
        pressure is above ``P_column`` and above ``P_gas``.

    Returns
    -------
    WaterLayer or None
        The split, or None when the water goes deeper than the melting line of the table
        (38 GPa), when it boils or is supercritical at the sea surface, or below 100 K.

    Notes
    -----
    Water that is ice at (``P_gas``, ``T_surf``) counts as ice in full. Below 273 K this is an
    upper limit, because an ocean can lie under a lid of ice Ih. A gas of less than 100 Pa,
    the lowest pressure of the table, counts as 100 Pa.
    """
    if mass < 1.0:
        return WaterLayer(state=NO_WATER)
    P_top = max(P_gas, table.P[0])
    if not _in_range(table, P_top, T_surf, max(P_gas, P_column)):
        return None
    P, volume, P_ice, T_ice = _column(table, P_top, T_surf)
    load, load_ice = P - P_top, P_ice - P_top
    _, deepest, most = _shell(load, volume, load[-1], radius, gravity)
    if most[-1] < mass:
        return None
    # The mass per load is largest at the top of the deepest layer: 1e-12 of the mass or less.
    area = 4.0 * np.pi * (radius + deepest[-1]) ** 2
    base = brentq(
        lambda x: _shell(load, volume, x, radius, gravity)[2][-1] - mass,
        0.0,
        load[-1],
        xtol=1e-12 * mass * gravity / area,
        rtol=1e-14,
    )
    x, depth, above = _shell(load, volume, base, radius, gravity)
    P_base = P_top + base
    top = int(np.searchsorted(x, load_ice)) if base > load_ice else -1
    M_ice, D_ice = float(above[-1] - above[top]), float(depth[-1] - depth[top])
    if min(M_ice, D_ice) <= 0.0:  # no ice, or ice thinner than the rounding of the shell
        layer = WaterLayer(OCEAN, M_ocean=mass, D_ocean=float(depth[-1]), P_base=P_base)
    else:
        layer = WaterLayer(
            state=ICE_BELOW_OCEAN if top else ICE_UNDER_GAS,
            M_ocean=float(above[top]),
            M_ice=M_ice,
            D_ocean=float(depth[top]),
            D_ice=D_ice,
            P_ice_top=P_ice,
            T_ice_top=T_ice,
            P_base=P_base,
        )
    _assert_layer(layer, mass, P_top)
    return layer


def _assert_layer(layer: WaterLayer, mass: float, P_top: float) -> None:
    """Raise when a split loses mass, has a negative part or has its pressures out of order."""
    P_ice = layer.P_ice_top if layer.M_ice > 0.0 else P_top
    closed = abs(layer.M_ocean + layer.M_ice - mass) <= 1e-9 * mass
    parts = layer.M_ocean, layer.M_ice, layer.D_ocean, layer.D_ice
    if not (
        closed and P_top <= P_ice <= layer.P_base and all(0.0 <= x < np.inf for x in parts)
    ):
        raise RuntimeError(f'Inconsistent water layer for {mass:.6e} kg of water: {layer}')


def _condensed_water(hf_row: dict) -> tuple[float, float]:
    """Condensed water [kg] and the pressure of the gas above it [Pa] of a solved row.

    AGNI gives each condensate as mass per area on ``R_int`` [kg m-2]. It is at least 0 and at
    most the mass of the species outside the interior. ``P_surf`` [bar] is the weight of all
    volatiles, so the gas has this pressure less the weight of the condensates.
    """
    area = 4.0 * np.pi * hf_row['R_int'] ** 2
    load = {
        gas: max(0.0, min(hf_row[f'{gas}_ocean'], hf_row[f'{gas}_kg_atm'] / area))
        for gas in gas_list
    }
    P_gas = max(0.0, hf_row['P_surf'] * 1e5 - hf_row['gravity'] * sum(load.values()))
    return float(load['H2O'] * area), float(P_gas)


def _warn_once(warned: set, name: str, text: str) -> None:
    """Log ``text`` as a warning unless ``name`` is in ``warned`` already."""
    if name not in warned:
        warned.add(name)
        log.warning(text)


@lru_cache(maxsize=1)
def _installed_table(offline: bool) -> WaterTable:
    """The water table of the data folder, fetched first unless ``offline``.

    The first call takes about 5 s and later calls return its result. fwl-io hashes the whole
    file on each fetch, so the fetch is part of what is kept. Offline a table that is not the
    pinned release raises here, because the Zalmoxis reader would download it again.
    """
    from zalmoxis.eos.registry_guard import file_md5, verify_digest

    from proteus.data import EOS_PALEOS_H2O, dataset_dir, fetch_dataset_file

    if offline:
        path = str(dataset_dir(EOS_PALEOS_H2O) / WATER_TABLE)
        verify_digest(path, file_md5(path))
    else:
        path = str(fetch_dataset_file(EOS_PALEOS_H2O, WATER_TABLE))
    return read_water_table(path)


def _load_table(offline: bool, warned: set) -> WaterTable | None:
    """The installed water table, or None after 1 warning when it cannot be read.

    Any failure ends here: a report must not stop a run.
    """
    from proteus.data import EOS_PALEOS_H2O

    if 'table' in warned:
        return None
    try:
        return _installed_table(offline)
    except Exception as exc:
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
    without the water table, for water outside its range and for a row with a value that is
    not finite or not positive where it must be.
    """
    skipped = WaterLayer(state=NOT_EVALUATED), 0.0
    if config.outgas.water_layer == 'off' or config.atmos_clim.module != 'agni':
        return skipped
    positive = [hf_row[key] for key in ('T_surf', 'R_int', 'gravity')]
    masses = [hf_row[f'{gas}_{part}'] for gas in gas_list for part in ('ocean', 'kg_atm')]
    pressures = hf_row['P_surf'], hf_row['P_surf_clim']
    finite = np.all(np.isfinite([*positive, *pressures, *masses]))
    if not finite or min(positive) <= 0.0 or hf_row['P_surf'] < 0.0:
        return skipped
    mass, P_gas = _condensed_water(hf_row)
    if mass < 1.0:
        return WaterLayer(state=NO_WATER), P_gas
    table = _load_table(config.params.offline, warned)
    if table is None:
        return skipped
    layer = split_water(table, mass, P_gas, *positive, P_column=hf_row['P_surf_clim'] * 1e5)
    if layer is None and hf_row['atm_converged'] == 1.0:
        text = (
            'The condensed water is outside the range of the water table: deeper than 38 GPa, '
            'or at the sea surface above its boiling point, supercritical or colder than '
            '100 K. Its ocean and ice are not reported.'
        )
        _warn_once(warned, 'range', text)
    return skipped if layer is None else (layer, P_gas)


def report_water_layer(config: Config, hf_row: dict, warned: set) -> None:
    """Write the water columns of a solved atmosphere step and warn once when ice would form.

    Parameters
    ----------
    config : Config
        PROTEUS configuration; read for ``outgas.water_layer``, ``atmos_clim.module`` and
        ``params.offline``.
    hf_row : dict
        Current helpfile row. Read: the ``<gas>_ocean`` [kg m-2] and ``<gas>_kg_atm`` [kg] columns,
        ``P_surf`` and ``P_surf_clim`` [bar], ``T_surf`` [K], ``R_int`` [m], ``gravity``
        [m s-2] and ``atm_converged``. Written: the 9 columns below. They are 0 in a row that
        the report does not evaluate. A rejected atmosphere solve gets its columns but no
        warning of ice or of water outside the table.
    warned : set
        Names of the warnings that this run has logged; new names are added.

    Notes
    -----
    A split that fails does not stop the run: the columns are 0 and the first such row warns.
    """
    try:
        layer, P_gas = _split_row(config, hf_row, warned)
    except Exception as exc:
        layer, P_gas = WaterLayer(state=NOT_EVALUATED), 0.0
        text = f'The split into ocean and ice failed and is not reported ({exc!r}).'
        _warn_once(warned, 'split', text)
    hf_row['P_gas'] = P_gas * 1e-5  # [bar]
    hf_row['H_kg_ocean'] = layer.M_ocean * H_IN_WATER
    hf_row['O_kg_ocean'] = layer.M_ocean * (1.0 - H_IN_WATER)
    hf_row['H_kg_ice'] = layer.M_ice * H_IN_WATER
    hf_row['O_kg_ice'] = layer.M_ice * (1.0 - H_IN_WATER)
    hf_row['P_ice_top'] = layer.P_ice_top
    hf_row['T_ice_top'] = layer.T_ice_top
    hf_row['D_ice_layer'] = layer.D_ice
    hf_row['water_state'] = float(layer.state)
    if layer.M_ice > 0.0 and hf_row['atm_converged'] == 1.0:
        under_gas = layer.state == ICE_UNDER_GAS
        place = 'directly under the gas' if under_gas else 'below the ocean'
        text = (
            f'Ice would form {place}: {layer.M_ice:.2e} kg, {layer.D_ice / 1e3:.1f} km thick, '
            f'from {layer.P_ice_top / 1e9:.3g} GPa and {layer.T_ice_top:.0f} K. PROTEUS only '
            'reports this ice: the interior, the outgassing and the heat flow do not see it.'
        )
        _warn_once(warned, 'ice', text)
