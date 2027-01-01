"""Reservoir bookkeeping shared by the trapping schemes.

Both trapping schemes, the freezing front of :mod:`proteus.outgas.trapping`
and the per-node layer scheme of :mod:`proteus.outgas.layer_trapping`, move
trapped mass between the melt and the solid reservoirs through these
functions, and publish their diagnostics through :func:`record_step`, so the
chemistry, escape, desiccation and the closure check treat the two schemes
alike. The reservoir rules are those stated in :mod:`proteus.outgas.trapping`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from proteus.outgas.common import VOLATILE_ELEMENT_STOICH, element_masses_from_species
from proteus.outgas.compaction import BRANCH_GUARD, BRANCH_NONE
from proteus.outgas.melt_oxygen import oxygen_per_kg
from proteus.utils.constants import noble_gases, vol_element_list, vol_gas_list, vol_list
from proteus.utils.helper import eval_gas_mmw

if TYPE_CHECKING:
    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)

# Causes of the mush viscosity fallback already logged; each warns once per process.
_FALLBACK_LOGGED: set[str] = set()

# Dissolved species the step can bury: the volatiles and the noble gases.
TRAPPED_SPECIES = tuple(vol_list) + tuple(noble_gases)
# The N of N2 that the melt holds as nitride, a tracer that moves with N2: the O that trapped melt
# set free depends on it. No mass sum takes it, since the N2 columns hold it already.
NITRIDE = 'N_nitride'
_NITRIDE_COLUMNS = {'liquid': 'N_kg_nitride', 'trapped': 'N_kg_nitride_trapped'}
# Every trapped reservoir once: the species, the volatile elements and the nitride tracer.
TRAPPED_COLUMNS = (*TRAPPED_SPECIES, *vol_element_list, NITRIDE)


@dataclass
class TrappingStep:
    """What one trapping step moved, and the guards it tripped.

    Attributes
    ----------
    mode : str
        Value of ``outgas.trap_mode`` for the step.
    dm_rm : float
        Mantle mass crystallised over the step [kg]; negative when it remelted.
    f_tl : float
        Trapped melt fraction applied, a mass fraction in [0, 1].
    melt_mass : float
        Melt mass the dissolved volatiles were last partitioned into [kg].
    trapped_kg : dict
        Mass buried per species [kg]; negative on a remelting step.
    remelted : bool
        Whether the step released trapped mass to the melt.
    supply_capped : list
        Species whose burial was capped at the mass the melt held.
    branch : int
        Regime code, one of the ``BRANCH_*`` constants of
        :mod:`proteus.outgas.compaction`.
    tau_d, tau_s, t_res : float
        Percolation time at the top of the front, matrix deformation time and
        residence time of a parcel in the front [yr]; NaN when not computed.
    n_front : int
        Number of nodes the front spans; in ``layers``, the nodes of the
        thickest mush layer, which ``l_front``, ``tau_d`` and ``tau_s`` describe.
    l_front : float
        Front thickness [m].
    v_front : float
        Front speed [m s-1], from :func:`front_speed`.
    front_courant : float
        Front advance over the step, in front thicknesses [1].
    w_matrix_over_vf : float
        Matrix speed at the top of the front over the front speed [1]; NaN in
        ``layers``, which has no single front top.
    guard_reason : str
        Why the front could not be integrated; empty when it could.
    n_exited : int
        Mush nodes that reached the porosity floor over the step (``layers``).
    frac_bound : float
        Mass share of those nodes held at the no-drainage bound [1]; 0 when
        none reached the floor.
    n_substeps : int
        Drainage sub-steps the layer scheme took over the step.
    n_mush : float
        Mush nodes of the whole mesh (``layers``); 0 otherwise.
    phi_ocean : float
        Melt of the liquid nodes as a fraction of the mantle mass [1], the melt
        the chemistry dissolves into in ``layers``; 0 otherwise.
    returned : dict or None
        Mass of each species returned to the melt [kg], when the scheme counts
        its returns apart from its burials; ``None`` takes them from the net moves.
    """

    mode: str
    dm_rm: float
    f_tl: float
    melt_mass: float
    trapped_kg: dict[str, float] = field(default_factory=dict)
    remelted: bool = False
    supply_capped: list[str] = field(default_factory=list)
    branch: int = BRANCH_NONE
    tau_d: float = float('nan')
    tau_s: float = float('nan')
    t_res: float = float('nan')
    n_front: int = 0
    l_front: float = float('nan')
    v_front: float = float('nan')
    front_courant: float = float('nan')
    w_matrix_over_vf: float = float('nan')
    guard_reason: str = ''
    n_exited: int = 0
    frac_bound: float = 0.0
    n_substeps: int = 0
    n_mush: float = 0.0
    phi_ocean: float = 0.0
    returned: dict[str, float] | None = None

    @property
    def total_trapped(self) -> float:
        """Net mass buried this step, summed over species [kg].

        Negative on a remelting step, which releases trapped mass to the melt.
        """
        return float(sum(self.trapped_kg.values()))

    @property
    def returned_kg(self) -> dict[str, float]:
        """Mass of each species the step returned to the melt [kg].

        ``returned`` where the scheme counted its returns, as ``layers`` does for
        melt draining back to the ocean and for remelting nodes, whatever it
        buried in the same step; otherwise the species whose net move is negative.
        """
        if self.returned is not None:
            return {sp: kg for sp, kg in self.returned.items() if kg > 0.0}
        return {sp: -kg for sp, kg in self.trapped_kg.items() if kg < 0.0}


def melt_concentration(
    kg_liquid: float | np.ndarray, melt_mass: float | np.ndarray
) -> float | np.ndarray:
    """Species mass fraction in the melt [1]; zero wherever no melt remains.

    A fully crystallised mantle carries no melt to draw from, so the quotient is
    replaced by zero instead of dividing by zero.

    Parameters
    ----------
    kg_liquid : float or ndarray
        Mass of the species dissolved in the melt [kg]; negative values count as 0.
    melt_mass : float or ndarray
        Mass of the melt [kg].
    """
    kg = np.maximum(np.asarray(kg_liquid, dtype=float), 0.0)
    melt = np.asarray(melt_mass, dtype=float)
    c_z = np.zeros(np.shape(kg), dtype=float)
    np.divide(kg, melt, out=c_z, where=melt > 0.0)
    if np.ndim(kg_liquid) == 0:
        return float(c_z)
    return c_z


def critical_melt_fraction(config: Config) -> float:
    """Disaggregation melt fraction ``phi_c`` [1], the solver's rheological transition.

    The single definition of ``phi_c`` for the trapping step, so the top of the
    drainage front and the no-drainage bound cannot drift apart from each other
    or from the interior rheology.
    """
    return float(config.interior_energetics.rfront_loc)


def mush_viscosity(config: Config, solver_visc, n: int) -> np.ndarray:
    """Matrix viscosity the mush compacts with at each of ``n`` nodes [Pa s].

    The single definition for both trapping schemes. A positive
    ``outgas.trap_mush_log10visc`` sets every node. Otherwise each node takes
    ``solver_visc``, the viscosity the interior solver gives the node: the log-linear
    blend of the solid and melt viscosities over the rheological transition, so the
    matrix weakens with melt as the solver's own does and no separate melt weakening
    is applied. When the solver gives no such profile, or one that is mis-sized or
    not positive and finite, every node takes the solid viscosity
    ``interior_energetics.solid_log10visc``. It warns when the rheology is on or when
    the profile is present but unusable, once per cause, as the step repeats every
    iteration.

    Parameters
    ----------
    config : Config
        Model configuration.
    solver_visc : array_like or None
        Blended viscosity of the interior solver at each node [Pa s].
    n : int
        Number of nodes.
    """
    log10_set = float(config.outgas.trap_mush_log10visc)
    if log10_set > 0.0:
        return np.full(n, 10.0**log10_set)
    mu = None if solver_visc is None else np.asarray(solver_visc, dtype=float).ravel()
    if mu is not None and mu.size == n and np.all(np.isfinite(mu) & (mu > 0.0)):
        return mu.copy()
    solid = 10.0 ** float(config.interior_energetics.solid_log10visc)
    cause = 'absent' if mu is None else 'unusable'
    warns = mu is not None or config.interior_energetics.aragog.rheology.enabled
    if warns and cause not in _FALLBACK_LOGGED:
        _FALLBACK_LOGGED.add(cause)
        log.warning(
            'Trapping: no usable viscosity from the interior solver (%s for %d '
            'nodes); the mush compacts at interior_energetics.solid_log10visc, %.3g Pa s. '
            'Later steps that fall back for this reason are not logged.',
            'none' if mu is None else f'{mu.size} values',
            n,
            solid,
        )
    return np.full(n, solid)


def mixing_diffusivity(config: Config, eddy_diff, n_basic: int) -> np.ndarray | None:
    """Eddy diffusivity the layer scheme mixes the mush with [m2 s-1], or ``None``.

    ``None`` with ``outgas.trap_mixing`` off. Otherwise ``eddy_diff``, the interior
    solver's eddy diffusivity at each of the ``n_basic`` node boundaries. A missing,
    mis-sized, negative or non-finite profile turns the mixing off for the step, and
    warns once per cause, as the step repeats every iteration.
    """
    if not config.outgas.trap_mixing:
        return None
    kappa = None if eddy_diff is None else np.asarray(eddy_diff, dtype=float).ravel()
    if (
        kappa is not None
        and kappa.size == n_basic
        and np.all(np.isfinite(kappa) & (kappa >= 0))
    ):
        return kappa.copy()
    cause = 'mixing absent' if kappa is None else 'mixing unusable'
    if cause not in _FALLBACK_LOGGED:
        _FALLBACK_LOGGED.add(cause)
        log.warning(
            'Trapping: no usable eddy diffusivity from the interior solver (%s for %d '
            'node boundaries); the mush is not mixed. Later steps without it are not logged.',
            'none' if kappa is None else f'{kappa.size} values',
            n_basic,
        )
    return None


def partition_coefficients(config: Config) -> dict[str, float]:
    """Crystal/melt partition coefficient per species, from config.

    Water is the only species with appreciable lattice incorporation; the rest
    default to zero and are buried through the interstitial-melt term alone.

    Returns
    -------
    dict
        ``outgas.D_const_<species>`` [1] per trapped species; 0 for a species,
        such as a noble gas, that has no such field. The nitride takes the value of N2.
    """
    part = {s: float(getattr(config.outgas, f'D_const_{s}', 0.0)) for s in TRAPPED_SPECIES}
    return part | {NITRIDE: part['N2']}


def reservoir_key(name: str, reservoir: str) -> str:
    """Helpfile column [kg] of a species, an element or the nitride in one reservoir."""
    return _NITRIDE_COLUMNS[reservoir] if name == NITRIDE else f'{name}_kg_{reservoir}'


def trapped_kg(hf_row: dict, name: str) -> float:
    """Mass of one species, element or the nitride that trapping has buried [kg], else zero."""
    if name == NITRIDE:
        mass = float(hf_row.get('N_kg_nitride_trapped', 0.0))
    else:
        mass = float(hf_row.get(f'{name}_kg_trapped', 0.0))
    if not np.isfinite(mass) or mass <= 0.0:
        return 0.0
    return mass


def shift_reservoir(hf_row: dict, key: str, delta: float) -> None:
    """Add ``delta`` to one reservoir, floored at zero; a non-finite value is left alone."""
    value = float(hf_row.get(key, 0.0))
    if np.isfinite(value):
        hf_row[key] = max(0.0, value + delta)


def reservoir_sum(hf_row: dict, name: str, unit: str) -> float:
    """Atmosphere, melt, solid and sealed inventory of one species, in ``kg`` or ``mol``."""
    reservoirs = ('atm', 'liquid', 'solid', 'sealed')
    return sum(float(hf_row.get(f'{name}_{unit}_{r}', 0.0)) for r in reservoirs)


def set_species_totals(hf_row: dict) -> None:
    """Set the totals [kg, mol] of each volatile and noble gas to the sum of its reservoirs.

    Rock vapour keeps totals of 0, because its mass is in ``M_vaps``. The mass total of a
    noble gas is also its element total, which escape sets.
    """
    for s in vol_gas_list:
        hf_row[f'{s}_mol_total'] = reservoir_sum(hf_row, s, 'mol')
        if s not in noble_gases:
            hf_row[f'{s}_kg_total'] = reservoir_sum(hf_row, s, 'kg')


def species_carried(hf_row: dict, species: str) -> bool:
    """Whether every element of ``species`` has a positive whole-planet total.

    An element the run does not carry can still show trace melt mass from the
    chemistry solve; burying it would create mass its total never held.
    """
    species = 'N2' if species == NITRIDE else species
    elements = VOLATILE_ELEMENT_STOICH.get(species, {species: 1})
    return all(float(hf_row.get(f'{e}_kg_total', 0.0)) > 0.0 for e in elements)


def apply_to_reservoirs(hf_row: dict, moved: dict[str, float]) -> None:
    """Move mass between the melt and the solid, per species and per element.

    A positive mass is buried: it leaves ``_kg_liquid`` for ``_kg_solid``, and
    is added to ``_kg_trapped``, the share of ``_kg_solid`` that trapping owns
    and that the chemistry solve must leave alone. A negative mass is released
    by remelting and moves back the other way.
    """
    for species, mass in moved.items():
        if mass != 0.0:
            move_mass(hf_row, species, mass)
    # A noble gas is its own element and has been moved with the species.
    for element, mass in element_masses_from_species(moved).items():
        if element in vol_element_list and mass != 0.0:
            move_mass(hf_row, element, mass)


def move_mass(hf_row: dict, name: str, mass: float) -> None:
    """Take ``mass`` of one species or element out of the melt into the solid.

    A species or a noble gas also carries mole columns [mol]. Those of the melt
    and the solid follow the masses, so a step with no chemistry solve after it
    (a frozen or desiccated mantle) leaves them equal to ``kg / mmw``. The move
    leaves ``_mol_total`` as it is. The volatile elements carry no mole columns.
    """
    liq = float(hf_row.get(f'{name}_kg_liquid', 0.0))
    sol = float(hf_row.get(f'{name}_kg_solid', 0.0))
    hf_row[f'{name}_kg_liquid'] = max(0.0, liq - mass)
    hf_row[f'{name}_kg_solid'] = max(0.0, sol + mass)
    hf_row[f'{name}_kg_trapped'] = max(0.0, trapped_kg(hf_row, name) + mass)
    if f'{name}_mol_liquid' in hf_row:
        mmw = eval_gas_mmw(name)
        hf_row[f'{name}_mol_liquid'] = hf_row[f'{name}_kg_liquid'] / mmw
        hf_row[f'{name}_mol_solid'] = hf_row[f'{name}_kg_solid'] / mmw


def move_nitride(hf_row: dict, mass: float) -> None:
    """Take nitride N [kg] out of the melt into the solid, or back where ``mass`` is below 0.

    Its N2 has moved before it. A move is limited to what its source holds, and the solid keeps
    no more nitride than N2, so a full return leaves no round-off. The whole stays the same.
    """
    melt, solid = float(hf_row.get('N_kg_nitride', 0.0)), trapped_kg(hf_row, NITRIDE)
    kept = min(max(solid + min(float(mass), melt), 0.0), trapped_kg(hf_row, 'N2'))
    if kept != solid:
        hf_row['N_kg_nitride'] = max(melt + (solid - kept), 0.0)
        hf_row['N_kg_nitride_trapped'] = kept


def nitride_of_burial(hf_row: dict, step: TrappingStep) -> float:
    """Nitride N [kg] in the N2 a step buries out of the melt of the row, before it moves."""
    n2 = float(hf_row.get('N2_kg_liquid', 0.0))
    buried = step.trapped_kg.get('N2', 0.0)
    return float(hf_row.get('N_kg_nitride', 0.0)) * buried / n2 if n2 > 0.0 else 0.0


def set_trapped_oxygen(config: Config, hf_row: dict) -> None:
    """Give the trapped S and nitride N the O [kg] that they set free from the silicate.

    A move between melt and solid leaves the whole ``O_kg_from_silicate`` as it is.
    """
    if not float(hf_row.get('O_kg_from_silicate', 0.0)) > 0.0:
        return
    per_s, per_n = oxygen_per_kg(config)
    hf_row['O_kg_from_silicate_trapped'] = per_s * trapped_kg(hf_row, 'S2') + per_n * (
        trapped_kg(hf_row, NITRIDE)
    )


def record_step(hf_row: dict, step: TrappingStep) -> None:
    """Publish the step's diagnostics so a trajectory can be read back."""
    hf_row['trap_dM_RM'] = step.dm_rm
    hf_row['trap_F_tl'] = step.f_tl
    hf_row['trap_kg_step'] = step.total_trapped
    hf_row['trap_branch'] = float(step.branch)
    hf_row['trap_tau_D'] = step.tau_d
    hf_row['trap_tau_s'] = step.tau_s
    hf_row['trap_t_res'] = step.t_res
    hf_row['trap_n_front'] = float(step.n_front)
    hf_row['trap_L_front'] = step.l_front
    hf_row['trap_v_front'] = step.v_front
    hf_row['trap_front_courant'] = step.front_courant
    hf_row['trap_w_matrix_over_vf'] = step.w_matrix_over_vf
    hf_row['trap_n_exited'] = float(step.n_exited)
    hf_row['trap_frac_bound'] = step.frac_bound
    hf_row['trap_n_substeps'] = float(step.n_substeps)
    hf_row['trap_n_mush'] = float(step.n_mush)
    hf_row['trap_kg_returned'] = float(sum(step.returned_kg.values()))
    hf_row['trap_Phi_ocean'] = float(step.phi_ocean)
    hf_row['trap_kg_cumulative'] = (
        float(hf_row.get('trap_kg_cumulative', 0.0)) + step.total_trapped
    )
    if step.total_trapped != 0.0:
        log.info(
            '    %s = %.3e kg  (F_tl = %.4g, dM_RM = %.3e kg)',
            'trapped ' if step.total_trapped > 0.0 else 'released',
            abs(step.total_trapped),
            step.f_tl,
            step.dm_rm,
        )
    if step.branch == BRANCH_GUARD and step.mode != 'layers':
        # The guard's no-drainage limit can trap far more than the integral, so
        # each such front step reports its cause; the layer step reports its own.
        log.warning(
            'Trapping: the freezing front could not be integrated (%s). F_tl = %.3f '
            'is the no-drainage upper bound, the entry porosity capped at the '
            'critical melt fraction; %.3e kg was %s under it this step.',
            step.guard_reason or 'cause not recorded',
            step.f_tl,
            abs(step.total_trapped),
            'released' if step.total_trapped < 0.0 else 'buried',
        )


def front_speed(dm_rm: float, r_base: float, rho_solid_base: float, dt_s: float) -> float:
    """Advance speed of a freezing front from the mass crystallised [m s-1].

    ``|dM_RM| / (4 pi r_base^2 rho_s dt)``, the speed at which a front at
    ``r_base`` [m] with solid density ``rho_solid_base`` [kg m-3] sweeps the
    mass ``dm_rm`` [kg] in ``dt_s`` [s]. Zero when the area or the step is not
    positive or not finite.
    """
    area = 4.0 * np.pi * float(r_base) ** 2 * float(rho_solid_base)
    if not (np.isfinite(area) and area > 0.0 and dt_s > 0.0):
        return 0.0
    return abs(float(dm_rm)) / (area * float(dt_s))
