"""Check the migration from 2.0 to 3.4 against the 2.0 defaults and the live schema.

Account for each source field, classify fields absent from 2.0 and check
the values and units of the translated configurations.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

_TOOLS = Path(__file__).resolve().parents[2] / 'tools'
sys.path.insert(0, str(_TOOLS))

# The tool imports proteus.config; stub the heavy pipeline submodule so importing
# it never initialises the Julia-backed atmosphere code.
if 'proteus.proteus' not in sys.modules:
    _stub = types.ModuleType('proteus.proteus')
    _stub.Proteus = object
    sys.modules['proteus.proteus'] = _stub

import migrate_config_v2_to_v3 as mig  # noqa: E402


def _v3():
    defaults, none_ok = mig._v3_defaults()
    return defaults, none_ok


# Sub-block prefixes the tool drops when their module is not the active one.
# delivery.volatiles is deliberately NOT here: those fields are mapped to
# planet.gas_prs.*, not dropped, and are checked separately.
_DROP_PREFIXES = (
    'struct.zalmoxis.',
    'struct.mesh_',
    'struct.update_',
    'interior.spider.',
    'interior.aragog.',
    'interior.dummy.',
    'interior.boundary.',
    'atmos_clim.agni.',
    'atmos_clim.janus.',
    'atmos_clim.dummy.',
    'star.mors.',
    'star.dummy.',
    'escape.zephyrus.',
    'escape.dummy.',
    'escape.boreas.',
    'outgas.calliope.',
    'outgas.atmodeller.',
)

# These defaults preserve 2.0 behaviour. Each field absent from 2.0 must
# appear here or in OVERRIDES for test_new_field_classified to pass.
_REVIEWED_NEUTRAL = frozenset(
    {
        # Elastic moduli profile of the tides. The 3.0 default 'kervazo' sets the shear
        # and bulk moduli from the Kervazo et al. (2021) fits, as 2.0 always did.
        'interior_energetics.rheology_elastic_prf',
        # Crystal-melt mush rheology. Inert on a migrated config: only the 'nur'
        # elastic profile reads it, and the default profile is 'kervazo'.
        'interior_energetics.rheology.nur_critical_melt_volume_fraction',
        # Column fluid solver of Obliqua. Inert on a migrated config: only
        # orbit.obliqua.module_fluid = 'fluid1d-relax' reads them, a 3.x-only option.
        'orbit.obliqua.fluid.n_sub',
        'orbit.obliqua.fluid.visc_fluid',
        # Solid-phase volatile trapping. Inert on a migrated config:
        # trap_mode defaults to 'none', so the partition coefficients and
        # the front and mixing parameters are never read and behaviour is unchanged.
        'outgas.trap_phi_min',
        'outgas.trap_mush_log10visc',
        'outgas.trap_n_front_min',
        'outgas.trap_max_front_fraction',
        'outgas.trap_mixing',
        'outgas.trap_mode',
        'outgas.D_const_CH4',
        'outgas.D_const_CO',
        'outgas.D_const_CO2',
        'outgas.D_const_H2',
        'outgas.D_const_H2O',
        'outgas.D_const_H2S',
        'outgas.D_const_N2',
        'outgas.D_const_NH3',
        'outgas.D_const_O2',
        'outgas.D_const_S2',
        'outgas.D_const_SO2',
        # prevent_desaturation defaults to false: condensates re-equilibrate each
        # solve, as before the flag existed, so behaviour is unchanged.
        'outgas.prevent_desaturation',
        # The lid seal defaults to off; its parameters are read only when it is on.
        'outgas.lid_seal.chi_d',
        'outgas.lid_seal.crust_rate',
        'outgas.lid_seal.delta_close',
        'outgas.lid_seal.delta_open',
        'outgas.lid_seal.enabled',
        'outgas.lid_seal.phi_close',
        'outgas.lid_seal.phi_open',
        'outgas.lid_seal.phi_solid',
        'outgas.lid_seal.tau_leak',
        # Accretion defaults to inactive with zero impactor budgets, zero
        # loss fractions, and unread dummy/morrigan sub-blocks.
        'accretion.atmloss_frac',
        'accretion.atmloss_law',
        'accretion.atmloss_module',
        'accretion.dummy.eccentricity',
        'accretion.dummy.timeline_path',
        'accretion.dummy.impact_parameter',
        'accretion.dummy.mass_accreted',
        'accretion.dummy.num_impacts',
        'accretion.dummy.time_last',
        'accretion.dummy.timescale',
        'accretion.timeline.timeline_path',
        'accretion.impactor_volatiles',
        'accretion.impactor_C_ppmw',
        'accretion.impactor_H_ppmw',
        'accretion.impactor_N_ppmw',
        'accretion.impactor_O_ppmw',
        'accretion.impactor_S_ppmw',
        'accretion.morrigan.density',
        'accretion.morrigan.eccentricity_init',
        'accretion.morrigan.evolution_time',
        'accretion.morrigan.impact_angle',
        'accretion.morrigan.inner_cutoff',
        'accretion.morrigan.inner_edge',
        'accretion.morrigan.mass_equal',
        'accretion.morrigan.masses',
        'accretion.morrigan.num_planets',
        'accretion.morrigan.seed',
        'accretion.morrigan.selector',
        'accretion.morrigan.selector_value',
        'accretion.morrigan.spacing',
        'accretion.remelt',
        'accretion.time_offset',
        'atmos_clim.aerosols_enabled',
        'atmos_clim.agni.aerosol_r_eff',
        'atmos_clim.agni.aerosol_sigma_g',
        'atmos_clim.agni.grey_opacity_lw',
        'atmos_clim.agni.grey_opacity_sw',
        'atmos_clim.agni.hydrograv_constg',
        'atmos_clim.agni.hydrograv_hilldr',
        'atmos_clim.agni.hydrograv_maxdr',
        'atmos_clim.agni.hydrograv_mindr',
        'atmos_clim.agni.hydrograv_ming',
        'atmos_clim.agni.hydrograv_selfg',
        'atmos_clim.agni.hydrograv_steps',
        # The default loads every gas of the spectral file, as 2.0 did.
        'atmos_clim.agni.load_all_opacities',
        # Not neutral for the fluxes: a migrated config runs with the gas continuum on.
        'atmos_clim.continua',
        'atmos_clim.agni.spectral_file',
        'atmos_clim.agni.tau_obs',
        'atmos_clim.agni.wl_obs',
        'atmos_clim.dummy.fixed_flux',
        'atmos_clim.janus.cloud_alpha',
        # Chemistry coupled to the climate is off by default, so a migrated config runs the
        # chemistry as before; the other three act only with couple_agni.
        'atmos_chem.vulcan.agni_T_rtol',
        'atmos_chem.vulcan.agni_call_frq',
        'atmos_chem.vulcan.agni_max_calls',
        'atmos_chem.vulcan.couple_agni',
        # VULCAN options keep the values it ran with, except dttry and dt_min (100x smaller,
        # the adaptive step's start and floor); r_p acts only with use_condense.
        'atmos_chem.vulcan.atol',
        'atmos_chem.vulcan.conv_step',
        'atmos_chem.vulcan.dt_min',
        'atmos_chem.vulcan.dttry',
        'atmos_chem.vulcan.escape_bc',  # default false keeps the zero-flux top boundary
        'atmos_chem.vulcan.flux_atol',
        'atmos_chem.vulcan.mtol',
        'atmos_chem.vulcan.mtol_conv',
        'atmos_chem.vulcan.post_conden_rtol',
        'atmos_chem.vulcan.r_p',
        'atmos_chem.vulcan.rtol',
        'atmos_chem.vulcan.runtime',
        'atmos_chem.vulcan.st_factor',
        'atmos_chem.vulcan.use_condense',
        'atmos_chem.vulcan.use_settling',
        'atmos_chem.vulcan.use_vm_mol',
        'atmos_chem.vulcan.yconv_min',
        # Inert while escape.hill_clamp is pinned off for migrated configs.
        'escape.hill_clamp_frac',
        # ZEPHYRUS dispatcher settings: inert under the energy-limited scheme
        # that the escape.zephyrus.scheme override pins.
        'escape.zephyrus.P_photo',
        'escape.zephyrus.T_exo',
        'escape.zephyrus.T_anchor_decades',
        'escape.zephyrus.T_exo_mode',
        'escape.zephyrus.base_method',
        'escape.zephyrus.base_out_of_range',
        'escape.zephyrus.cool_atomic',
        'escape.zephyrus.cool_co2_band',
        'escape.zephyrus.cool_o_finestructure',
        'escape.zephyrus.cool_recombination',
        'escape.zephyrus.efficiency_mode',
        'escape.zephyrus.fractionate',
        'escape.zephyrus.gate',
        'escape.zephyrus.hydrostatic_levels_max',
        'escape.zephyrus.hydrostatic_levels_min',
        'escape.zephyrus.hydrostatic_rtol',
        'escape.zephyrus.kappa_photo',
        'escape.zephyrus.kn_crit',
        'escape.zephyrus.kn_hysteresis',
        'escape.zephyrus.kzz',
        'escape.zephyrus.lambda_crit',
        'escape.zephyrus.nozzle_temperature',
        'escape.zephyrus.photon_limit',
        'escape.zephyrus.recombination_limit',
        'escape.zephyrus.residual_mode',
        # The per-step escape cap and its step floor apply at their measured
        # defaults, so a migrated config needs no explicit value for either.
        'escape.step_dt_floor_frac',
        'escape.step_max_frac',
        'interior_energetics.adams_williamson_beta',
        'interior_energetics.adams_williamson_rhos',
        'interior_energetics.adiabatic_bulk_modulus',
        'interior_energetics.aragog.allow_resume_law_change',
        'interior_energetics.aragog.atol_temperature_equivalent',
        'interior_energetics.aragog.backend',
        'interior_energetics.aragog.core_bc',
        # A migrated config keeps core_bc and adiabat_mode at their defaults, so the
        # core budget is off and the adiabat keys leave the structure table unchanged.
        'interior_energetics.aragog.core_module.adiabat_exponent',
        'interior_energetics.aragog.core_module.adiabat_mode',
        'interior_energetics.aragog.core_module.adiabat_pressure_shift',
        'interior_energetics.aragog.core_module.alpha',
        'interior_energetics.aragog.core_module.alpha_c',
        'interior_energetics.aragog.core_module.c_light',
        'interior_energetics.aragog.core_module.c_p',
        'interior_energetics.aragog.core_module.depression',
        'interior_energetics.aragog.core_module.ds_fusion',
        'interior_energetics.aragog.core_module.f_ohm',
        'interior_energetics.aragog.core_module.flux_geometry',
        'interior_energetics.aragog.core_module.k_core',
        'interior_energetics.aragog.core_module.layer_base_fraction',
        'interior_energetics.aragog.core_module.layer_g_mix',
        'interior_energetics.aragog.core_module.layer_k_mix',
        'interior_energetics.aragog.core_module.light_element_fraction',
        'interior_energetics.aragog.core_module.melting_curve',
        'interior_energetics.aragog.core_module.q_radio',
        'interior_energetics.aragog.core_module.ra_crit_cmb',
        'interior_energetics.aragog.core_module.stratification',
        'interior_energetics.aragog.core_module.t_m0',
        'interior_energetics.aragog.core_module.t_m1',
        'interior_energetics.aragog.core_module.t_m2',
        'interior_energetics.aragog.entropy_step_cap',
        # Off by default, so a migrated config runs without the lid.
        'interior_energetics.aragog.lid_mush_base',
        # None derives the lid onset thickness from the skin; read only with the lid on.
        'interior_energetics.aragog.lid_delta_on',
        'interior_energetics.aragog.phase_boundary_entropy_margin',
        'interior_energetics.aragog.phase_boundary_cap',
        'interior_energetics.aragog.phase_smoothing',
        'interior_energetics.aragog.phi_step_cap',
        'interior_energetics.aragog.scalar_gravity_override',
        'interior_energetics.aragog.separation_buoyancy',
        'interior_energetics.aragog.rheology.enabled',
        # Read only with the rheology on, which a migrated config keeps off.
        'interior_energetics.aragog.rheology.mlt_bottom_slope',
        'interior_energetics.aragog.separation_viscosity',
        'interior_energetics.aragog.solver_method',
        'interior_energetics.aragog.temperature_step_cap',
        'interior_energetics.aragog.tolerance_struct',
        'interior_energetics.aragog.top_cell_dt_limit',
        'interior_energetics.aragog.top_cell_dt_rel_dT',
        'interior_energetics.aragog.top_cell_dt_rel_dT_solid',
        'interior_energetics.boundary.T_liquidus',
        'interior_energetics.boundary.T_solidus',
        'interior_energetics.boundary.activation_energy',
        'interior_energetics.boundary.atm_heat_capacity',
        'interior_energetics.boundary.atm_heat_capacity_const',
        'interior_energetics.boundary.core_bulk',
        'interior_energetics.boundary.core_density',
        'interior_energetics.boundary.core_shear',
        'interior_energetics.boundary.creep_parameter',
        'interior_energetics.boundary.critical_rayleigh_number',
        'interior_energetics.boundary.dynamic_viscosity',
        'interior_energetics.boundary.include_core_heat_capacity',
        'interior_energetics.boundary.logging',
        'interior_energetics.boundary.melt_model',
        'interior_energetics.boundary.nusselt_exponent',
        'interior_energetics.boundary.sensible_heat',
        'interior_energetics.boundary.silicate_density',
        'interior_energetics.boundary.silicate_heat_capacity',
        'interior_energetics.boundary.thermal_conductivity',
        'interior_energetics.boundary.thermal_diffusivity',
        'interior_energetics.boundary.thermal_expansivity',
        'interior_energetics.boundary.tidal_viscosity',
        'interior_energetics.boundary.viscosity_activation_temp',
        'interior_energetics.boundary.viscosity_model',
        'interior_energetics.boundary.viscosity_phi',
        'interior_energetics.boundary.viscosity_prefactor',
        'interior_energetics.const_Cp',
        'interior_energetics.const_S_ref',
        'interior_energetics.const_T_ref',
        'interior_energetics.const_alpha',
        'interior_energetics.const_cond',
        'interior_energetics.const_log10visc',
        'interior_energetics.const_properties',
        'interior_energetics.const_rho',
        'interior_energetics.core_tfac_avg',
        # Deprecated and ignored; the dummy interior derives its density.
        'interior_energetics.dummy.mantle_rho',
        'interior_energetics.eddy_diffusivity_chemical',
        'interior_energetics.eddy_diffusivity_thermal',
        'interior_energetics.latent_heat_of_fusion',
        'interior_energetics.melt_cond',
        'interior_energetics.melt_log10visc',
        'interior_energetics.num_tolerance',
        'interior_energetics.param_utbl',
        'interior_energetics.param_utbl_const',
        'interior_energetics.phase_transition_width',
        'interior_energetics.radio_Al',
        'interior_energetics.radio_Al26_abund',
        'interior_energetics.radio_Fe',
        'interior_energetics.radio_Fe60_abund',
        'interior_energetics.radio_K40_abund',
        'interior_energetics.radio_Th232_abund',
        'interior_energetics.radio_U235_abund',
        'interior_energetics.radio_U238_abund',
        'interior_energetics.solid_cond',
        'interior_energetics.solid_log10visc',
        'interior_energetics.spider.log_output',
        'interior_energetics.spider.tolerance_rel',
        'interior_energetics.spider.tolerance_struct',
        'interior_energetics.surface_bc_mode',
        'interior_energetics.write_flux_diagnostics',
        'interior_struct.zalmoxis.dry_mantle',
        'interior_struct.zalmoxis.equilibrate_init',
        'interior_struct.zalmoxis.equilibrate_max_iter',
        'interior_struct.zalmoxis.equilibrate_tol',
        'interior_struct.zalmoxis.global_miscibility',
        'interior_struct.zalmoxis.lookup_nP',
        'interior_struct.zalmoxis.lookup_nS',
        'interior_struct.zalmoxis.lowt_extension',
        'interior_struct.zalmoxis.miscibility_max_iter',
        'interior_struct.zalmoxis.miscibility_tol',
        'interior_struct.zalmoxis.mushy_zone_factor',
        'interior_struct.zalmoxis.newton_absolute_tolerance',
        'interior_struct.zalmoxis.newton_max_iter',
        'interior_struct.zalmoxis.newton_relative_tolerance',
        'interior_struct.zalmoxis.newton_tol',
        'interior_struct.zalmoxis.outer_solver',
        'interior_struct.zalmoxis.update_dw_comp_abs',
        'interior_struct.zalmoxis.update_stale_ceiling',
        'interior_struct.zalmoxis.use_anderson',
        'interior_struct.zalmoxis.use_jax',
        'observe.clip_vmr',
        'observe.module',
        'observe.remove_one_gas',
        'observe.petitRADTRANS.include_cia',
        'observe.petitRADTRANS.include_rayleigh',
        'observe.petitRADTRANS.line_opacity_mode',
        'observe.petitRADTRANS.silent',
        'observe.reference_pressure',
        'observe.source',
        'observe.spectrum_type',
        # orbit.evolve/orbit.satellite (2.0 bools) are handled dynamically by
        # _handle_orbit_dispatch, not a static OVERRIDES pin, so their 3.0
        # destinations land here rather than in mig.OVERRIDES.
        'orbit.star_planet_model',
        'orbit.planet_satellite_model',
        'orbit.perturber',
        'orbit.satellite.include_satellite',
        'orbit.satellite.mass_sat',
        'orbit.satellite.radius_sat',
        'orbit.satellite.semimajoraxis_sat',
        'orbit.satellite.eccentricity_sat',
        'orbit.satellite.evection_angle',
        'orbit.satellite.c_factor_sat',
        'orbit.satellite.axial_period_sat',
        'orbit.satellite.love_number_sat',
        # The prescribed migration track (orbit.parameterized.*) is new in
        # 3.0 and defaults to migration = "none" with no endpoints set, so a
        # migrated config keeps a fixed orbit until the user opts in.
        'orbit.parameterized.migration',
        'orbit.parameterized.sma_final',
        'orbit.parameterized.time_migration',
        'orbit.parameterized.tau_migration',
        # Obliqua (orbit.obliqua.*) has no 2.0 analogue at all; every field
        # is new and stays at its 3.0 default for a migrated config.
        'orbit.obliqua.store_3D',
        'orbit.obliqua.enforce_ec',
        'orbit.obliqua.optimize_scales',
        'orbit.obliqua.solid_shell',
        'orbit.obliqua.cap_LN',
        'orbit.obliqua.min_frac',
        'orbit.obliqua.visc_lus',
        'orbit.obliqua.visc_sus',
        'orbit.obliqua.n',
        'orbit.obliqua.m',
        'orbit.obliqua.k_min',
        'orbit.obliqua.k_max',
        'orbit.obliqua.evection_padding_factor',
        'orbit.obliqua.material_mu',
        'orbit.obliqua.material_k',
        'orbit.obliqua.alpha',
        'orbit.obliqua.verbosity',
        'orbit.obliqua.module_solid',
        'orbit.obliqua.module_mushy',
        'orbit.obliqua.module_fluid',
        'orbit.obliqua.solid.ncalc',
        'orbit.obliqua.solid.dr_min',
        'orbit.obliqua.solid.dr_max',
        'orbit.obliqua.solid.core',
        'orbit.obliqua.solid.core_props',
        'orbit.obliqua.solid.inertial_terms',
        'orbit.obliqua.solid.porosity_thresh',
        'orbit.obliqua.mushy.b_width',
        'orbit.obliqua.mushy.t_width',
        'orbit.obliqua.fluid.sigma_R',
        'orbit.obliqua.fluid.sigma_R_factor',
        'orbit.obliqua.fluid.sigma_R_prf',
        'orbit.obliqua.fluid.H_R',
        'orbit.obliqua.fluid.efficiency',
        # orbit.solver.* has no 2.0 analogue: the adaptive-substep
        # controller and its shared solve_ivp tolerances did not exist as
        # config in 2.0 at all.
        'orbit.solver.method',
        'orbit.solver.rtol',
        'orbit.solver.atol',
        'orbit.solver.dt0_yr',
        'orbit.solver.dt_max_yr',
        'orbit.solver.growth',
        'orbit.solver.shrink',
        'orbit.solver.max_rel_da',
        'orbit.solver.max_rel_de',
        'orbit.solver.max_rel_dOmega',
        'orbit.solver.de_floor',
        'orbit.solver.max_substeps',
        'orbit.solver.resonance_margin_enter',
        'orbit.solver.resonance_margin_exit',
        'orbit.solver.resonance_margin_approach',
        'orbit.solver.fine_csv_target_rel_dt',
        # params.stop.satellite has no 2.0 analogue; stays at its 3.0
        # default (disabled) for a migrated config.
        'params.stop.satellite.enabled',
        'params.stop.satellite.sma_max',
        'params.stop.disint_sat.enabled',
        'params.stop.disint_sat.roche_enabled',
        'params.stop.disint_sat.offset_roche',
        'params.stop.disint_sat.spin_enabled',
        'params.stop.disint_sat.offset_spin',
        'outgas.atmodeller.eos_Ar',
        'outgas.atmodeller.eos_CH4',
        'outgas.atmodeller.eos_CO',
        'outgas.atmodeller.eos_CO2',
        'outgas.atmodeller.eos_H2',
        'outgas.atmodeller.eos_H2O',
        'outgas.atmodeller.eos_H2S',
        'outgas.atmodeller.eos_He',
        'outgas.atmodeller.eos_Kr',
        'outgas.atmodeller.eos_N2',
        'outgas.atmodeller.eos_NH3',
        'outgas.atmodeller.eos_Ne',
        'outgas.atmodeller.eos_O2',
        'outgas.atmodeller.eos_S2',
        'outgas.atmodeller.eos_SO2',
        'outgas.atmodeller.eos_Xe',
        'outgas.atmodeller.include_condensates',
        'outgas.atmodeller.solubility_CH4',
        'outgas.atmodeller.solubility_CO',
        'outgas.atmodeller.solubility_CO2',
        'outgas.atmodeller.solubility_H2',
        'outgas.atmodeller.solubility_H2O',
        'outgas.atmodeller.solubility_N2',
        'outgas.atmodeller.solubility_S2',
        'outgas.atmodeller.solver_max_steps',
        'outgas.atmodeller.solver_mode',
        'outgas.atmodeller.solver_multistart',
        'outgas.calliope.include_Ar',
        'outgas.calliope.include_He',
        'outgas.calliope.include_Kr',
        'outgas.calliope.include_Ne',
        'outgas.calliope.include_Xe',
        'outgas.calliope.nguess',
        'outgas.calliope.nsolve',
        'outgas.calliope.p_guess_max',
        'outgas.h2_binodal',
        'outgas.lavatmos.P_melt',
        'outgas.lavatmos.T_min',
        'outgas.lavatmos.fO2_buffer_model',
        'outgas.lavatmos.melt_comp_name',
        'outgas.lavatmos.xatol',
        'outgas.vapourise',
        'params.dt.hysteresis_iters',
        'params.dt.hysteresis_sfinc',
        # The giant-impact landing-step cap defaults to 0 (disabled), and a
        # migrated config schedules no impacts, so it never engages.
        'params.dt.impact_maximum',
        'params.dt.max_growth_factor',
        'params.dt.mushy_maximum',
        'params.dt.mushy_upper',
        'params.dt.evection_maximum',
        'params.dt.evection_target_rel_de',
        'params.dt.evection_de_floor',
        'params.dt.evection_rate_window',
        'params.dt.evection_growth_factor',
        'params.dt.evection_cooldown_iters',
        'params.dt.scale_decr',
        # The unconverged-atmosphere criterion applies at its measured
        # default, so a migrated config needs no explicit value for it.
        'params.stop.stall.enabled',
        'params.stop.stall.maximum',
        'params.dt.scale_incr',
        'params.dt.window',
        'params.out.dt_write_rel',
        'params.stop.solid.freeze_volatiles',
        'planet.delta_T_super',
        # Default 0.1 is the value previously hard-coded in the redox
        # tracker, so a migrated 2.0 config keeps its existing behaviour.
        'planet.interior_chem.ferric_fraction_initial',
        # Read only under from_mantle_redox, which no 2.0 config can select,
        # and its default True is the tracker's previous unconditional step.
        'planet.interior_chem.metal_saturation',
        # Read only under from_mantle_redox, which no 2.0 config can select.
        'planet.interior_chem.partition_coefficients',
        # Read only under from_mantle_redox, which no 2.0 config can select.
        'planet.interior_chem.redox_dV_eos',
        # Read only under from_mantle_redox, which no 2.0 config can select.
        'planet.interior_chem.fO2_pressure_term',
        # Read only under from_mantle_redox, which no 2.0 config can select.
        'planet.interior_chem.metal_saturation_cell',
        # Read only under from_mantle_redox, which no 2.0 config can select.
        'planet.interior_chem.metal_saturation_relaxation',
        # Read only under from_mantle_redox, which no 2.0 config can select.
        'planet.interior_chem.feo_volume',
        # Acts only when a_fe_max_mantle > 0, i.e. under from_mantle_redox,
        # which no 2.0 config can select; a migrated config is unaffected.
        'params.dt.afe_max_rel_change',
        'planet.f_accretion',
        'planet.f_differentiation',
        'planet.tcenter_init',
        'planet.tcmb_init',
        'planet.volatile_reservoir',
        # Telescope noise defaults to 'none', so the PandExo parameters are never read;
        # stellar_spectrum 'none' has no setting that differs from leaving it unset.
        'observe.noise',
        'observe.pandexo.baseline',
        'observe.pandexo.instruments',
        'observe.pandexo.n_occultations',
        'observe.pandexo.noise_floor',
        'observe.pandexo.ref_wave',
        'observe.pandexo.sat_level',
        'observe.pandexo.seed',
        'observe.pandexo.star_mag',
        'observe.stellar_spectrum',
    }
)


def _unhandled_v2_fields(paths):
    """2.0 field paths with no copy, rename, handler, removal, or drop rule."""
    v3_defaults, _ = _v3()
    interior_targets = set()
    for d in mig.INTERIOR_RENAMES.values():
        interior_targets |= set(d)
    atmos_shared_src = {
        f'atmos_clim.{m}.{f}' for m in ('agni', 'janus') for f in mig._ATMOS_SHARED
    }
    unhandled = []
    for path in paths:
        if path == 'version':
            continue
        if path in v3_defaults:  # identical path, copied
            continue
        if path in mig.RENAMES or path in interior_targets:
            continue
        if path in mig._ELEMENT_FIELDS or path in mig._IC_FIELDS or path in mig._ORBIT_FIELDS:
            continue
        if path in atmos_shared_src:
            continue
        if path.startswith('delivery.volatiles.'):  # mapped to planet.gas_prs.*
            continue
        if path in mig.REMOVED:
            continue
        if path == 'observe.synthesis' or path == mig._CHEM_WHEN:
            continue
        if path.startswith(_DROP_PREFIXES) or path == 'struct.zalmoxis':
            continue
        unhandled.append(path)
    return unhandled


def test_the_migrated_config_check_refuses_a_string_for_a_bool_field():
    """The schema check of a migrated config refuses ``"false"`` for a bool field,
    naming it, instead of reading it as true; minimal.toml as written passes."""
    from proteus.config import _error_lines, read_config

    nested = read_config(Path(__file__).resolve().parents[2] / 'input' / 'minimal.toml')
    mig._validate(nested)
    nested.setdefault('params', {}).setdefault('out', {})['remove_sf'] = 'false'
    with pytest.raises(Exception) as err:
        mig._validate(nested)
    assert "params.out.remove_sf: must be true or false, got 'false'" in _error_lines(err.value)


def test_map_completeness():
    """Every 2.0 field has a destination, a handler, a removal, or a drop rule."""
    v2 = mig._load_v2_defaults()
    # The 2.0 snapshot is the input the scan is meant to cover; an empty or
    # truncated one would make the check below vacuously true.
    assert len(v2) > 100, f'2.0 defaults snapshot looks truncated: {len(v2)} fields'
    assert _unhandled_v2_fields(v2) == []

    # A 2.0 field matching none of the rules is reported, so the empty result
    # above is the map covering the snapshot rather than a scan that accepts
    # anything. 'struct.ghost_field' sits under a real 2.0 section but is not a
    # drop prefix, so only the field itself may be flagged.
    probe = list(v2) + ['struct.ghost_field']
    assert _unhandled_v2_fields(probe) == ['struct.ghost_field']


def _compute_pm(v3_defaults):
    """3.x-only field paths (not reachable from any 2.0 field)."""
    v2 = mig._load_v2_defaults()
    interior_all = {}
    for d in mig.INTERIOR_RENAMES.values():
        interior_all.update(d)
    landed = set()
    for path in v2:
        if path in mig.RENAMES:
            landed.add(mig.RENAMES[path])
        elif path in interior_all:
            landed.add(interior_all[path])
        elif path in v3_defaults:
            landed.add(path)
    landed |= {
        p
        for p in v3_defaults
        if p.startswith(
            (
                'planet.elements.',
                'planet.gas_prs.',
                'planet.ini_',
                'atmos_clim.spectral',
                'atmos_clim.num_levels',
                'atmos_clim.p_',
                'atmos_clim.overlap_method',
            )
        )
    }
    landed |= {
        'planet.temperature_mode',
        'planet.tsurf_init',
        'planet.mass_tot',
        'planet.volatile_mode',
        'planet.R_int_override',
        'interior_struct.core_frac_mode',
        'atmos_chem.mode',
        'atmos_chem.times',
        'config_version',
    }
    return set(v3_defaults) - landed


def test_new_field_classified():
    """Every 3.x-only field is an override or in the reviewed-neutral allowlist.

    Exact set equality (both directions): a new 3.4 schema field lands in neither
    set and fails here, and a removed field leaves a stale allowlist entry that
    also fails, so the classification cannot silently drift.
    """
    v3_defaults, _ = _v3()
    pm = _compute_pm(v3_defaults)
    overridden = set(mig.OVERRIDES)
    assert (pm - overridden) == _REVIEWED_NEUTRAL, (
        '3.x-only fields changed; classify the difference as override or neutral. '
        f'new (unclassified): {sorted((pm - overridden) - _REVIEWED_NEUTRAL)}; '
        f'stale allowlist entries: {sorted(_REVIEWED_NEUTRAL - (pm - overridden))}'
    )
    # The known behaviour-changing new fields are pinned, not neutral.
    assert 'interior_energetics.kappah_floor' in overridden
    assert 'params.dt.maximum_rel' in overridden
    assert 'interior_energetics.tmagma_tides_step' in overridden


def test_kappah_floor_and_maximum_rel_overrides():
    """kappah_floor pins 0.0 (no floor) and maximum_rel pins 0.0 (strict dt cap)."""
    assert mig.OVERRIDES['interior_energetics.kappah_floor'] == 0.0
    assert mig.OVERRIDES['params.dt.maximum_rel'] == 0.0


def test_hill_clamp_override_reproduces_unclipped_2_0_escape():
    """2.0 sized escape from the unmodified XUV radius; the 3.4 default clips
    it to the Hill radius. The override pins the clip off, so a migrated
    config keeps its 2.0 escape rates rather than silently gaining the bound.
    """
    assert mig.OVERRIDES['escape.hill_clamp'] is False
    # The live 3.0 default under the pinned energy-limited scheme is the
    # opposite; that difference is what the pin exists to bridge.
    from proteus.config._escape import Escape, Zephyrus

    assert (
        Escape(module='zephyrus', zephyrus=Zephyrus(scheme='el')).effective_hill_clamp is True
    )


def test_scheme_override_reproduces_energy_limited_2_0_escape():
    """2.0 computed energy-limited escape only; the 3.4 default is the dispatcher.

    The override pins the energy-limited scheme, under which the reservoir and
    the tidal factor resolve to the 2.0 defaults, so a migrated config keeps
    its 2.0 escape rates.
    """
    from proteus.config._escape import Escape, Zephyrus

    assert mig.OVERRIDES['escape.zephyrus.scheme'] == 'el'
    assert Escape(module='zephyrus').uses_dispatcher is True
    pinned = Escape(module='zephyrus', zephyrus=Zephyrus(scheme='el'))
    assert pinned.uses_dispatcher is False
    assert (pinned.effective_reservoir, pinned.zephyrus.effective_tidal) == ('outgas', False)


def test_bol_scale_window_override_reproduces_unwindowed_2_0_scaling():
    """2.0 had no time-gating on bol_scale: a non-unity factor applied for
    the whole run. The live 3.4 default (bol_scale_start=None) disables
    scaling outright regardless of bol_scale, so a naive migration would
    silently turn off any bol_scale a 2.0 config had set. The override
    must pin an always-open window: start at t=0 and a duration far
    longer than any plausible run.
    """
    assert mig.OVERRIDES['star.bol_scale_start'] == pytest.approx(0.0)
    # Discrimination: the duration must be large enough that no
    # realistic stellar age (even the ~13.8 Gyr age of the universe)
    # falls outside the window; a duration comparable to a typical run
    # length (e.g. 1-10 Gyr) would silently reintroduce a cutoff 2.0
    # never had.
    assert mig.OVERRIDES['star.bol_scale_duration'] > 20.0

    v3_defaults, _ = _v3()
    # The pin is doing the work: the live 3.0 schema default disables
    # scaling entirely, so letting the field default (rather than pinning
    # it) would silently change a migrated run's stellar flux.
    assert v3_defaults['star.bol_scale_start'] is None


def test_tmagma_tides_step_override_reproduces_hardcoded_2_0_cap():
    """2.0 hardcoded a 4.0 K poststep-change cap whenever tidal heating was
    active (not user-configurable). The live 3.4 default of 10.0 K would
    relax that cap for a migrated tidal-heating run, so the override must
    pin the field to the stricter 2.0 value rather than let it default.
    """
    assert mig.OVERRIDES['interior_energetics.tmagma_tides_step'] == pytest.approx(4.0)
    # Discrimination: the pin must be strictly tighter than the live 3.0
    # default; a regression that pinned the 3.0 default value itself (a
    # no-op override) would still satisfy an unconstrained equality check
    # but relax the tidal-heating dT cap for migrated 2.0 runs.
    v3_defaults, _ = _v3()
    assert v3_defaults['interior_energetics.tmagma_tides_step'] == pytest.approx(10.0)
    assert (
        mig.OVERRIDES['interior_energetics.tmagma_tides_step']
        < v3_defaults['interior_energetics.tmagma_tides_step']
    )


def _translate(v2_dict):
    nested, report = mig.translate(v2_dict)
    return mig._flatten(nested), report


def _minimal_spider_v2():
    """A minimal but complete 2.0 SPIDER config (required fields set)."""
    return {
        'version': '2.0',
        'star': {
            'module': 'mors',
            'mass': 1.0,
            'age_ini': 0.1,
            'mors': {
                'tracks': 'spada',
                'age_now': 4.5,
                'rot_pcntle': 50.0,
                'spectrum_source': 'phoenix',
            },
        },
        'orbit': {
            'module': 'none',
            'semimajoraxis': 1.0,
            'eccentricity': 0.0,
            'zenith_angle': 48.19,
            's0_factor': 0.375,
            'instellation_method': 'sma',
        },
        'struct': {
            'module': 'self',
            'corefrac': 0.55,
            'mass_tot': 1.0,
            'core_density': 10738.33,
            'core_heatcap': 880.0,
        },
        'atmos_clim': {
            'module': 'agni',
            'surf_state': 'skin',
            'agni': {
                'spectral_group': 'Honeyside',
                'spectral_bands': '48',
                'num_levels': 40,
                'p_top': 1e-5,
            },
        },
        'escape': {'module': 'none'},
        'interior': {
            'module': 'spider',
            'melting_dir': 'Monteux-600',
            'eos_dir': 'WolfBower2018_MgSiO3',
            'F_initial': 1000.0,
            'tidal_heat': False,
            # Distinct tolerances so a tolerance/tolerance_rel -> atol/rtol swap
            # is detectable (they differ by orders of magnitude).
            'spider': {
                'ini_entropy': 3300.0,
                'ini_dsdr': -4.698e-6,
                'num_levels': 190,
                'mixing_length': 2,
                'tolerance': 2e-9,
                'tolerance_rel': 7e-11,
            },
        },
        'outgas': {
            'module': 'calliope',
            'fO2_shift_IW': 2.0,
            'calliope': {'T_floor': 700.0, 'rtol': 1e-4, 'xtol': 1e-6},
        },
        'delivery': {
            'module': 'none',
            'initial': 'elements',
            'elements': {'H_ppmw': 109.0, 'CH_ratio': 1.0, 'NH_ratio': 0.5, 'SH_ratio': 2.0},
        },
        'observe': {'synthesis': 'none'},
        'atmos_chem': {'module': 'none'},
    }


def test_spider_interior_split_and_renames():
    """The interior splits cleanly and the SPIDER renames map correctly."""
    flat, _ = _translate(_minimal_spider_v2())
    assert flat['planet.fO2_source'] == 'user_constant'
    assert flat['config_version'] == '3.4'
    assert flat['interior_struct.module'] == 'spider'
    assert flat['interior_struct.core_frac_mode'] == 'radius'
    assert flat['interior_struct.core_frac'] == pytest.approx(0.55)
    assert flat['interior_struct.melting_dir'] == 'Monteux-600'
    assert flat['interior_energetics.module'] == 'spider'
    assert flat['interior_energetics.num_levels'] == 190
    assert flat['interior_energetics.mixing_length'] == 'constant'  # 2 -> "constant"
    assert flat['interior_energetics.flux_guess'] == pytest.approx(1000.0)


@pytest.mark.parametrize('module', ['agni', 'janus'])
@pytest.mark.parametrize(
    'stated',
    [
        {},
        {'spectral_group': 'Dayspring'},
        {'spectral_bands': '16'},
        {'spectral_group': 'Dayspring', 'spectral_bands': '16'},
        {'spectral_group': 'none', 'spectral_bands': 'none'},
    ],
)
def test_an_unset_spectral_key_of_a_2_0_file_takes_the_old_file(module, stated):
    """Each spectral key that a 2.0 file leaves unset or as "none" becomes Honeyside or 48, the
    pins of a 3.1 file, and a stated one is kept. Nothing is written for the continuum, which is then on."""
    v2 = _minimal_spider_v2()
    v2['atmos_clim'] = {'module': module, 'surf_state': 'skin', module: dict(stated)}
    clim = mig.translate(v2)[0]['atmos_clim']
    stated = {k: v for k, v in stated.items() if v != 'none'}
    want = {'spectral_group': 'Honeyside', 'spectral_bands': '48', **stated}
    assert {k: clim.get(k) for k in want} == want
    assert 'continua' not in clim


def test_dummy_mantle_rho_is_dropped():
    """A 2.0 dummy interior's mantle_rho is dropped, because 3.0 derives the density.

    An explicit value is reported as dropped and reaches no 3.0 field: const_rho keeps
    its 3.4 default (4000), not the 2.0 value (3300) or the 2.0 default (4550).
    """
    v2 = _minimal_spider_v2()
    # The SPIDER structure needs a mantle mass from the interior, which the dummy lacks.
    v2['struct']['module'] = 'dummy'
    v2['interior']['module'] = 'dummy'
    v2['interior']['dummy'] = {'mantle_rho': 3300.0}
    flat, report = _translate(v2)
    assert flat['interior_energetics.module'] == 'dummy'
    assert not any(key.endswith('mantle_rho') for key in flat)
    assert 'interior.dummy.mantle_rho' in report.dropped_removed
    assert flat.get('interior_energetics.const_rho', 4000.0) == pytest.approx(4000.0)


def test_tolerance_atol_rtol_not_swapped():
    """tolerance -> atol and tolerance_rel -> rtol (distinct, so a swap fails)."""
    flat, _ = _translate(_minimal_spider_v2())
    # 2e-9 to atol, 7e-11 to rtol; a swap would put 7e-11 in atol (> tol apart).
    assert flat['interior_energetics.atol'] == pytest.approx(2e-9)
    assert flat['interior_energetics.rtol'] == pytest.approx(7e-11)


def test_isentropic_ic_and_kappah_floor():
    """A SPIDER ini_entropy maps to isentropic; kappah_floor is pinned to 0."""
    flat, _ = _translate(_minimal_spider_v2())
    assert flat['planet.temperature_mode'] == 'isentropic'
    assert flat['planet.ini_entropy'] == pytest.approx(3300.0)
    assert flat['interior_energetics.kappah_floor'] == pytest.approx(0.0)


def test_maximum_rel_pinned_when_unset():
    """An omitted maximum_rel pins 0.0 (strict 2.0 dt cap), not the 3.0 1.0."""
    flat, _ = _translate(_minimal_spider_v2())
    assert flat['params.dt.maximum_rel'] == pytest.approx(0.0)

    # The pin is doing the work: the live 3.0 schema default is 1.0, so a
    # migration that simply let the field default would produce a time-growing
    # dt cap the 2.0 run never had.
    v3_defaults, _ = _v3()
    assert v3_defaults['params.dt.maximum_rel'] == pytest.approx(1.0)


def test_explicit_maximum_rel_is_respected():
    """An explicit 2.0 maximum_rel wins over the backwards-compat override."""
    v2 = _minimal_spider_v2()
    # 0.25 is neither the 0.0 override nor the 1.0 schema default, so the value
    # can only have come from the input; either fallback fires here.
    v2['params'] = {'dt': {'maximum_rel': 0.25}}
    flat, report = _translate(v2)
    assert flat['params.dt.maximum_rel'] == pytest.approx(0.25)

    # The report lists the fields the migration pinned on the user's behalf. An
    # explicit choice is not a pin, so this field must not appear there: a
    # report that claims it was overridden sends the user hunting for a change
    # to their own value that never happened.
    assert 'params.dt.maximum_rel' not in dict(report.overridden)


def test_element_modes_from_ratios():
    """H ppmw, C/H, N/H, S/H element budgets map to mode+budget pairs."""
    flat, _ = _translate(_minimal_spider_v2())
    assert flat['planet.elements.H_mode'] == 'ppmw'
    assert flat['planet.elements.H_budget'] == pytest.approx(109.0)
    assert flat['planet.elements.C_mode'] == 'C/H'
    assert flat['planet.elements.C_budget'] == pytest.approx(1.0)
    assert flat['planet.elements.S_mode'] == 'S/H'
    assert flat['planet.elements.S_budget'] == pytest.approx(2.0)
    assert flat['planet.elements.O_mode'] == 'ic_chemistry'


def _element_warnings(report, el):
    """Additive-budget warnings the migration raised for one element."""
    return [w for w in report.warnings if w.startswith(f'{el} set by both')]


def test_additive_element_budget_warns():
    """An element set by both ppmw and kg warns, quoting the budget it kept.

    2.0 sums the ppmw and kg terms, so a config setting both carries a budget
    3.0's single mode cannot reproduce. The warning is the user's only signal
    that a term was left out, so it has to quote the term that actually reached
    the migrated config: someone folding the dropped carbon into the field the
    warning points at ships a budget the run never reads if that field is not
    the one that was written.
    """
    # ppmw outranks kg, and the warning quotes the ppmw budget that was written.
    v2 = _minimal_spider_v2()
    v2['delivery']['elements'] = {
        'H_ppmw': 100.0,
        'NH_ratio': 0.5,
        'SH_ratio': 2.0,
        'C_ppmw': 200.0,
        'C_kg': 5e19,
    }
    flat, report = _translate(v2)
    assert flat['planet.elements.C_mode'] == 'ppmw'
    assert flat['planet.elements.C_budget'] == pytest.approx(200.0)
    assert len(_element_warnings(report, 'C')) == 1
    assert 'C_ppmw=200.0 as C_mode="ppmw"' in _element_warnings(report, 'C')[0]
    assert 'C_kg' in _element_warnings(report, 'C')[0]  # the dropped term is named

    # Only the doubly-set element warns. N and S run the same loop and are each
    # set by exactly one term, so a warning raised per element rather than per
    # doubly-set element would name them too. The shared predicate keeps this
    # honest: a reworded message breaks the C assertions above rather than
    # leaving this one quietly matching nothing.
    assert _element_warnings(report, 'N') == []
    assert _element_warnings(report, 'S') == []

    # A ratio outranks both other terms, so the same warning must follow the
    # output to the ratio budget. Quoting the ppmw term here would send the
    # user to a field the migrated config does not carry.
    v2['delivery']['elements']['CH_ratio'] = 1.0
    flat, report = _translate(v2)
    assert flat['planet.elements.C_mode'] == 'C/H'
    assert flat['planet.elements.C_budget'] == pytest.approx(1.0)
    assert len(_element_warnings(report, 'C')) == 1
    assert 'CH_ratio=1.0 as C_mode="C/H"' in _element_warnings(report, 'C')[0]
    assert 'C_ppmw=200.0' in _element_warnings(report, 'C')[0]  # now a dropped term


def test_instellation_method_sma_to_distance():
    """The orbit instellation method renames from sma to distance."""
    flat, _ = _translate(_minimal_spider_v2())
    assert flat['orbit.instellation_method'] == 'distance'

    # 'inst' is the other 2.0 value and keeps its name in 3.0, so the rename
    # rewrites one value rather than the whole field. A blanket rewrite would
    # land 'distance' here and silently switch a fixed-instellation run to a
    # distance-derived one. 'inst' is only accepted alongside a dummy star, so
    # the star block moves with it.
    v2 = _minimal_spider_v2()
    v2['orbit']['instellation_method'] = 'inst'
    v2['star'] = {
        'module': 'dummy',
        'mass': 1.0,
        'age_ini': 0.1,
        'dummy': {'radius': 1.0, 'Teff': 5772.0},
    }
    flat_inst, _ = _translate(v2)
    assert flat_inst['orbit.instellation_method'] == 'inst'


def test_outgas_solver_tolerances_renamed():
    """calliope rtol/xtol hoist to outgas.solver_rtol/solver_atol (distinct)."""
    flat, _ = _translate(_minimal_spider_v2())
    assert flat['outgas.solver_rtol'] == pytest.approx(1e-4)
    assert flat['outgas.solver_atol'] == pytest.approx(1e-6)  # xtol -> solver_atol
    assert flat['outgas.T_floor'] == pytest.approx(700.0)


def test_unset_F_initial_pins_main_default():
    """A 2.0 config that omits F_initial pins the main default 1000.0, not -1.

    The 3.0 flux_guess default is -1 (auto sigma*T^4) but main's 2.0 default was
    1000.0; omitting would silently switch the initial-flux behaviour.
    """
    v2 = _minimal_spider_v2()
    del v2['interior']['F_initial']
    flat, _ = _translate(v2)
    assert flat['interior_energetics.flux_guess'] == pytest.approx(1000.0)

    # The pinned value is not the schema default, so letting the field default
    # would flip the run to the auto sigma*T^4 guess. The negative default is
    # a sentinel, well separated from any real W/m^2 flux.
    v3_defaults, _ = _v3()
    assert v3_defaults['interior_energetics.flux_guess'] == pytest.approx(-1)

    # An explicit 2.0 F_initial still wins over the pin, so the 1000.0 above is
    # the omitted-field fallback and not a hard-coded output.
    v2['interior']['F_initial'] = 250.0
    flat_explicit, _ = _translate(v2)
    assert flat_explicit['interior_energetics.flux_guess'] == pytest.approx(250.0)


def test_radius_int_converts_earth_radii_to_metres():
    """A radius-specified 2.0 config converts radius_int (R_earth) to metres.

    2.0 consumes radius_int as radius_int * R_earth; 3.0 R_int_override is in
    metres. A verbatim copy would be a ~6.3e6x radius error.
    """
    v2 = _minimal_spider_v2()
    del v2['struct']['mass_tot']  # radius-specified instead of mass-specified
    v2['struct']['radius_int'] = 1.0  # 1 Earth radius
    flat, report = _translate(v2)
    assert flat['planet.R_int_override'] == pytest.approx(6335439.0)
    # Discrimination guard: a verbatim (un-converted) copy would be 1.0, which is
    # six orders of magnitude away from the correct metre value.
    assert flat['planet.R_int_override'] > 1e6
    # planet.mass_tot is left at the 3.0 default with a warning.
    assert any('radius-specified' in w for w in report.warnings)


def test_orbit_satellite_sma_converts_metres_to_earth_radii():
    """A 2.0 orbit.semimajoraxis_sat (metres) converts to 3.0's R_earth-valued
    orbit.satellite.semimajoraxis_sat, not AU.

    2.0 consumes semimajoraxis_sat as a metre quantity; 3.0's
    orbit.satellite.semimajoraxis_sat is in R_earth (see the Satellite class
    docstring in src/proteus/config/_orbit.py and its use as
    ``semimajoraxis_sat * R_earth`` in src/proteus/orbit/wrapper.py). Dividing
    by AU instead of R_earth would be off by a factor of AU/R_earth (~23600x).
    """
    v2 = _minimal_spider_v2()
    v2['orbit']['satellite'] = True
    v2['orbit']['mass_sat'] = 7.347e22  # kg
    v2['orbit']['semimajoraxis_sat'] = 3.0e8  # m
    flat, report = _translate(v2)

    assert flat['orbit.satellite.semimajoraxis_sat'] == pytest.approx(47.35268, rel=1e-5)
    # Discrimination guard: the stale AU-divisor result (3e8 / 1.495978707e11)
    # differs from the correct R_earth-divisor result by more than four orders
    # of magnitude, so a regression to the old divisor cannot pass silently.
    au_divisor_result = 3.0e8 / 1.495978707e11
    assert abs(flat['orbit.satellite.semimajoraxis_sat'] - au_divisor_result) > 1.0

    # mass_sat's M_earth conversion is unaffected by this fix and stays pinned.
    assert flat['orbit.satellite.mass_sat'] == pytest.approx(0.01230241, rel=1e-5)
    assert flat['orbit.satellite.include_satellite'] is True


def test_albedo_lookup_table_is_dropped_with_a_warning():
    """A 2.0 config whose ``albedo_pl`` names a CSV lookup table migrates to a
    valid 3.4 config, leaving the field at its default and saying so.

    2.0 accepted either a constant or a path; 3.0 narrowed the field to a float
    and removed the lookup. Copying the path through would emit a 3.4 config
    that fails validation, and quietly substituting a number would change the
    physics without telling the user. Edge case: a numeric ``albedo_pl`` is
    unaffected and must still be copied verbatim.
    """
    v2 = _minimal_spider_v2()
    v2['atmos_clim']['albedo_pl'] = 'surface_albedos/lookup.csv'
    flat, report = _translate(v2)

    # The emitted config is valid: the field is absent, so 3.0 supplies its own
    # default rather than inheriting a string.
    assert 'atmos_clim.albedo_pl' not in flat
    # The user is told, by name, what was dropped and what to do about it.
    albedo_warnings = [w for w in report.warnings if 'albedo_pl' in w]
    assert len(albedo_warnings) == 1
    assert 'surface_albedos/lookup.csv' in albedo_warnings[0]
    assert 'constant' in albedo_warnings[0]

    # Discrimination: a numeric albedo is a different case and must survive
    # unchanged, so the branch keys on the value type and not on the field name.
    numeric = _minimal_spider_v2()
    numeric['atmos_clim']['albedo_pl'] = 0.3
    flat_numeric, report_numeric = _translate(numeric)
    assert flat_numeric['atmos_clim.albedo_pl'] == pytest.approx(0.3, rel=1e-12)
    assert [w for w in report_numeric.warnings if 'albedo_pl' in w] == []
    # Limit input: zero is a legitimate albedo and must not be confused with
    # "unset" by the keep filter.
    zero = _minimal_spider_v2()
    zero['atmos_clim']['albedo_pl'] = 0.0
    flat_zero, _ = _translate(zero)
    assert flat_zero['atmos_clim.albedo_pl'] == pytest.approx(0.0, abs=1e-15)


def test_clean_spider_config_warns_only_about_legacy_observe_synthesis():
    """A clean SPIDER config only warns about the legacy observe.synthesis field."""
    _, report = _translate(_minimal_spider_v2())
    assert report.warnings == ['Unmapped 2.0 field (left out): observe.synthesis'], (
        report.warnings
    )
    assert report.dropped_unknown == []


def test_grid_axis_renames(tmp_path, monkeypatch):
    """Grid axis table names map to 3.4 Config paths and config_version is set."""
    monkeypatch.chdir(tmp_path)
    Path('input').mkdir()
    Path('input/base.toml').write_text('version = "2.0"\n')
    grid = {
        'version': '2.0',
        'output': 'g/',
        'ref_config': 'input/base.toml',
        'use_slurm': False,
        'max_jobs': 4,
        'max_days': 1,
        'max_mem': 3,
        'outgas.fO2_shift_IW': {'method': 'direct', 'values': [-2, 0, 2]},
        'delivery.elements.H_ppmw': {
            'method': 'arange',
            'start': 5e3,
            'stop': 2e4,
            'step': 5e3,
        },
        'delivery.elements.SH_ratio': {'method': 'direct', 'values': [1, 2]},
    }
    out, report = mig.translate_grid(grid)
    assert out['config_version'] == '3.4'
    assert 'planet.elements.H_budget' in out
    assert 'planet.elements.S_budget' in out
    assert 'outgas.fO2_shift_IW' in out  # unchanged axis
    assert out['ref_config'] == 'input/base.toml'  # header preserved
    assert out['planet.elements.H_budget']['step'] == pytest.approx(5e3)
    assert any('H_mode' in w for w in report.warnings)
    assert 'Migrate the base separately' in ' '.join(report.warnings)
    assert report.renamed == [
        ('delivery.elements.H_ppmw', 'planet.elements.H_budget'),
        ('delivery.elements.SH_ratio', 'planet.elements.S_budget'),
    ]


def test_translated_key_outside_the_schema_is_refused_by_name(monkeypatch):
    """A 3.4 path the translation emits but the schema lacks stops the migration and is named."""
    from proteus.config.orphans import UnknownConfigKeyError

    monkeypatch.setitem(mig.OVERRIDES, 'planet.mass_totl', 2.0)
    with pytest.raises(UnknownConfigKeyError, match=r'"planet\.mass_totl"') as exc:
        mig.translate(_minimal_spider_v2())
    assert 'in the migrated 3.4 config' in str(exc.value)


def test_main_writes_nothing_when_a_translated_key_is_refused(monkeypatch, tmp_path, capsys):
    """The command exits 1, names the key on stderr and leaves no output file."""
    v2_path, out_path = tmp_path / 'v2.toml', tmp_path / 'v3.toml'
    mig._dump_toml(_minimal_spider_v2(), v2_path)
    monkeypatch.setitem(mig.OVERRIDES, 'planet.mass_totl', 2.0)
    assert mig.main([str(v2_path), '-o', str(out_path)]) == 1
    assert not out_path.exists()
    err = capsys.readouterr().err
    assert '"planet.mass_totl"' in err and 'fault in the migration tables' in err


def test_translated_scalar_on_a_section_is_refused_as_misdeclared(monkeypatch):
    """A translated value where the schema expects a section is refused and named."""
    from proteus.config.orphans import UnknownConfigKeyError

    monkeypatch.setitem(mig.OVERRIDES, 'planet', 1.0)
    with pytest.raises(UnknownConfigKeyError, match='Misdeclared configuration section') as exc:
        mig.translate(_minimal_spider_v2())
    assert '"planet"' in str(exc.value)


def test_main_runs_without_julia(tmp_path):
    """The command migrates a 2.0 file in a fresh interpreter that cannot import juliacall."""
    import subprocess

    v2_path, out_path = tmp_path / 'v2.toml', tmp_path / 'v3.toml'
    mig._dump_toml(_minimal_spider_v2(), v2_path)
    root = Path(__file__).resolve().parents[2]
    code = (
        "import sys; sys.modules['juliacall'] = None; "
        f'sys.path[:0] = [{str(root / "tools")!r}, {str(root / "src")!r}]; '
        'import migrate_config_v2_to_v3 as m; '
        f'sys.exit(m.main([{str(v2_path)!r}, "-o", {str(out_path)!r}]))'
    )
    run = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-2000:]
    assert out_path.exists()


def _with_zalmoxis(v2):
    v2['struct']['module'] = 'zalmoxis'
    v2['struct']['zalmoxis'] = {'mantle_eos': 'WolfBower2018:MgSiO3', 'ghost_field': 1.0}


def _with_aragog(v2):
    v2['interior']['module'] = 'aragog'
    v2['interior']['aragog'] = {'ghost_field': 1.0}


def _with_inactive_aragog(v2):
    v2['interior']['aragog'] = {'ghost_field': 1.0, 'num_levels': 50}


def _with_ghosts(v2):
    v2['interior']['ghost_field'] = 1.0
    v2['delivery']['volatiles'] = {'XYZ': 1.0}


@pytest.mark.parametrize(
    'edit, names',
    [
        (_with_ghosts, ['delivery.volatiles.XYZ', 'interior.ghost_field']),
        (_with_zalmoxis, ['struct.zalmoxis.ghost_field']),
        (_with_aragog, ['interior.aragog.ghost_field']),
        (_with_inactive_aragog, ['interior.aragog.ghost_field']),
    ],
    ids=['section', 'zalmoxis', 'aragog', 'inactive_block'],
)
def test_unknown_2_0_key_is_left_out_and_named(edit, names):
    """A user key outside the 2.0 schema is left out, listed by name and not warned about."""
    clean = _minimal_spider_v2()
    edit(clean)
    for name in names:
        section, _, key = name.rpartition('.')
        node = clean
        for part in section.split('.'):
            node = node[part]
        del node[key]
    _, clean_report = _translate(clean)
    v2 = _minimal_spider_v2()
    edit(v2)
    flat, report = _translate(v2)
    assert not set(names) & set(flat)
    assert sorted(report.dropped_unknown) == names
    assert f'Left out (not in the 2.0 schema): {report.dropped_unknown}' in report.text()
    assert report.warnings == clean_report.warnings
    assert report.dropped_inactive == clean_report.dropped_inactive


def test_main_prints_the_left_out_keys(tmp_path, capsys):
    """The command writes the migrated file and lists the left-out keys on stdout."""
    v2 = _minimal_spider_v2()
    _with_ghosts(v2)
    v2_path, out_path = tmp_path / 'v2.toml', tmp_path / 'v3.toml'
    mig._dump_toml(v2, v2_path)
    assert mig.main([str(v2_path), '-o', str(out_path)]) == 0
    out = capsys.readouterr().out
    assert (
        "Left out (not in the 2.0 schema): ['interior.ghost_field', 'delivery.volatiles.XYZ']"
        in out
    )


@pytest.mark.parametrize('field, value', [('mass', 'heavy'), ('age_ini', [1, 2])])
def test_wrong_typed_value_is_refused_by_the_schema(field, value, tmp_path):
    """A 2.0 field holding a value of the wrong type fails 3.4 structuring and nothing is written."""
    import cattrs

    v2 = _minimal_spider_v2()
    v2['star'][field] = value
    with pytest.raises(cattrs.errors.ClassValidationError):
        mig.translate(v2)
    v2_path, out_path = tmp_path / 'v2.toml', tmp_path / 'v3.toml'
    mig._dump_toml(v2, v2_path)
    with pytest.raises(cattrs.errors.ClassValidationError):
        mig.main([str(v2_path), '-o', str(out_path)])
    assert not out_path.exists()


@pytest.mark.parametrize(
    ('module', 'when', 'mode', 'times'),
    [
        ('vulcan', 'manually', 'none', 'end'),
        ('vulcan', 'offline', 'offline', 'end'),
        ('vulcan', 'online', 'offline', 'all'),
        ('none', 'offline', 'none', 'end'),
    ],
    ids=[
        'manual_runs_nothing',
        'offline_runs_at_end',
        'online_runs_every_snapshot',
        'no_module',
    ],
)
def test_chem_when_maps_to_mode_and_times(module, when, mode, times):
    """2.0 atmos_chem.when becomes the 3.0 mode and times pair, and is not
    carried over itself, since 3.0 refuses it as an unknown key. Without a
    module there is nothing to run, so mode is none whatever when said."""
    v2 = _minimal_spider_v2()
    v2['atmos_chem'] = {'module': module, 'when': when}
    flat, report = _translate(v2)
    # The emitted config leaves out a field at its 3.0 default ('none', 'end')
    assert flat.get('atmos_chem.mode', 'none') == mode
    assert flat.get('atmos_chem.times', 'end') == times
    assert 'atmos_chem.when' not in flat
    online_warnings = [w for w in report.warnings if "'online'" in w]
    assert bool(online_warnings) is (when == 'online' and module != 'none')
    # The warning says the post-processed results need not match the old run
    assert all('can differ' in w for w in online_warnings)


def test_agni_solver_keeps_its_2_0_jacobian_and_linesearch_when_migrated():
    """2.0 finite-differenced the AGNI jacobian at every step with the
    backtracking linesearch. The 3.4 defaults are Broyden updates with the
    non-monotone Armijo linesearch, so a migrated config pins broyden off (a
    new field, through OVERRIDES) and keeps the 2.0 ls_default of 2 (a changed
    default, which the migration writes out because it differs)."""
    v3_defaults, _ = _v3()
    assert v3_defaults['atmos_clim.agni.broyden'] is True
    assert v3_defaults['atmos_clim.agni.ls_default'] == 3
    assert mig.OVERRIDES['atmos_clim.agni.broyden'] is False

    v2 = _minimal_spider_v2()
    flat, _ = _translate(v2)
    assert flat['atmos_clim.agni.broyden'] is False
    assert flat['atmos_clim.agni.ls_default'] == 2

    # An explicit 2.0 linesearch still wins over the 2.0 default.
    v2['atmos_clim']['agni'] = {**v2['atmos_clim'].get('agni', {}), 'ls_default': 1}
    flat_explicit, _ = _translate(v2)
    assert flat_explicit['atmos_clim.agni.ls_default'] == 1


def test_vulcan_vertical_advection_is_pinned_on_for_migrated_configs():
    """2.0 always ran VULCAN with vertical advection at updraft_const. The 3.0
    default turns it off, so a migrated config pins it on and keeps a nonzero
    2.0 updraft; an explicit 3.0 choice is not needed to reproduce 2.0."""
    v3_defaults, _ = _v3()
    assert v3_defaults['atmos_chem.vulcan.use_vz'] is False
    assert mig.OVERRIDES['atmos_chem.vulcan.use_vz'] is True

    v2 = _minimal_spider_v2()
    v2['atmos_chem'] = {'module': 'vulcan', 'when': 'offline', 'updraft_const': 5.0}
    flat, _ = _translate(v2)
    assert flat['atmos_chem.vulcan.use_vz'] is True
    assert flat['atmos_chem.updraft_const'] == pytest.approx(5.0)


@pytest.mark.parametrize('limit', [None, 0.001, 0.1])
def test_migrate_agni_limit_v2(limit):
    """The version 2 default of 0.1 bar leaves room above a 0.0001 bar model top."""
    config = _minimal_spider_v2()
    agni = config['atmos_clim']['agni']
    agni['p_top'] = 1e-4
    if limit is not None:
        agni['psurf_thresh'] = limit
    flat, _ = _translate(config)
    assert flat['atmos_clim.p_top'] == pytest.approx(1e-4, rel=1e-12)
    assert flat['atmos_clim.agni.psurf_thresh'] == pytest.approx(
        0.1 if limit is None else limit, rel=1e-12
    )


@pytest.mark.parametrize(
    'module, setting, warn',
    [
        ('agni', None, True),
        ('agni', False, False),
        ('agni', True, False),
        ('janus', None, False),
        ('grid', None, True),
        ('grid', False, False),
    ],
)
def test_continuum_notice(tmp_path, capsys, module, setting, warn):
    """The notice follows the output path unless the file sets the flag or uses JANUS."""
    src = tmp_path / 'old.toml'
    args = [str(src)]
    if module == 'grid':
        args.append('--grid')
        data = {'ref_config': 'base.toml'}
        if setting is not None:
            data['atmos_clim.continua'] = {'method': 'direct', 'values': [setting]}
    else:
        data = _minimal_spider_v2()
        data['atmos_clim'] = {'module': module, 'surf_state': 'skin'}
        if setting is not None:
            data['atmos_clim']['continua'] = setting
    mig._dump_toml(data, src)
    assert mig.main(args) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith('Wrote ')
    notices = [i for i, line in enumerate(lines) if 'atmos_clim.continua' in line]
    assert notices == ([1] if warn else [])
    if warn:
        assert lines[1] == (
            'AGNI now includes the gas continuum by default (atmos_clim.continua), '
            'so AGNI runs with a spectral file give different results.'
        )


@pytest.mark.parametrize(
    'source,mode',
    [
        ('H_oceans', 'oceans'),
        ('H_kg', 'kg'),
        ('H_ppmw', 'ppmw'),
        ('C_kg', 'kg'),
        ('C_ppmw', 'ppmw'),
        ('CH_ratio', 'C/H'),
        ('N_kg', 'kg'),
        ('N_ppmw', 'ppmw'),
        ('NH_ratio', 'N/H'),
        ('S_kg', 'kg'),
        ('S_ppmw', 'ppmw'),
        ('SH_ratio', 'S/H'),
    ],
)
def test_grid_writes_units_with_budget(tmp_path, capsys, source, mode):
    """Each budget keeps its axis values and selects exactly one unit per case."""
    import tomllib

    from proteus.grid.dimensions import dimension_values

    base = tmp_path / 'base.toml'
    base.write_text(f'version = "2.0"\n[delivery.elements]\n{source} = 4.0\n')
    axis = {'method': 'direct', 'values': [1.25, 3.75]}
    src = tmp_path / 'old.toml'
    mig._dump_toml({'ref_config': str(base), f'delivery.elements.{source}': axis}, src)
    assert mig.main([str(src), '--grid']) == 0
    data = tomllib.loads(src.with_suffix('.v3.toml').read_text())
    prefix = f'planet.elements.{source[0]}'
    assert data[prefix + '_budget'] == axis
    assert dimension_values(data[prefix + '_mode']) == [mode]
    assert f'{prefix}_mode = "{mode}"' in capsys.readouterr().out


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize(
    'other',
    ['delivery.elements.H_kg', 'planet.elements.H_budget', 'planet.elements.H_mode'],
)
def test_grid_collision_keeps_output(tmp_path, capsys, other, reverse):
    """Neither input order can discard an axis or replace the output."""
    base = tmp_path / 'base.toml'
    base.write_text('version = "2.0"\n')
    keys = ['delivery.elements.H_oceans', other]
    if reverse:
        keys.reverse()
    grid = {key: {'method': 'direct', 'values': [i + 1]} for i, key in enumerate(keys)}
    src, dest = tmp_path / 'grid.toml', tmp_path / 'output.toml'
    mig._dump_toml({'ref_config': str(base), **grid}, src)
    dest.write_bytes(b'keep')
    assert mig.main([str(src), '--grid', '-o', str(dest)]) == 1
    error = capsys.readouterr().err
    assert all(key in error for key in keys)
    assert dest.read_bytes() == b'keep'


@pytest.mark.parametrize(
    'source,extra',
    [
        ('H_oceans', 'H_kg = 2e20'),
        ('C_kg', 'C_ppmw = 12.0'),
        ('C_kg', 'CH_ratio = 0.25'),
        ('C_kg', 'use_metallicity = true'),
        ('C_kg', None),
        ('H_kg', 'H_ppmw = 5.0'),
    ],
)
def test_grid_refuses_unchecked_or_mixed_budgets(tmp_path, capsys, source, extra):
    """A missing base or a second contribution makes a single mode unsafe."""
    base = tmp_path / 'base.toml'
    if extra:
        base.write_text(f'version = "2.0"\n[delivery.elements]\n{extra}\n')
    src = tmp_path / 'grid.toml'
    key = f'delivery.elements.{source}'
    mig._dump_toml({'ref_config': str(base), key: {'method': 'direct', 'values': [2]}}, src)
    assert mig.main([str(src), '--grid']) == 1
    assert key in capsys.readouterr().err
    assert not src.with_suffix('.v3.toml').exists()


def test_grid_accepts_a_second_term_of_zero(tmp_path, capsys):
    """A zero mass in the base adds nothing, so one unit still describes the budget."""
    base, src = tmp_path / 'base.toml', tmp_path / 'grid.toml'
    axis = {'method': 'direct', 'values': [1.25, 3.75]}
    mig._dump_toml({'ref_config': str(base), 'delivery.elements.H_oceans': axis}, src)
    base.write_text('version = "2.0"\n[delivery.elements]\nH_kg = 0.0\n')
    assert mig.main([str(src), '--grid']) == 0
    assert 'planet.elements.H_mode = "oceans"' in capsys.readouterr().out
    base.write_text('version = "2.0"\n[delivery.elements]\nH_kg = 1.0\n')
    assert mig.main([str(src), '--grid']) == 1
    assert 'conflicts with delivery.elements.H_kg' in capsys.readouterr().err


@pytest.mark.parametrize(
    'bad',
    [
        'delivery.elements.X_kg',
        'delivery.elements.use_metallicity',
        'delivery.initial',
        'planet.volatile_mode',
        'planet.elements.use_metallicity',
    ],
)
def test_grid_refuses_unmapped_or_conditional_axes(tmp_path, capsys, bad):
    """The migrated budget must apply in every case of the grid."""
    base = tmp_path / 'base.toml'
    base.write_text('version = "2.0"\n')
    axis = {'method': 'direct', 'values': [1]}
    src = tmp_path / 'grid.toml'
    mig._dump_toml({'ref_config': str(base), 'delivery.elements.C_kg': axis, bad: axis}, src)
    assert mig.main([str(src), '--grid']) == 1
    assert bad in capsys.readouterr().err
    assert not src.with_suffix('.v3.toml').exists()


@pytest.mark.parametrize(
    'content,reason',
    [
        ('version = "3.4"', '3.4'),
        ('config_version = "3.4"', '3.4'),
        ('version = "2.0"\n[delivery]\ninitial = "volatiles"', 'volatiles'),
    ],
)
def test_grid_requires_original_element_config(tmp_path, content, reason):
    """Neither a converted file nor partial pressures describe the source masses."""
    base = tmp_path / 'base.toml'
    base.write_text(content)
    grid = {'delivery.elements.C_kg': {'method': 'direct', 'values': [1.0]}}
    for missing in ({}, {'ref_config': ''}, {'ref_config': 7}):
        with pytest.raises(ValueError, match='requires ref_config'):
            mig.translate_grid({**missing, **grid})
    with pytest.raises(ValueError, match='C_kg') as exc:
        mig.translate_grid({'ref_config': str(base), **grid})
    message = str(exc.value)
    assert str(base.resolve()) in message
    assert reason in message and 'ref_config' in message and '2.0' in message


def test_grid_base_lookup_and_hydrogen_with_metallicity(tmp_path, monkeypatch):
    """Only distinct base files are ambiguous. Metallicity leaves H in kg."""
    root = tmp_path / 'repo'
    root.mkdir()
    monkeypatch.setattr(mig, '_DATA', root / 'tools' / 'migrate_data')
    monkeypatch.chdir(tmp_path)
    base = root / 'base.toml'
    base.write_text('version = "2.0"\n[delivery.elements]\nuse_metallicity = true\n')
    axis = {'method': 'direct', 'values': [2e20]}
    grid = {'ref_config': base.name, 'delivery.elements.H_kg': axis}
    out, _ = mig.translate_grid(grid)
    assert out['planet.elements.H_mode']['values'] == ['kg']
    assert out['planet.elements.H_budget'] == axis
    local = tmp_path / base.name
    local.symlink_to(base)
    assert mig.translate_grid(grid)[0] == out
    local.unlink()
    local.write_text(base.read_text())
    with pytest.raises(ValueError, match='two possible base files'):
        mig.translate_grid(grid)


def test_grid_without_element_axes_still_needs_base_migration():
    """A mass axis can be renamed even if the original base is unavailable."""
    grid = {
        'ref_config': 'missing.toml',
        'struct.mass_tot': {'method': 'direct', 'values': [2]},
    }
    out, report = mig.translate_grid(grid)
    assert out['planet.mass_tot'] == grid['struct.mass_tot']
    assert 'Migrate the base separately' in ' '.join(report.warnings)


def test_grid_carbon_conflicts_name_the_limiting_ratio(tmp_path):
    """The base mass can matter at the lower end of a carbon ratio grid."""
    base = tmp_path / 'base.toml'
    base.write_text('version = "2.0"\n[delivery.elements]\nC_kg = 1e20\nCH_ratio = 0.5\n')
    axis = {'method': 'direct', 'values': [1e-10, 0.5]}
    with pytest.raises(ValueError, match='CH_ratio') as exc:
        mig.translate_grid({'ref_config': str(base), 'delivery.elements.CH_ratio': axis})
    assert 'C_kg' in str(exc.value) and 'above 1e-10' in str(exc.value)
    with pytest.raises(ValueError, match='C_ppmw') as exc:
        mig.translate_grid({'ref_config': str(base), 'delivery.elements.C_ppmw': axis})
    assert 'delivery.elements.CH_ratio, delivery.elements.C_kg' in str(exc.value)


def test_non_grid_translation_error_propagates(tmp_path, monkeypatch):
    """A config error must reach the caller without writing a grid or a config."""

    def fail(_data):
        """Raise an error outside the grid converter."""
        raise ValueError('invalid config')

    src = tmp_path / 'config.toml'
    src.write_text('version = "2.0"\n')
    monkeypatch.setattr(mig, 'translate', fail)
    with pytest.raises(ValueError, match='invalid config'):
        mig.main([str(src)])
    assert not src.with_suffix('.v3.toml').exists()


def test_grid_preserves_mass_axes_without_rescaling(tmp_path):
    """Migration must leave the order, type and value of each sample to the grid reader."""
    import struct

    pytest.importorskip('hypothesis')
    from hypothesis import given
    from hypothesis import strategies as st

    base = tmp_path / 'base.toml'
    base.write_text('version = "2.0"\n')
    sample = st.booleans() | st.integers() | st.floats(allow_nan=True, allow_infinity=True)

    @given(st.sampled_from('HCNS'), st.sampled_from(['kg', 'ppmw']), st.lists(sample))
    def check(element, unit, values):
        """Compare float bits so that NaN and signed zero survive the comparison."""

        def signature(items):
            """Distinguish integers from booleans and preserve every float bit."""
            return [
                (type(v), struct.pack('d', v) if isinstance(v, float) else v) for v in items
            ]

        expected = signature(values)
        key = f'delivery.elements.{element}_{unit}'
        axis = {'method': 'direct', 'values': values}
        out, _ = mig.translate_grid({'ref_config': str(base), key: axis})
        prefix = f'planet.elements.{element}'
        assert signature(out[prefix + '_budget']['values']) == expected
        assert out[prefix + '_mode'] == {'method': 'direct', 'values': [unit]}

    check()


@pytest.mark.parametrize(
    'old, new, values, expected',
    [
        ('delivery.radio_K', 'interior_energetics.radio_K', [310.0], [310.0]),
        ('interior.grain_size', 'interior_energetics.grain_size', [0.1, 0.2], [0.1, 0.2]),
        ('delivery.volatiles.H2O', 'planet.gas_prs.H2O', [30.0, 300.0], [30.0, 300.0]),
        ('atmos_clim.agni.p_top', 'atmos_clim.p_top', [1e-5], [1e-5]),
        # Earth radii become metres, and codes become names
        ('struct.radius_int', 'planet.R_int_override', [1.0, 2.0], [6335439.0, 12670878.0]),
        (
            'interior.spider.mixing_length',
            'interior_energetics.mixing_length',
            [1],
            ['nearest'],
        ),
        ('orbit.instellation_method', 'orbit.instellation_method', ['sma'], ['distance']),
        # kg and m become Earth masses and Earth radii
        ('orbit.mass_sat', 'orbit.satellite.mass_sat', [5.972e24], [1.0]),
        ('orbit.semimajoraxis_sat', 'orbit.satellite.semimajoraxis_sat', [6335439.0], [1.0]),
        # an unset spectral choice named these files in 2.0
        (
            'atmos_clim.agni.spectral_group',
            'atmos_clim.spectral_group',
            ['none', 'Frostflow'],
            ['Honeyside', 'Frostflow'],
        ),
        ('atmos_clim.janus.spectral_bands', 'atmos_clim.spectral_bands', ['none'], ['48']),
    ],
)
def test_grid_translates_plain_axes(old, new, values, expected):
    """An axis takes the 3.4 name of its field, and its values take the 3.4 unit or name."""
    out, report = mig.translate_grid({old: {'method': 'direct', 'values': values}})
    assert out == {'config_version': '3.4', new: {'method': 'direct', 'values': expected}}
    assert report.renamed == ([(old, new)] if new != old else [])


def _config_field_map():
    """Map each 2.0 field to its 3.4 field as the translation of a whole config places it."""
    places = {}
    for interior, atmos in (('spider', 'agni'), ('aragog', 'janus'), ('dummy', 'dummy')):
        flat = mig._load_v2_defaults() | mig._flatten(_minimal_spider_v2())
        flat |= {'struct.module': 'zalmoxis', 'interior.module': interior}
        flat |= {'atmos_clim.module': atmos}
        flat = {key: value for key, value in flat.items() if value != '<REQUIRED>'}
        places.update(mig.translate(mig._unflatten(flat))[1].renamed)
    return places


def test_grid_accounts_for_every_v2_field(monkeypatch):
    """Each 2.0 field ends at the 3.4 field a config gives it, or is refused by name."""
    from proteus.config.orphans import field_path_kind

    # only the field map is read here, not the run that the module mix describes
    monkeypatch.setattr(mig, '_validate', lambda nested: None)
    places, refused, wrong = _config_field_map(), set(), {}
    for old in set(mig._load_v2_defaults()) - {'version'} - mig._ELEMENT_FIELDS:
        try:
            out, _ = mig.translate_grid({old: {'method': 'direct', 'values': [1]}})
        except ValueError as exc:
            assert old in str(exc) and 'grid' in str(exc)
            refused.add(old)
            continue
        (new,) = set(out) - {'config_version'}
        if field_path_kind(new) != 'field' or new != places.get(old, new):
            wrong[old] = new
    assert not wrong
    # a field that a config carries over is never refused, except the switch of the metallicity
    assert refused & set(places) == {'delivery.elements.use_metallicity'}
    assert {'atmos_chem.when', 'orbit.evolve', 'interior.spider.ini_entropy'} <= refused


@pytest.mark.parametrize(
    'old, advice',
    [
        ('interior.spider.ini_entropy', 'planet.ini_entropy'),
        ('interior.spider.ini_dsdr', 'planet.ini_dsdr'),
        ('interior.aragog.ini_tmagma', 'planet.tsurf_init'),
        ('interior.dummy.ini_tmagma', 'planet.tsurf_init'),
        ('delivery.elements.use_metallicity', 'planet.elements.use_metallicity'),
        ('atmos_chem.when', 'atmos_chem.mode'),
        ('orbit.evolve', 'orbit.star_planet_model'),
        ('orbit.satellite', 'orbit.satellite.include_satellite'),
        ('planet.elements', 'no 3.4 counterpart'),
        ('interior.dummy.mantle_rho', 'no 3.4 counterpart'),
        ('struct.mass_totl', 'no 3.4 counterpart'),
    ],
)
def test_grid_refusal_says_what_to_do(tmp_path, capsys, old, advice):
    """The command names the axis and the next step, and writes no file."""
    src = tmp_path / 'grid.toml'
    mig._dump_toml({old: {'method': 'direct', 'values': [1]}}, src)
    assert mig.main([str(src), '--grid']) == 1
    error = capsys.readouterr().err
    assert old in error and advice in error
    assert not src.with_suffix('.v3.toml').exists()


@pytest.mark.parametrize(
    'axis, reason',
    [
        ({'struct.radius_int': {'method': 'linspace', 'start': 1, 'stop': 2}}, 'direct'),
        ({'struct.radius_int': {'method': 'linspace', 'values': [1]}}, 'direct'),
        ({'struct.radius_int': {'method': 'direct', 'values': [True]}}, 'direct'),
        ({'interior.spider.mixing_length': {'method': 'direct', 'values': [True]}}, 'direct'),
        ({'struct.module': {'method': 'direct', 'values': [['self']]}}, 'direct'),
        ({'struct.module': {'method': 'direct', 'values': [{'a': 1}]}}, 'direct'),
        ({'atmos_clim.albedo_pl': {'method': 'direct', 'values': [0.1, 'a.csv']}}, 'constant'),
        ({'struct.mass_tot': 1.0}, 'table'),
        ({'struct': {'mass_tot': {'method': 'direct', 'values': [1]}}}, 'quote'),
        ({'planet': {'mass_tot': {'method': 'direct', 'values': [1]}}}, 'quote'),
        ({'atmos_clim': 123}, 'quote'),
    ],
)
def test_grid_refuses_a_table_it_cannot_convert(tmp_path, capsys, axis, reason):
    """An axis whose values cannot be converted, or that is no quoted axis, writes no file."""
    src = tmp_path / 'grid.toml'
    mig._dump_toml(axis, src)
    assert mig.main([str(src), '--grid']) == 1
    error = capsys.readouterr().err
    assert next(iter(axis)) in error and reason in error
    assert not src.with_suffix('.v3.toml').exists()


@pytest.mark.parametrize(
    'old, module',
    [
        ('interior.spider.num_levels', 'spider'),
        ('atmos_clim.janus.p_top', 'janus'),
        ('outgas.calliope.rtol', 'calliope'),
        ('interior.spider.solver_type', None),
        ('interior.dummy.mantle_cp', None),
        ('struct.zalmoxis.num_levels', None),
        ('atmos_clim.albedo_pl', None),
    ],
)
def test_grid_names_the_module_of_a_shared_axis(old, module):
    """Only a field of one module that 3.4 shares between modules comes with a warning."""
    axis = {'method': 'linspace', 'start': 50, 'stop': 60, 'count': 2}
    out, report = mig.translate_grid({old: axis})
    assert axis in out.values()
    assert len(report.warnings) == (module is not None)
    if module:
        assert old in report.warnings[0] and f'"{module}"' in report.warnings[0]


def test_grid_axis_is_translated_or_refused_for_any_table():
    """No axis table, valid or not, passes a value that a config would translate otherwise."""
    pytest.importorskip('hypothesis')
    from hypothesis import given, settings
    from hypothesis import strategies as st

    fields = sorted(set(mig._load_v2_defaults()) - {'version'} - mig._ELEMENT_FIELDS)
    scalar = st.none() | st.booleans() | st.integers() | st.floats() | st.text(max_size=4)
    values = st.lists(scalar | st.lists(scalar, max_size=2), max_size=3)
    table = st.fixed_dictionaries(
        {'method': st.sampled_from(['direct', 'linspace', 'arange', 'logspace', 1])},
        optional={'values': values | scalar, 'start': scalar, 'stop': scalar, 'count': scalar},
    )

    converted = {'struct.module', 'struct.radius_int', 'struct.zalmoxis.ice_layer_eos'}
    converted |= {'orbit.mass_sat', 'orbit.semimajoraxis_sat', 'orbit.instellation_method'}
    converted |= {'interior.spider.mixing_length', 'delivery.initial'}
    converted |= {
        f'atmos_clim.{module}.{field}'
        for module in ('agni', 'janus')
        for field in ('spectral_group', 'spectral_bands')
    }

    @settings(max_examples=300)
    @given(st.sampled_from(fields) | st.sampled_from(sorted(converted)), table | scalar)
    def check(old, axis):
        """Compare the text of the values so that NaN equals NaN."""
        try:
            out, _ = mig.translate_grid({old: axis})
        except ValueError as exc:
            assert old in str(exc)
            return
        (new,) = set(out) - {'config_version'}
        if old in converted:
            assert axis['method'] == out[new]['method'] == 'direct'
            assert len(out[new]['values']) == len(axis['values'])
            assert not any(isinstance(v, (bool, list)) for v in axis['values'])
        else:
            assert repr(out[new]) == repr(axis)

    check()
