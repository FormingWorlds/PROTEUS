# JAX Aragog interior module (research-only)
#
# Direct-JAX integration via diffrax. NOT production-ready: the kvaerno3
# integrator stalls on the first crystallization step in CHILI Earth runs.
# Reserved for autodiff development.
#
# Not exposed in the user-facing TOML schema; gated on the module-level
# `_DIFFRAX_RESEARCH_ONLY` flag in `proteus.interior_energetics.aragog`.
# For production JAX use, set `[interior_energetics.aragog] backend = "jax"`
# which selects the CVODE path (JAX RHS + JAX analytic Jacobian).
from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import netCDF4 as nc
import numpy as np

from proteus.accretion.common import snap_to_impact
from proteus.interior_energetics.aragog_phase import (
    build_jax_phase_params,
    check_solver_buoyancy,
)
from proteus.interior_energetics.common import Interior_t
from proteus.utils.helper import (
    NETCDF_DIGEST,
    atomic_target,
    format_subyear_time,
    netcdf_digest,
)

jax.config.update('jax_enable_x64', True)

log = logging.getLogger('fwl.' + __name__)

if TYPE_CHECKING:
    from proteus.config import Config


class AragogJAXRunner:
    """JAX-based Aragog entropy solver backend (research-only, diffrax).

    Direct-JAX integration via diffrax. Activated only when the module-level
    ``_DIFFRAX_RESEARCH_ONLY`` constant in ``aragog.py`` is True; not exposed
    in the user-facing TOML schema. Not production-ready (kvaerno3 stalls on
    first crystallization step in CHILI Earth runs).

    For production JAX use, the entry point is the CVODE path,
    selected by ``[interior_energetics.aragog] backend = "jax"``.
    """

    def __init__(
        self,
        config: 'Config',
        dirs: dict,
        hf_row: dict,
        hf_all,
        interior_o: Interior_t,
    ):
        if config.interior_energetics.surface_flux_law == 'follow':
            raise ValueError(
                'The diffrax solver holds F_atm over the step: '
                "interior_energetics.surface_flux_law = 'follow' needs the CVODE solver"
            )
        # The numpy AragogRunner already ran setup (logger, time step, solver).
        # We just grab the solver reference and build JAX-specific components.
        self.aragog_solver = interior_o.aragog_solver
        self._config = config

        # Build JAX components (once, cached on interior_o)
        if not hasattr(interior_o, '_jax_eos') or interior_o._jax_eos is None:
            self._build_jax_components(config, interior_o)
        self._eos_jax = interior_o._jax_eos
        self._params_jax = interior_o._jax_params
        self._bc_jax = interior_o._jax_bc

        # Rebuild mesh arrays every step (mesh may change from Zalmoxis)
        self._mesh_jax = self._build_mesh_arrays()

    def _build_jax_components(self, config: Config, interior_o: Interior_t):
        """Build JAX EOS, params, and BCs from the numpy solver."""
        from aragog.jax.eos import EntropyEOS_JAX
        from aragog.jax.solver import BoundaryParams

        # EOS: load from the same directory as numpy solver
        spider_eos_dir = interior_o._spider_eos_dir
        if spider_eos_dir and os.path.isdir(spider_eos_dir):
            eos_jax = EntropyEOS_JAX(spider_eos_dir)
        else:
            raise FileNotFoundError(
                f'PALEOS P-S tables not found for JAX solver: {spider_eos_dir}'
            )
        # Phase parameters from config, checked before any JAX state is kept.
        params = build_jax_phase_params(config)
        check_solver_buoyancy(config, jax_params=params)
        interior_o._jax_eos = eos_jax
        interior_o._jax_params = params

        # Boundary conditions
        bc_cfg = self.aragog_solver.parameters.boundary_conditions
        interior_o._jax_bc = BoundaryParams(
            outer_bc_type=bc_cfg.outer_boundary_condition,
            outer_bc_value=bc_cfg.outer_boundary_value,
            emissivity=bc_cfg.emissivity,
            T_eq=bc_cfg.equilibrium_temperature,
            inner_bc_type=bc_cfg.inner_boundary_condition,
            inner_bc_value=bc_cfg.inner_boundary_value,
            core_density=self.aragog_solver.parameters.mesh.core_density,
            core_heat_capacity=bc_cfg.core_heat_capacity,
            tfac_core_avg=getattr(bc_cfg, 'tfac_core_avg', 1.147),
        )

        log.info('JAX Aragog components built')

    def _build_mesh_arrays(self):
        """Convert numpy mesh to JAX arrays."""
        from aragog.jax.phase import MeshArrays

        return MeshArrays.from_numpy_mesh(self.aragog_solver.evaluator.mesh)

    def run_solver(self, hf_row, interior_o, dirs, write_data: bool = True):
        """Run the JAX solver and return output in the same format."""
        from aragog.jax.solver import BoundaryParams, solve_entropy

        solver = self.aragog_solver

        # Get entropy IC
        if hasattr(interior_o, '_last_entropy') and interior_o._last_entropy is not None:
            S0 = jnp.asarray(interior_o._last_entropy)
        else:
            S0 = jnp.asarray(solver._S0)

        # Time interval
        t_start = solver.parameters.solver.start_time
        t_end = solver.parameters.solver.end_time
        if t_end <= t_start:
            t_end = t_start + 1.0  # minimum 1 yr step

        # Update BC value (F_atm from atmosphere)
        bc = self._bc_jax
        if bc.outer_bc_type == 4:  # prescribed flux
            bc = BoundaryParams(
                outer_bc_type=bc.outer_bc_type,
                outer_bc_value=float(hf_row['F_atm']),
                emissivity=bc.emissivity,
                T_eq=bc.T_eq,
                inner_bc_type=bc.inner_bc_type,
                inner_bc_value=bc.inner_bc_value,
                core_density=bc.core_density,
                core_heat_capacity=bc.core_heat_capacity,
                tfac_core_avg=bc.tfac_core_avg,
            )

        # Heating (radionuclide + tidal), accumulated separately so the
        # output can report F_radio and F_tidal as distinct surface fluxes
        # rather than folding tidal heating into the radiogenic column.
        n_stag = len(S0)
        radio_np = np.zeros(n_stag)
        tidal_np = np.zeros(n_stag)
        if self._config.interior_energetics.heat_radiogenic:
            for r in solver.parameters.radionuclides:
                radio_np += r.get_heating(t_start)
        if self._config.interior_energetics.heat_tidal:
            tides = getattr(interior_o, 'tides', [0.0])
            if len(tides) == 1:
                tidal_np += tides[0]
            elif len(tides) == n_stag:
                tidal_np += np.array(tides)
        heating_np = radio_np + tidal_np
        heating = jnp.asarray(heating_np)

        # Solve. rtol/atol come from the top-level
        # interior_energetics fields.
        atol = float(self._config.interior_energetics.aragog.atol_temperature_equivalent)
        rtol = float(self._config.interior_energetics.rtol)

        log.info(
            'JAX Aragog: integrating [%.2e, %.2e] yr, N=%d',
            t_start,
            t_end,
            n_stag,
        )

        # Solver choice: 'kvaerno3' (4-stage ESDIRK, A-L stable,
        # implicit). Gives autodiff Jacobians via JAX rather than
        # scipy BDF's finite-difference estimate, which is the whole
        # point of taking the JAX path. The older 'tsit5' was
        # explicit and got stuck on the mushy-zone stiffness the
        # scipy BDF path hits (grinding on dt ~ 5 kyr). Kvaerno3's
        # JIT compile is slower than Tsit5 (~a minute) but amortises
        # across the coupling loop.
        result = solve_entropy(
            S0,
            t_start,
            t_end,
            self._eos_jax,
            self._params_jax,
            self._mesh_jax,
            bc,
            heating,
            atol=atol,
            rtol=rtol,
            # First crystallization step is extremely stiff: kvaerno3
            # needs ~1e5-1e6 substeps to cover a ~4 kyr coupling step
            # through the narrow mushy transition. The old 1e5 ceiling
            # blew out on the very first phase change. 5e6 is large
            # enough to absorb the worst transition and still fails
            # visibly if the step-size PID controller saturates.
            max_steps=5_000_000,
            method='kvaerno3',
        )

        if not result.success:
            t_now = float(hf_row.get('Time', 0.0))
            raise RuntimeError(
                f'JAX Aragog solver failed: t_final={float(result.t_final):.3e} yr, '
                f'steps={result.n_steps} at t={t_now:.3e} yr. The wrapper skips this step.'
            )

        # The source is fixed during the step. Report the rate at the accepted endpoint.
        if self._config.interior_energetics.heat_radiogenic:
            radio_np.fill(0.0)
            for r in solver.parameters.radionuclides:
                radio_np += r.get_heating(result.t_final)
        self._last_radio = radio_np
        self._last_tidal = tidal_np
        self._last_heating = radio_np + tidal_np

        # Save entropy for next step
        interior_o._last_entropy = np.asarray(result.S_final)

        # Also run numpy solver's get_state for the output contract
        # (temporarily set the numpy solver's solution to match JAX result)
        # Instead, compute output directly from JAX results
        out = self._extract_output(result, hf_row, interior_o)
        # A step aimed at an impact ends on it, so the snapshot is named like the row.
        sim_time = snap_to_impact(result.t_final, getattr(interior_o, 't_next_impact', np.inf))

        # Write NetCDF (skipped when dt_write suppresses this step)
        if write_data:
            self._write_ncdf(dirs['output'], sim_time, result)

        return sim_time, out

    def _extract_output(self, result, hf_row, interior_o):
        """Build PROTEUS helpfile dict from JAX solve result."""
        eos = self._eos_jax
        mesh = self._mesh_jax

        S = result.S_final
        P = mesh.P_stag
        T = np.asarray(eos.temperature(P, S))
        phi = np.asarray(eos.melt_fraction(P, S))
        rho = np.asarray(eos.density(P, S))
        vol = np.asarray(mesh.volume)

        T_magma = float(T[-1])
        T_core = float(T[0])
        # Temperature of the CMB basic node (index 0), distinct from the bottom cell T[0].
        S_basic = np.asarray(mesh.quantity_matrix @ jnp.asarray(S))
        T_cmb_node = float(
            np.asarray(eos.temperature(mesh.P_basic[:1], jnp.asarray(S_basic[:1])))[0]
        )
        mass = rho * vol
        # Structural mass of the solver mesh, as in EntropySolver.get_state()
        radii = np.asarray(mesh.radii_basic)[[0, -1]]
        mesh_eos = self.aragog_solver.evaluator.mesh.eos
        M_mantle = float(np.diff(mesh_eos.get_mass_within_radii(radii))[0])
        # Mass-weighted melt fraction = M_mantle_liquid / M_mantle.
        # Matches the formulation in aragog/src/aragog/solver/
        # entropy_solver.py:get_state(). Mass-weighting (not
        # volume-weighting) is required so Phi_global stays responsive in
        # mass-coordinate meshes and PROTEUS's stop / structure-update
        # logic tracks the true liquid fraction.
        Phi_global = (
            float(np.dot(phi, mass) / mass.sum()) if mass.sum() > 0.0 else float(phi.mean())
        )

        # Rheological front
        r_basic = np.asarray(mesh.radii_basic)
        phi_rheo = self._config.interior_energetics.rfront_loc
        if Phi_global > 0.99:
            rf = float(r_basic[0])
        elif Phi_global < 0.01:
            rf = float(r_basic[-1])
        else:
            phi_basic = np.asarray(mesh.quantity_matrix @ jnp.asarray(phi))
            idx = np.argmin(np.abs(phi_basic - phi_rheo))
            rf = float(r_basic[idx])
        R_outer = float(r_basic[-1])
        RF_depth = 1.0 - rf / R_outer if R_outer > 0 else 0.0

        # Compute phase properties for stored arrays, Cp_eff, and E_th.
        # Use the real EOS Cp(P, S); this matches the scipy path in
        # aragog/solver/entropy_solver.py.
        from aragog.jax.phase import evaluate_phase

        props = evaluate_phase(eos, self._params_jax, P, S)
        visc = np.asarray(props.viscosity)
        Cp_arr = np.asarray(props.heat_capacity)
        Cp_eff = float(np.sum(mass * Cp_arr)) / max(float(mass.sum()), 1.0)

        # Thermal energy: E_th = sum(mass_i * Cp_i * T_i)
        E_th = float(np.sum(mass * Cp_arr * T))

        # Heating fluxes (radiogenic and tidal), reported as separate
        # surface-equivalent fluxes [W/m^2].
        radio_np = (
            np.asarray(self._last_radio) if hasattr(self, '_last_radio') else np.zeros_like(T)
        )
        tidal_np = (
            np.asarray(self._last_tidal) if hasattr(self, '_last_tidal') else np.zeros_like(T)
        )
        area_surf = 4 * np.pi * float(r_basic[-1]) ** 2
        Q_radio = float(np.dot(radio_np, mass))
        Q_tidal = float(np.dot(tidal_np, mass))

        # Store arrays on interior_o. Radius in metres (SI), matching
        # SPIDER's convention. See aragog.py:971 for the rationale.
        interior_o.phi = phi
        interior_o.visc = visc
        interior_o.density = rho
        interior_o.radius = r_basic  # m
        interior_o.mass = mass
        interior_o.temp = T
        interior_o.temp_melt = (
            np.asarray(props.temperature)
            if self._config.interior_energetics.melt_viscosity != 'constant'
            else None
        )
        interior_o.pres = np.asarray(P)

        log.info(
            'JAX Aragog: T_surf=%.0f K, T_cmb=%.0f K, Phi=%.3f, steps=%d',
            T_magma,
            T_core,
            Phi_global,
            result.n_steps,
        )

        return {
            'M_mantle': M_mantle,
            'T_magma': T_magma,
            'Phi_global': Phi_global,
            'RF_depth': RF_depth,
            'F_int': hf_row['F_atm'],
            'M_mantle_liquid': Phi_global * M_mantle,
            'M_mantle_solid': (1.0 - Phi_global) * M_mantle,
            'Phi_global_vol': Phi_global,  # simplified (same as mass-weighted)
            'T_pot': T_magma,
            'T_cmb': T_core,
            'T_cmb_node': T_cmb_node,
            'E_th_mantle': E_th,
            'Cp_eff': Cp_eff,
            'F_radio': Q_radio / area_surf,
            'F_tidal': Q_tidal / area_surf,
            'Q_radio_W': Q_radio,
            'Q_tidal_W': Q_tidal,
        }

    def _write_ncdf(self, output_dir: str, time: float, result):
        """Write JAX solver output to NetCDF."""
        eos = self._eos_jax
        mesh = self._mesh_jax

        S = result.S_final
        P = mesh.P_stag
        T = np.asarray(eos.temperature(P, S))
        phi = np.asarray(eos.melt_fraction(P, S))
        rho = np.asarray(eos.density(P, S))

        final = os.path.join(output_dir, 'data', format_subyear_time(time) + '_int.nc')
        with atomic_target(final) as fpath, nc.Dataset(fpath, mode='w') as ds:
            ds.description = 'Aragog JAX entropy solver output'

            n_stag = len(np.asarray(S))
            n_basic = len(np.asarray(mesh.radii_basic))
            ds.createDimension('staggered', n_stag)
            ds.createDimension('basic', n_basic)

            def _add(name, data, dim, units=''):
                v = ds.createVariable(name, np.float64, (dim,))
                v[:] = np.asarray(data)
                v.units = units

            _add('entropy_s', S, 'staggered', 'J/kg/K')
            _add('temp_s', T, 'staggered', 'K')
            _add('phi_s', phi, 'staggered', '')
            _add('radius_s', np.asarray(mesh.radii_stag) / 1e3, 'staggered', 'km')
            _add('pres_s', np.asarray(P) / 1e9, 'staggered', 'GPa')
            _add('radius_b', np.asarray(mesh.radii_basic) / 1e3, 'basic', 'km')
            _add('density_s', rho, 'staggered', 'kg m-3')
            _add('mass_s', rho * np.asarray(mesh.volume), 'staggered', 'kg')

            # Viscosity (compute from phase evaluator)
            from aragog.jax.phase import evaluate_phase

            props = evaluate_phase(self._eos_jax, self._params_jax, P, S)
            _add(
                'log10visc_s',
                np.log10(np.maximum(np.asarray(props.viscosity), 1e-10)),
                'staggered',
                'Pa s',
            )

            # Heat flux and heating (recompute from full flux computation)
            from aragog.jax.phase import compute_fluxes

            flux_out = compute_fluxes(
                S,
                time,
                self._eos_jax,
                self._params_jax,
                self._mesh_jax,
                jnp.asarray(self._last_heating),
            )
            _add('Ftotal_b', np.asarray(flux_out.heat_flux), 'basic', 'W m-2')
            _add('Htotal_s', np.asarray(flux_out.heating), 'staggered', 'W kg-1')

            ds.createVariable('time', np.float64)
            ds['time'][...] = float(time)
            ds['time'].units = 'yr'

            vol = np.asarray(mesh.volume)
            ds.createVariable('phi_global', np.float64)
            ds['phi_global'][...] = float(np.dot(phi, vol) / vol.sum())
            ds.setncattr(NETCDF_DIGEST, netcdf_digest(ds))
