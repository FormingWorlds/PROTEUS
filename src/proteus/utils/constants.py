# Physical, numerical, etc constants
from __future__ import annotations

L_sun = 3.828e26  # W, IAU definition
R_sun = 6.957e8  # m
R_sun_cm = 100 * R_sun  # cm
M_sun = 1.988416e30  # kg
AU = 1.495978707e11  # m
AU_cm = AU * 100.0  # cm
M_earth = 5.972e24  # kg
R_earth = 6.335439e6  # m
R_core_earth = 3485000.0  # m
M_core_earth = 1.94e24  # kg

# Fei et al. (2021, Nat. Commun. 12, 876) MgSiO3 melting curve is calibrated to
# ~500 GPa. Above this pressure the high-pressure power-law liquidus branch is
# an extrapolation, so a superheat margin evaluated there is uncertain.
FEI2021_LIQUIDUS_P_CALIB_PA = 500e9  # Pa
# EOS name prefixes of the PALEOS family. The mantle EOS is matched to derive
# the solidus from mushy_zone_factor; the config validator matches the core
# and ice-layer EOS too.
PALEOS_EOS_PREFIXES = ('PALEOS:', 'PALEOS-2phase:', 'PALEOS-API:', 'PALEOS-API-2phase:')
# Temperature-dependent silicate EOS whose energetics read melting_dir and the WB P-S set.
TDEP_EOS_PREFIXES = ('WolfBower2018', 'RTPress100TPa')
# Zalmoxis EOS component of each dissolved volatile species that has a table.
VOLATILE_EOS_MAP = {'H2O': 'PALEOS:H2O', 'H2': 'Chabrier:H'}
# PALEOS keys of the Zalmoxis material registry (load_zalmoxis_material_dictionaries).
PALEOS_REGISTRY_KEYS = frozenset(
    {
        'PALEOS:iron',
        'PALEOS:MgSiO3',
        'PALEOS:H2O',
        'PALEOS-2phase:MgSiO3',
        'PALEOS-2phase:MgSiO3-highres',
        'PALEOS-API:iron',
        'PALEOS-API:MgSiO3',
        'PALEOS-API:H2O',
        'PALEOS-API-2phase:MgSiO3',
    }
)

mol = 6.02214076e23  # mol definition

# Earth heat flux, globally averaged [W m-2]
# https://se.copernicus.org/articles/1/5/2010/
F_earth = 47.2e12 / (4 * 3.141 * R_earth * R_earth)

# Io radius [m] and tidal heat flux [W m-2]
R_io = 1.82149e6  # https://ssd.jpl.nasa.gov/sats/phys_par/#refs
F_io = 2.24  # https://www.nature.com/articles/nature08108

# https://nssdc.gsfc.nasa.gov/planetary/factsheet/
M_jupiter = 1.898e27  # kg
R_jupiter = 1.42984e8 / 2  # m

# Time constants
secs_per_minute = 60.0
secs_per_hour = secs_per_minute * 60.0
secs_per_day = secs_per_hour * 24.0
secs_per_year = secs_per_day * 365.25

# Values from Pierrehumbert (2010) workbook
const_R = 8.31446261815324  # Gas constant [J K−1 mol−1]
const_h = 6.626075540e-34  # Planck's constant
const_c = 2.99792458e8  # Speed of light
const_k = 1.38065812e-23  # Boltzman thermodynamic constant
const_sigma = 5.67051196e-8  # Stefan-Boltzman constant
const_G = 6.67428e-11  # Gravitational constant (2006 measurements)
const_Nav = 6.02214076e23  # Avogadro's constant [mol-1]
const_mp = 1.6726231e-27  # Proton mass [kg]
B_ein = 2.5

# CODATA electron rest mass, expressed as a molar mass [g mol-1]; not an
# element, so it doesn't belong in element_mmw.
electron_molar_mass = 5.4858e-4

# Supported volatiles
vol_list = ['H2O', 'CO2', 'O2', 'H2', 'CH4', 'CO', 'N2', 'NH3', 'S2', 'SO2', 'H2S']

# Gases VULCAN can condense (it has their saturation pressure and growth rate),
# with the bulk density of their condensate particles [g cm-3].
CHEM_CONDENSATE_DENSITY = {
    'C': 2.26,  # graphite
    'H2O': 1.0,  # liquid water, VULCAN's own value
    'H2SO4': 1.83,  # liquid sulfuric acid
    'NH3': 0.82,  # ammonia ice
    'S2': 2.07,  # orthorhombic sulfur
    'S8': 2.07,  # orthorhombic sulfur
}

# Supported vapours
vap_list = [
    'SiO',
    'SiO2',
    'Si',
    'Na',
    'K',
    'Ti',
    'TiO',
    'TiO2',
    'Mg',
    'MgO',
    'Al',
    'HAlO2',
    'SiH',
    'SiH4',
    'Fe',
    'FeO',
    'FeO2H2',
    'CaO',
    'NaOH',
    'Ca',
    'KOH',
    'V',
    'Mg2',
    'VO',
    'AlO',
    'Na2',
    'NaO',
]

prt_gases = [
    'C2H2',
    'C2H4',
    'CH4',
    'CO',
    'CO2',
    'H2',
    'H2O',
    'H2S',
    'HCN',
    'NH3',
    'O',
    'O2',
    'O3',
    'OH',
    'SH',
    'Si',
    'Si_+',
    'SiO',
    'SiO2',
    'SO2',
]
prt_rayleigh_species = ['H2', 'He', 'H']
prt_cia_species = [
    'CO2--CO2',
    'H2--H2',
    'H2--He',
    'H2O--H2O',
    'H2O--N2',
    'N2--H2',
    'N2--He',
    'N2--N2',
    'N2--O2',
    'O2--O2',
]
prt_ignored_gases = {'e-', 'MMW', 'nabla_ad'}

# Noble gases. They are full members of both gas_list and element_list.
# They are tracked in the helpfile and the whole-planet mass balance.
noble_gases = ['He', 'Ne', 'Ar', 'Kr', 'Xe']

# Construct gas list from all three sources (with duplicates removed)
gas_list = list(dict.fromkeys(vol_list + noble_gases + vap_list))

# Gases except rock vapours - tracked separately in M_vaps.
vol_gas_list = [s for s in gas_list if s not in vap_list]

# Species with a CALLIOPE solubility law; the others do not dissolve in the melt
soluble_gases = ['H2O', 'CO2', 'CO', 'CH4', 'N2', 'S2', *noble_gases]

# Supported elements: volatiles, rock-forming elements, noble gases (above)
vol_element_list = ['H', 'O', 'C', 'N', 'S']
vap_element_list = ['Si', 'Mg', 'Fe', 'Na', 'Al', 'Ti', 'Ca', 'K', 'V']

# Construct element list from all three sources (with duplicates removed)
element_list = list(dict.fromkeys(vol_element_list + vap_element_list + noble_gases))

# Condensates the atmodeller outgassing module includes, by Hill formula
condensate_names = {'C': 'Graphite', 'S': 'Sulfur', 'H2O': 'Water', 'H2O4S': 'Sulfuric acid'}

# Condensate densities [kg m-3]
condensate_density = {
    # https://material-properties.org/graphite-density-strength-hardness-melting-point/
    'C': 2260.0,
    # https://en.wikipedia.org/wiki/Sulfur?useskin=vector
    'S': 2070.0,
    # STP density of water [kg m-3]
    'H2O': 1000.0,
    # https://www.engineeringtoolbox.com/indsulfuric-acid-density-d_2163.html
    'H2O4S': 1792.2,
}

# Condensate thermal conductivities [W m-1 K-1]
condensate_conductivity = {
    # polycrystalline graphite, https://www.eastcarb.com/graphite-thermal-conductivity/
    'C': 100.0,
    # https://material-properties.org/Sulfur-thermal-properties-melting-point-thermal-conductivity-expansion/
    'S': 0.269,
    # https://www.engineeringtoolbox.com/thermal-conductivity-liquids-d_1260.html
    'H2O': 0.609,
    'H2O4S': 0.3,
}

# Activity at and above which a condensate counts as saturated (stable) [1]
CONDENSATE_SATURATED_ACTIVITY = 0.999

# Condensed mass above which a condensate carries a real layer [kg]. Below saturation the
# solver reports only a floor of order 1e-6 kg; a larger mass at lower activity is a layer
# held by outgas.prevent_desaturation.
CONDENSATE_HELD_MASS_KG = 1.0

# Thermal resistance of the condensed stack below which it is negligible and the surface
# stays fixed [m2 K W-1]; the skin then lowers T_surf by F * 1e-5 K, about 1 K at 1e5 W m-2.
SKIN_RESISTANCE_MIN = 1.0e-5

# Liquid MgSiO3 at the magma surface, for the layer thickness from convection: the PALEOS table
# at 0.01 to 5 GPa and 2500 to 3000 K, rounded.
SURFACE_MELT_DENSITY = 2400.0  # [kg m-3]
SURFACE_MELT_HEAT_CAPACITY = 2400.0  # [J kg-1 K-1]
SURFACE_MELT_EXPANSIVITY = 7.0e-5  # [K-1]

# Smallest heat loss in the layer thickness from convection [W m-2]. The law has no value for a
# planet that gains heat; the thickness goes as the heat loss to the power -1/4.
SURFACE_LAYER_FLUX_MIN = 100.0

# Molar masses of elements [kg mol-1], from https://iupac.qmul.ac.uk/AtWt/
element_mmw = {
    'H': 1.008000000e-03,
    'He': 4.002000000e-03,
    'Li': 6.940000000e-03,
    'Be': 9.012000000e-03,
    'B': 1.081000000e-02,
    'C': 1.201100000e-02,
    'N': 1.400700000e-02,
    'O': 1.599900000e-02,
    'F': 1.899800000e-02,
    'Ne': 2.017970000e-02,
    'Na': 2.298900000e-02,
    'Mg': 2.430500000e-02,
    'Al': 2.698100000e-02,
    'Si': 2.808500000e-02,
    'P': 3.097300000e-02,
    'S': 3.206000000e-02,
    'Cl': 3.545000000e-02,
    'Ar': 3.995000000e-02,
    'K': 3.909830000e-02,
    'Ca': 4.007800000e-02,
    'Sc': 4.495500000e-02,
    'Ti': 4.786700000e-02,
    'V': 5.094150000e-02,
    'Cr': 5.199610000e-02,
    'Mn': 5.493800000e-02,
    'Fe': 5.584500000e-02,
    'Co': 5.893300000e-02,
    'Ni': 5.869340000e-02,
    'Cu': 6.354600000e-02,
    'Zn': 6.538000000e-02,
    'Ga': 6.972300000e-02,
    'Ge': 7.263000000e-02,
    'As': 7.492100000e-02,
    'Se': 7.897100000e-02,
    'Br': 7.990400000e-02,
    'Kr': 8.379800000e-02,
    'Rb': 8.546780000e-02,
    'Sr': 8.762000000e-02,
    'Y': 8.890500000e-02,
    'Zr': 9.122400000e-02,
    'Nb': 9.290600000e-02,
    'Mo': 9.595000000e-02,
    'Ru': 1.010700000e-01,
    'Rh': 1.029050000e-01,
    'Pd': 1.064200000e-01,
    'Ag': 1.078682000e-01,
    'Cd': 1.124140000e-01,
    'In': 1.148180000e-01,
    'Sn': 1.187100000e-01,
    'Sb': 1.217600000e-01,
    'Te': 1.276000000e-01,
    'I': 1.269040000e-01,
    'Xe': 1.312930000e-01,
    'Cs': 1.329050000e-01,
    'Ba': 1.373270000e-01,
    'La': 1.389050000e-01,
    'Ce': 1.401160000e-01,
    'Pr': 1.409070000e-01,
    'Nd': 1.442420000e-01,
    'Sm': 1.503600000e-01,
    'Eu': 1.519640000e-01,
    'Gd': 1.572500000e-01,
    'Tb': 1.589250000e-01,
    'Dy': 1.625000000e-01,
    'Ho': 1.649300000e-01,
    'Er': 1.672590000e-01,
    'Tm': 1.689340000e-01,
    'Yb': 1.730450000e-01,
    'Lu': 1.749668000e-01,
    'Hf': 1.784860000e-01,
    'Ta': 1.809470000e-01,
    'W': 1.838400000e-01,
    'Re': 1.862070000e-01,
    'Os': 1.902300000e-01,
    'Ir': 1.922170000e-01,
    'Pt': 1.950840000e-01,
    'Au': 1.969660000e-01,
    'Hg': 2.005920000e-01,
    'Tl': 2.043800000e-01,
    'Pb': 2.072000000e-01,
    'Bi': 2.089800000e-01,
    'Th': 2.320377000e-01,
    'Pa': 2.310350000e-01,
    'U': 2.380280000e-01,
}  # noqa
## Constant from Zephyrus
ergcm2stoWm2 = 1e-3  # convert [erg s-1 cm-2] to [W m-2]
# Sun parameters
Rs = 6.957e8  # Solar radius [m]
Ms = 1.98847e30  # Solar mass [kg]
Teff_sun = 5780.0  # Effective temperature of the sun [K]
C_solar = 2.884e-4  # Solar C/H ratio
N_solar = 6.761e-5  # Solar N/H ratio
S_solar = 1.318e-5  # Solar S/H ratio

# Protosolar noble gas abundances, expressed as X/H mass ratios, derived from
# the Lodders (2003) protosolar abundances (ApJ 591:1220). These drive the
# noble gas 'solar' budget mode. They are approximate reference values (the
# neon and argon solar abundances in particular carry real uncertainty), and
# planetary bodies are depleted in noble gases by orders of magnitude relative
# to solar, so the solar mode is an upper-bound scaling rather than a
# realistic default budget.
noble_solar_mass_ratio = {
    'He': 3.79e-1,
    'Ne': 2.25e-3,
    'Ar': 1.25e-4,
    'Kr': 1.48e-7,
    'Xe': 2.32e-8,
}

# Radionuclide heat production and half-life from Ruedas (2017) via SPIDER; isotope molar
# mass [kg mol-1] from AME2020. Isotope/element mass ratios and element totals are config inputs.
radnuc_data = {
    'al26': {
        'heatprod': 0.3583,  # W/kg of 26Al
        'halflife': 0.717e6,  # yr
        'mass': 2.5986892e-2,  # kg/mol
    },
    'fe60': {
        'heatprod': 3.6579e-2,  # W/kg of 60Fe
        'halflife': 2.62e6,  # yr
        'mass': 5.9934071e-2,  # kg/mol
    },
    'k40': {
        'heatprod': 2.8761e-5,  # W/kg of 40K
        'halflife': 1.248e9,  # yr
        'mass': 3.9963998e-2,  # kg/mol
    },
    'th232': {
        'heatprod': 2.6368e-5,  # W/kg of 232Th
        'halflife': 14e9,  # yr
        'mass': 2.3203806e-1,  # kg/mol
    },
    'u235': {
        'heatprod': 5.68402e-4,  # W/kg of 235U
        'halflife': 0.704e9,  # yr
        'mass': 2.3504393e-1,  # kg/mol
    },
    'u238': {
        'heatprod': 9.4946e-5,  # W/kg of 238U
        'halflife': 4.468e9,  # yr
        'mass': 2.3805079e-1,  # kg/mol
    },
}

# Upper limit on radiogenic heating at the model start [W/kg]
RADIO_HEATING_MAX = 1.0e-4
