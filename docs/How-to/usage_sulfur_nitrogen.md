# Run a planet with much sulfur or nitrogen

Sulfur and nitrogen that dissolve in a reduced magma ocean set oxygen free from the silicate, and take it back when the mantle freezes. [Oxygen from sulfur and nitrogen in the melt](../Explanations/melt_oxygen.md) explains why, and the [tutorial](../Tutorials/melt_oxygen.md) runs an example. This page says how to choose the setting, what to read in the output, and what to do when a run warns or stops.

## Choose the setting

```toml
[outgas.calliope]
    melt_oxygen = "sulfide_nitride"   # none | sulfide | sulfide_nitride
```

- `"sulfide_nitride"` (the default): 1 O per S and 1.5 O per nitride N of the melt. Use it unless you have a reason not to.
- `"sulfide"`: 1 O per S alone.
- `"none"`: no oxygen from the silicate. Use it to compare with a run that was made without these terms, or with the [lid seal](usage_lid_seal.md), which needs it.

The setting acts on a run with `outgas.module = "calliope"` and `planet.fO2_source = "from_O_budget"`, both of which are defaults. With atmodeller or the dummy outgassing it changes nothing. With a fixed oxygen fugacity fO$_2$ (`"user_constant"` or `"from_mantle_redox"`) it changes the oxygen columns and the planet mass, and the gas only a little through them.

It needs a CALLIOPE release that has the setting. A run with an older CALLIOPE stops at the first solve, and the message gives the command to update.

## Does it matter for my planet?

Divide `O_kg_seed_from_silicate` by `O_kg_seed`, from any row of the output file `runtime_helpfile.csv`. This is the oxygen that the silicate gave at the start, against the oxygen of all volatiles. The table compares this ratio with the change of fO$_2$ that the terms make at 1 % melt, in dex (log$_{10}$ units), for the 40 planets of the [Explanation page](../Explanations/melt_oxygen.md):

| Ratio | Planets | Median change \[dex\] | Range \[dex\] |
|---|---|---|---|
| below 0.01 | 15 | &minus;0.01 | &minus;0.21 to 0.00 |
| 0.01 to 0.1 | 12 | &minus;0.08 | &minus;0.69 to &minus;0.01 |
| 0.1 to 1 | 4 | &minus;0.7 | &minus;3.9 to &minus;0.4 |
| above 1 | 9 | &minus;3.9 | &minus;8.1 to &minus;1.3 |

A negative change means a more reduced gas at the end than without the terms.

A ratio above 1 is possible: the oxygen budget is then below 0 ([why](../Explanations/melt_oxygen.md#budget)).

## Read the output { #output }

These columns follow the oxygen and the state of the melt ([full list](../Reference/output.md)):

- `O_kg_total` \[kg\]: the oxygen of the volatiles, whether it came from the silicate or not.
- `O_kg_from_silicate` \[kg\]: the oxygen that the silicate gave up. `O_kg_total` less this mass is the oxygen budget, which changes by escape and impacts alone.
- `O_kg_from_silicate_trapped` \[kg\]: the part of `O_kg_from_silicate` that belongs to trapped melt.
- `N_kg_nitride` and `N_kg_nitride_trapped` \[kg\]: the nitrogen that is nitride, in the melt and in the trapped melt.
- `O_kg_seed` and `O_kg_seed_from_silicate` \[kg\]: the first 2 masses at the start offset.
- `S_ppmw_melt`, `S_ppmw_limit`, `N_ppmw_melt` and `N_ppmw_limit` \[ppmw, parts per million of the melt by weight\]: the content of the melt and the most it can hold.
- `melt_overfull` \[1\]: 1 where one of the 2 contents is above its limit.
- `gas_melt_exchange_ended` \[1\]: 1 where the gas no longer exchanges with the melt ([below](#exchange-ended)).

To sum the masses of a planet, take `O_kg_from_silicate` off once. The rock mass `M_int` still holds this oxygen. `M_dissolved_target` is what `M_int` holds of the volatiles, 0 with a dry mantle:

```python
volatiles = sum(run[f'{e}_kg_total'] for e in 'HCNSO') - run['O_kg_from_silicate']
planet = run['M_int'] - run['M_dissolved_target'] + volatiles  # plus the noble gases, if any
```

## The run warns that the melt is overfull { #overfull }

CALLIOPE logs 1 warning for sulfur and 1 for nitrogen when the melt first holds more than its limit. The run goes on. In the marked rows a real melt would form a separate sulfide or nitride, which CALLIOPE does not have. The number of oxygen atoms is still right, but the split of the sulfur or nitrogen between gas and mantle is not.

- Mark these rows in a plot, for example `run[run['melt_overfull'] == 1]`.
- Do not draw conclusions from the pressures of the sulfur or nitrogen gases in them.
- Most planets reach this state only at the end, when little melt is left. If your question ends before that, stop the run at a higher melt fraction with `params.stop.solid.phi_crit`.

## The gas no longer exchanges with the melt { #exchange-ended }

With `outgas.trap_mode = "layers"`, 2 columns describe the melt. `Phi_global` is the melt fraction of the whole mantle, and `trap_Phi_ocean` is the part in the ocean, the free melt that exchanges gas. The rest is pore melt between crystals. If only pore melt is left, there may be no gas that holds the oxygen budget. PROTEUS then writes `gas_melt_exchange_ended = 1` and goes on with the gas it has.

- Read `fO2_shift_IW_derived` on those rows as the last value from equilibrium.
- Escape still changes the atmosphere.
- The mark goes back to 0 when an ocean forms again, or when a giant impact melts rock or changes the volatiles.

[When the last melt is gone](../Explanations/melt_oxygen.md#last-melt) gives the reason.

## The run stops { #stops }

**"… the planet lacks … kg of O".** The sulfur and nitrogen that leave the melt take back more oxygen than the volatiles hold. The message says at which melt this happens:

- *"With no melt in exchange with the gas"*: the mantle is solid. If your question ends before that, stop the run earlier with `params.stop.solid.phi_crit`. With `outgas.trap_mode = "layers"` the run goes on with the gas alone. That setting changes the trapping model of the whole run, so choose it for its physics.
- *"With all S and N in the melt"*: escape or an impact took more oxygen than the planet can lose. Look at the loss of the last rows.
- *"With the melt of this solve"*: the volatiles hold nearly no oxygen, less than the error that the solver accepts. Set a lower `outgas.solver_rtol`.

`melt_oxygen = "none"` removes the stop, but it also leaves out the oxygen from the silicate.

**"… was made with outgas.calliope.melt_oxygen = …".** A resumed run keeps the setting it started with, because the oxygen columns of the file rest on it. Set the value that the message gives. PROTEUS reads the setting from `init_coupler.toml` of the run. If that file is damaged or does not have the key, PROTEUS finds the settings that fit the rows of `runtime_helpfile.csv`. A run whose output has no `O_kg_from_silicate` fits `"none"` alone, so set `melt_oxygen = "none"` to continue it. For another setting, start a new run.

**"… the oxygen of the rows fits none of its values".** The settings file of the run is damaged and the rows do not hold together either. Start a new run.

**"The O from the silicate is not that of the dissolved and trapped S and N".** This check on every row found a step that moved sulfur or nitrogen without its oxygen. After a giant impact on a mantle that stays solid, the gas can hold [too little oxygen for the silicate of the impactor](../Explanations/melt_oxygen.md). `accretion.remelt = "full"` or `accretion.impactor_volatiles = "dry"` avoids this. In every other case it is a fault in the code, not in your configuration. Please [report it](https://github.com/FormingWorlds/PROTEUS/issues) with the configuration file and the log.
