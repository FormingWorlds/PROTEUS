# The escape rate over a long step

This tutorial shows how much gas a planet loses when the escape rate changes within a step, and what `escape.step_rate = "mean"` changes.
You run the same planet 3 times: with short steps as the reference, with long steps and the end rate, and with long steps and the mean rate.
Then you compare the escaped mass and check by hand which rate one step used.

A young star fades, so its X-ray and extreme ultraviolet flux (XUV flux) falls while a step runs, and the escape rate falls with it.
A step that takes its loss from the rate at its end then loses too little.
[The escape rate over a step](../Explanations/outgas.md#the-escape-rate-over-a-step) explains the 2 rules.

## Prerequisites

- PROTEUS installed with `bash install.sh` (see the [installation guide](../How-to/installation.md)), and its environment active (`conda activate proteus`).
- `FWL_DATA` set, with the solar spectrum and the stellar tracks (`proteus get stellar`).
- `tomlkit` and `matplotlib`; both come with `pip install -e ".[develop]"`.

Run the commands from the PROTEUS folder. Run the Python blocks in one Python session, in the order of the steps.
The 3 runs take a few minutes on one core.

## Step 1: the configuration

The configuration is `input/tutorials/tutorial_escape_step_rate.toml`.
An Earth-mass planet at 0.5 AU orbits a Sun that is 50 Myr old at the start.
MORS gives the XUV flux of the star, and ZEPHYRUS gives the energy-limited escape rate. All other modules are the simple dummy ones.
The parts that matter here are:

```toml
[params.dt]
    method  = "maximum"          # ask for the longest step
    maximum = 2.0e7              # length of this step [yr]

[escape]
    module    = "zephyrus"
    step_rate = "mean"
    [escape.zephyrus]
        scheme = "el"            # energy-limited escape
```

The heat capacity of the mantle is a million times too large on purpose. The mantle then stays molten, and the star causes almost the whole change of the escape rate (step 3 checks this). On a planet that cools, the atmosphere changes too, and the mean rate can be the worse choice ([the delay of the atmosphere](../Explanations/outgas.md#the-delay-of-the-atmosphere)).

## Step 2: run the planet 3 times

The block writes the 2 other configurations, one with the end rate and one with steps of 1 Myr as the reference:

```python
import tomlkit

def variant(name, rate, step):
    """Write a copy of the tutorial configuration with its own rate rule and step [yr]."""
    cfg = tomlkit.parse(open('input/tutorials/tutorial_escape_step_rate.toml').read())
    cfg['params']['out']['path'] = name
    cfg['escape']['step_rate'] = rate
    for key in ('initial', 'minimum', 'maximum'):
        cfg['params']['dt'][key] = step
    open(f'input/tutorials/{name}.toml', 'w').write(tomlkit.dumps(cfg))

variant('tutorial_escape_end', 'end', 2.0e7)
variant('tutorial_escape_fine', 'mean', 1.0e6)
```

```console
proteus start --offline -c input/tutorials/tutorial_escape_step_rate.toml
proteus start --offline -c input/tutorials/tutorial_escape_end.toml
proteus start --offline -c input/tutorials/tutorial_escape_fine.toml
```

The outputs go to `output/tutorial_escape_mean/`, `output/tutorial_escape_end/` and `output/tutorial_escape_fine/`.

## Step 3: compare the escaped mass

The first step with escape has no rate at its start, so both rules use the end rate there.
The comparison therefore starts after that step, at 40 Myr. The runs do not write their rows at exactly the same times, so `lost` interpolates between the rows:

```python
import numpy as np
import pandas as pd

runs = {n: pd.read_csv(f'output/tutorial_escape_{n}/runtime_helpfile.csv', sep='\t')
        for n in ('fine', 'end', 'mean')}

def lost(run, start=4.0e7, stop=2.0e8):
    """Mass that escaped between 2 times [kg]."""
    return np.diff(np.interp([start, stop], run['Time'], run['esc_kg_cumulative']))[0]

for name, run in runs.items():
    print(f"{name:5s} {lost(run):.4e} kg, {100 * (lost(run) / lost(runs['fine']) - 1):+.2f} %")
```

```text
fine  9.4455e+20 kg, +0.00 %
end   9.2740e+20 kg, -1.82 %
mean  9.4739e+20 kg, +0.30 %
```

The first line is the reference with steps of 1 Myr. Steps this short make the choice of the rule small. Step 6 shows how to check this.
With steps of 20 Myr, the end rate loses 1.8 % too little and the mean rate 0.3 % too much.
The mean loses too much because the rate falls on a curve that lies below the straight line between the 2 rates.

The energy-limited rate is proportional to the XUV flux of the star. The rate divided by this flux therefore shows what the planet and its atmosphere change.
This code compares the smallest and the largest value of each between 40 and 205 Myr:

```python
run = runs['mean'][runs['mean']['Time'].between(4.0e7, 2.05e8)]
flux, planet = run['F_xuv'], run['esc_rate_total'] / run['F_xuv']
print(f"star {100 * (flux.min() / flux.max() - 1):.0f} %, planet {100 * (planet.max() / planet.min() - 1):.1f} %")
```

```text
star -28 %, planet 0.6 %
```

The smallest flux is 28 % below the largest one, and the rate per flux varies by only 0.6 %, so here the star sets the change of the rate.

## Step 4: check one step by hand

The column `esc_rate_total` holds the rate at the end of each step, and `esc_step_kg` the mass that the step lost.
The column `esc_rate_state` is 1 on the rows that have a rate of an atmosphere in exchange with the molten mantle:

```python
year = 365.25 * 24 * 3600  # [s]
for name in ('end', 'mean'):
    run = runs[name]
    k = int(np.flatnonzero(run['esc_rate_state'] == 1)[1])   # the second step with escape
    before, now = run.iloc[k - 1], run.iloc[k]
    dt = (now['Time'] - before['Time']) * year
    used = now['esc_step_kg'] / dt
    print(f"{name}: start {before['esc_rate_total']:.0f}, end {now['esc_rate_total']:.0f}, used {used:.0f} kg/s")
```

```text
end: start 223131, end 208124, used 208124 kg/s
mean: start 223131, end 208124, used 215627 kg/s
```

## Step 5: plot how the error grows

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(7.5, 4))
for name, marker in (('end', 'o'), ('mean', 's')):
    times = runs[name]['Time'][runs[name]['Time'] > 5.0e7]
    error = [lost(runs[name], stop=t) - lost(runs['fine'], stop=t) for t in times]
    ax.plot(times / 1e6, error, marker=marker, label=name)
ax.axhline(0.0, ls=':', color='grey')
ax.set_xlabel('Time [Myr]')
ax.set_ylabel('Escaped mass minus the reference [kg]')
ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0))
fig.tight_layout()
fig.savefig('output/tutorial_escape_mean/error.png', dpi=150)
```

The error of the end rate grows with every step, because the star fades all the time.
The error of the mean rate comes mostly from the first step, from 40 to 60 Myr: the star fades fast in the first half of this step and hardly in the second half.

## Step 6: try it yourself

- Check the reference: write a 4th configuration with `variant('tutorial_escape_fine_end', 'end', 1.0e6)`, run it, add `'fine_end'` to the names in `runs` and repeat step 3. The end rate loses 0.11 % less.
- Set the step to 1.0e7 yr with both rules. The error of the end rate falls to 1.0 %, about half. The error of the mean rate falls to 0.08 %, about a quarter.
- Set `scheme = "dispatcher"` in `[escape.zephyrus]`, together with `reservoir = "pxuv"` in `[escape]`. The other escape scheme, `"el"`, does not accept this reservoir. Each element then has its own mean rate. The dispatcher is another escape model, so make its own reference with short steps.
- Add a giant impact (see [Giant impacts with a partial re-melt](giant_impact_remelt.md)). The step that ends with the impact uses the end rate alone.
