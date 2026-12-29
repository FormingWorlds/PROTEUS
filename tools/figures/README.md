# Documentation figure sources

## Initial mantle profiles

Run `python -m tools.figures.start_options` from the repository root with the
PALEOS tables in `FWL_DATA`. The script writes `docs/assets/start_options.avif`
and `docs/assets/start_options_dark.avif`. For the three starts at 3000 K
(`isothermal`, `linear` and `adiabatic`), the script also reports the changes in
radius and interior mass when Zalmoxis uses the initial Aragog temperatures at zero time.
The coupled example in the guide requires a separate run.

## Code-architecture diagram

`docs/assets/proteus_architecture.svg` and its dark counterpart are generated
from `arch_final.json`, which holds every shape, edge, label and link of the
diagram in one coordinate model. `gen_tikz.py` renders that model to a
standalone TikZ document, once per colour mode; `add_svg_links.py` re-attaches
the clickable regions, which the PDF-to-SVG conversion does not carry over.

Rebuild both variants with:

```bash
bash tools/figures/build_architecture.sh
```

The model is the single source for both modes. Neutral colours (text, hairlines,
surfaces) are mapped per mode in `gen_tikz.py`; the domain hues are identical in
both, and each label takes the ink that contrasts with the surface it sits on.
Label positions are stored as measured baselines, so the line breaking is fixed
in the model rather than left to the typesetter.

### Updating from draw.io

Edit the diagram in draw.io, export it as SVG (File > Export as > SVG, "Embed
images" on), then regenerate the model and rebuild:

```bash
python3 tools/figures/extract_drawio.py path/to/export.svg tools/figures/arch_final.json \
    --logo-dark path/to/dark_logo.png
bash tools/figures/build_architecture.sh
```

`extract_drawio.py` measures the labels in headless Chromium (Playwright), so
line breaks match draw.io. A shape in a new colour needs an entry in its
`PALETTE` (and, for a neutral, in `DARK_MAP` in `gen_tikz.py`). It overwrites
the logos in `img/` with the ones in the export. Do not commit the export to
`docs/assets/`.

### Editing the model by hand

To change the diagram without draw.io, edit `arch_final.json`:

- shapes are `rect` (rounded rectangles, `rx` is the corner radius) and `path`
  (hexagons, the decision rhombus, the archive parallelogram, and every edge),
  in the SVG coordinate system with y increasing downwards;
- `text` items carry one entry per line in `mlines`, with the line box the label
  occupies and the ink colour of its light-mode form;
- `href` on any item makes it clickable, both in the PDF and in the SVG;
- `cell` groups the primitives that belong to one diagram element.

A label's baseline is `top + BASELINE_K[size] * size`, so to place a new one,
set `top` to `anchor - 7.3` for a single 13 px line centred on `anchor`, or to
`anchor - 5.5` for a 10 px line; a two-line 13 px label puts its lines at
`anchor - 14.5` and `anchor + 1.09`. `bottom` is `top + 1.2 * size`. For a
centred label only the midpoint of `left` and `right` is used for placement, so
those two can span the shape the label sits in. Alignment comes from `align`
(`center`, `left` or `right`), which decides whether the line is anchored by its
midpoint or by an edge.

Colours are written in their light-mode form. `gen_tikz.py` maps the neutrals
for the dark variant and leaves the domain hues alone. A label's ink follows the
surface underneath it: on a chip whose colour is the same in both modes it keeps
the ink given here, and only a label whose surface changes between modes has its
ink recomputed by contrast.

### Code links

A link into the code names its target instead of a line, so it survives edits:

```
https://github.com/FormingWorlds/PROTEUS/blob/main/src/proteus/proteus.py#interior
```

The part after `#` is a function, class or method (`Proteus.start`), the slug of
a section banner (`############### ORBIT AND TIDES` is `#orbit-and-tides`) or,
with the prefix `comment:`, the slug of another comment (`# Run offline
chemistry` is `#comment:run-offline-chemistry`), and must match exactly once. A
target without the prefix never matches an ordinary comment, so renaming a
banner fails the check instead of moving the link to a comment of that name.
Links to a file under `blob/main` must name a file that exists; `tree/` links
are not checked.

- The docs deploy runs `code_links.py --deploy`, which turns each target into a
  `#L<n>` link on `main`. A target that no longer resolves loses its link, with
  a warning.
- PR CI runs `code_links.py --check`, which fails on a target that no longer
  resolves, a link to a file that does not exist, a hard-coded `#L` anchor, or
  an SVG whose `data-target` links differ from `arch_final.json`. Renaming a
  linked function or banner means updating the link in draw.io, in
  `arch_final.json` and in the `data-target` of both SVGs.
- `code_links.py` without options refreshes the lines in the committed SVGs from
  `origin/main`.

## Module schematic

`docs/assets/proteus_modules_schematic.svg` and its dark counterpart are drawn
in draw.io, with the editable diagram embedded in each file. Their labels are
native SVG text, so every renderer shows them, not only browsers. After
exporting both variants (File > Export as > SVG, "Embed images" and "Include a
copy of my diagram" on), convert the labels:

```bash
python3 tools/figures/svg_labels_to_text.py docs/assets/proteus_modules_schematic.svg
python3 tools/figures/svg_labels_to_text.py docs/assets/proteus_modules_schematic_darkmode.svg
```

The script needs Playwright and Arial or a font with Arial's widths (Liberation
Sans, Arimo, Nimbus Sans); otherwise labels wrap differently than in draw.io.

## Lid coupling schematic

`docs/assets/lid_coupling_schematic.svg` and its dark counterpart, shown on
`docs/Explanations/lid_coupling.md`, are drawn by `lid_coupling_schematic.py`
with matplotlib and the proteus-mpl fonts; all text is stored as paths. Rebuild
both variants, or check that the stored files match a fresh render, with:

```bash
python tools/figures/lid_coupling_schematic.py
python tools/figures/lid_coupling_schematic.py --check
```

`--check` compares bytes, so it holds only with the same matplotlib and
proteus-mpl as the stored files. The script loads Instrument Sans and Spline Sans
Mono from the font files of proteus-mpl, and stops when one is missing; the
symbols use the DejaVu Sans of matplotlib (mathtext).

## Redox schematics

`docs/assets/redox/redox_domain.svg` and `redox_flow.svg`, with their `_dark`
counterparts, shown on `docs/Explanations/redox.md`, are drawn by
`redox_schematics.py` in the same way as the lid coupling schematic: matplotlib,
the proteus-mpl fonts, all text stored as paths. Rebuild the four files, or check
them against a fresh render, with:

```bash
python tools/figures/redox_schematics.py
python tools/figures/redox_schematics.py --check
```

`--png DIR` also writes PNG previews. The flow figure follows
`update_melt_redox` in `src/proteus/interior_chem/redox.py`; change both together.
