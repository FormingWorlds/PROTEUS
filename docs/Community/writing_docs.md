# Writing docs

This page shows how to choose, write and check a page of the PROTEUS documentation.

Write for a new MSc or PhD student who knows physics and some Python but has never used PROTEUS. Use plain English and UK spelling.

## Choose a page

Create a Markdown file in the folder under `docs/` that suits your reader.

| The reader wants to... | Folder | What to include |
|---|---|---|
| Understand a process | `Explanations/` | How it works, which results it affects and where it applies |
| Try an example | `Tutorials/` | Prerequisites, commands and expected output |
| Complete one task | `How-to/` | Steps to follow in order |
| Look up a value | `Reference/` | Settings, units, defaults and file formats |
| Assess a result | `Validation/` | The expected answer, its source and how closely the code agrees |
| Take part in the project | `Community/` | Contribution guidelines and contacts |

For example, two pages cover a crust that holds gases back in a magma ocean. The [Explanation page](../Explanations/lid_seal.md) says when this happens. In the [Tutorial](../Tutorials/lid_seal.md), you run the same planet with and without this effect.

## Write an Explanation page

1. Start with the question that the page answers.
2. Answer it in 2 or 3 sentences.
3. Say what each equation means before you write it.
4. Give one worked example if it helps.
5. End with **Where this is checked.** and a link to the Validation page.

Use the same order for a new section on an existing page. See [the full layout](CONTRIBUTING.md#new-explanation-sections).

Aim for about 2,500 words per page and 300 under each heading, without code and equations. This is a target, not a rule. Move extra detail to a page of the type that suits it, and link to that page.

## Write a Validation page

Put the page in the folder of its module, such as `docs/Validation/outgas/`, and add it to the [Validation index](../Validation/index.md#adding-a-page).

Under the heading **What this page checks**, name the part of the model and the output that depends on it. Then write one section per test:

1. **Why this check exists.** The error that the test can find.
2. **What it tests.** The setup and the expected result.
3. **How we know the right answer.** The paper, law or second code.
4. **Why it matters.** The result that depends on it.
5. The plot, as a light and a dark file.
6. **How to read the plot.** The axes, the marks and what agreement looks like.
7. The **Test details** box: Reference, Tolerance, Test id and Command.

Start from [the template](CONTRIBUTING.md#the-layout-of-each-validation-case).

## Change a Reference table

Scripts write these tables. Edit the source, run the script and commit both. A new setting also needs a line in `input/all_options.toml`.

| Table | Source | Script in `tools/` |
|---|---|---|
| Settings in `config/` | `src/proteus/config/` | `generate_config_reference.py` |
| Columns in `output.md` | `GetHelpfileKeys` in `src/proteus/utils/coupler.py` | `generate_output_reference.py` |
| `module_map.md` | The rows in the script | `generate_module_map.py` |
| `module_versions.md` | `pyproject.toml` | `generate_version_badges.py` |

The pages in `api/` show the docstrings of the code.

## Add a figure to a Tutorial

Each figure needs:

- a light and a dark file in `docs/assets/tutorials/`
- an entry in `tools/docs_figures.toml`
- both files in the page, the light one first.

```markdown
![Alt text](../assets/tutorials/my_figure.avif#only-light)
![Alt text](../assets/tutorials/my_figure_dark.avif#only-dark)
```

[Update the tutorial figures](../How-to/documentation.md#update-the-tutorial-figures) explains the drawing tool and the entry. Then run `python tools/make_docs_figures.py --check`.

## Cite a paper

Give the surname and year. Join 2 surnames with `&`. For 3 or more authors, write the first surname and "et al." instead. Add a footnote after the year where a page first cites the paper.

```markdown
Schaefer & Sasselov (2015)[^cite-schaefer2015] studied the exchange of water between the mantle and the surface.

[^cite-schaefer2015]: L. Schaefer, D. Sasselov, *[The persistence of oceans on Earth-like planets: insights from the deep-water cycle](https://doi.org/10.1088/0004-637X/801/1/40)*, The Astrophysical Journal, 801, 40, 2015. [SciX](https://scixplorer.org/abs/2015ApJ...801...40S/abstract).
```

Build the key from `cite-`, the first surname in lowercase and the year. If 2 papers get the same key, add `a` and `b` to the year in the key and in the text. Put the footnote texts at the end of the page. List all authors and link the title to the digital object identifier (DOI). Link the paper on [SciX](https://scixplorer.org), a search engine for papers.

## Preview your page

Add the title and path under `nav` in `mkdocs.yml`:

```yaml
      - Writing docs: Community/writing_docs.md
```

In your PROTEUS environment, run these commands from the repository root. Then open the address that the terminal shows.

```console
pip install -e '.[docs]'
zensical serve
```

[Documentation development](../How-to/documentation.md#local-development) covers a busy port and a remote server.

## Before you submit

1. Define each abbreviation and symbol at first use. Give units.
2. Run all Tutorial commands and compare the output.
3. Check each citation against the paper.
4. View each plot in light and dark mode, and give it alternative text.
5. Run `zensical build --clean --strict`. It fails on a link to a missing page or heading.
6. Look in the preview for what this build does not find: missing images, wrong `nav` paths and footnotes without text.
