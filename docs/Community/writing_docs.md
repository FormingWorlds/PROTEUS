# Writing docs

Write for a new MSc or PhD student who knows physics and some Python but has never used PROTEUS. Use plain English. Start with the reader's question. For example, can gases still reach the atmosphere once a crust forms over a magma ocean?

## Choose a page

Create a Markdown file in the folder under `docs/` that suits the task.

| The reader wants to... | Folder | What to include |
|---|---|---|
| Understand a process | `Explanations/` | How it works, which results it affects and where it applies |
| Try an example | `Tutorials/` | Prerequisites, commands and expected output |
| Complete one task | `How-to/` | Steps to follow in order |
| Look up a value | `Reference/` | Parameter tables, units, defaults, file formats and function descriptions |
| Assess a result | `Validation/` | The expected answer, its source and how closely the code agrees |
| Contribute to PROTEUS | `Community/` | Advice for contributors |

The [explanation of the lid seal](../Explanations/lid_seal.md) answers the question about gases before the first equation. It explains when the crust seals the magma ocean and when the seal opens again.

In the [companion tutorial](../Tutorials/lid_seal.md), you run the same planet with and without the seal. A short Python example identifies the first row in the output where the seal is closed.

## Keep the explanation short

Open a new Explanation section with a question. Answer it in 2 or 3 sentences. Explain each equation before you write it. Give one worked example if it helps. The contributing guide has [the full layout](CONTRIBUTING.md#new-explanation-sections).

Aim for at most **2,500 words per Explanation page** and **300 words under each heading**. Count prose only. Leave out code, equations, footnote definitions, HTML comments and table separators.

Do not delete extra detail. Move it to the page type that suits it and link to it. For example, an Explanation page says how crust thickness affects the seal and links to the settings in Reference. If you need more space, say why in the pull request.

End each new section with **Where this is checked.** and a link to the Validation case.

On the Validation page, explain which error each test can detect and which output it affects. Describe how to read the plot and what agreement looks like. Keep the source, tolerance, test identifier and command in the **Test details** box. See the [case layout](CONTRIBUTING.md#the-layout-of-each-validation-case).

## Cite a paper

Give the surname and year. Join 2 surnames with `&`. For 3 or more authors, use the first surname followed by `et al.` Place a footnote immediately after the year on the first mention of each paper per page.

```markdown
Schaefer & Sasselov (2015)[^cite-schaefer2015] studied the exchange of water between the mantle and the surface.

[^cite-schaefer2015]: L. Schaefer, D. Sasselov, *[The persistence of oceans on Earth-like planets: insights from the deep-water cycle](https://doi.org/10.1088/0004-637X/801/1/40)*, The Astrophysical Journal, 801, 40, 2015. [SciX](https://scixplorer.org/abs/2015ApJ...801...40S/abstract).
```

Build the key from `cite-`, the first author's surname in lowercase and the year. Put each definition on its own line at the end of the page. List all authors and link the italic title to the DOI. Give the journal, volume, pages or article number, and year. If the paper is on [SciX](https://scixplorer.org), a search engine for scientific papers, add that link too.

## Preview your page

Add the title and path under `nav` in `mkdocs.yml`. Match the indentation of nearby entries. Use a path relative to `docs/`, as in this page's entry.

```yaml
      - Writing docs: Community/writing_docs.md
```

Run these commands in your PROTEUS environment from the repository root.

```console
pip install -e '.[docs]'
zensical serve
```

Copy the address from the terminal into your browser. Find your page in the menu.

## Before you submit

1. Define each abbreviation and symbol at first use. Give units for physical quantities.
2. For a tutorial, run the commands in order and compare the output with the page.
3. Check each citation against the paper.
4. Follow the links, including links to any headings you changed.
5. Check the equations and code blocks in the preview.
6. View plots in light and dark mode. The icon to the left of the search box switches between them. Give each plot alternative text that describes it.
7. Run `zensical build --clean --strict` from the repository root. It fails if a link points to a page or heading that does not exist. It does not check image paths.
