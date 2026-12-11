# Building a standalone Markdown research paper

A project can keep its manuscript, figures and supporting evidence together while using the standalone [paper builder](../../scripts/research_paper.py) from a pinned checkout of this repository. The [core manuscript](../manuscript/README.md) has its own release pipeline.

## Write and check a paper

Create `docs/manuscript/config.yaml`, `00_abstract.md`, numbered Markdown sections such as `01_methods.md`, and `references.bib`. Keep each two-digit prefix unique. A `README.md` can give readers the project-specific reproduction command and identify which results each fixture supports. Numbered files alone make up the text of the paper.

```yaml
title: Counting observations in two bins
author: Example Research Team
evidence:
  - examples/observations.json
variables: examples/counts.json
```

The title is required. The author can be a string or a list of names. Evidence files and the optional variables file are relative to the repository root. Variables are a flat JSON object of strings, numbers or booleans. For example, `{"OBSERVATIONS": 2}` supplies `{{OBSERVATIONS}}` in the manuscript. Regenerate evidence using the project's own scientific checks before rendering.

Use Pandoc Markdown, `[@source]` citations with corresponding BibTeX records, and captioned figures such as `![Counts observed in the two bins.](figures/counts.svg)`. Use self-contained SVG, PNG or JPEG files under the manuscript directory. Static DOI links and internal section links work in both outputs. A repository-relative evidence filename can appear as inline code in the text and in the configuration's evidence list. Each paper needs at least one figure and one citation. Standard math uses `$...$` or `$$...$$`.

## Render and verify on Linux

Checking requires Python 3.11 or newer with PyYAML and Pandoc 3 on the executable search path. The PDF build also uses XeLaTeX with the standard Pandoc template packages (including `unicode-math`), DejaVu Serif and DejaVu Sans Mono. SVG figures use the Inkscape command-line exporter for PDF. HTML embeds its figures and uses the browser's native MathML support.

From the manuscript repository, run the following with `CORE` set to the absolute path of the checkout containing the builder.

```sh
python "$CORE/scripts/research_paper.py" check --repo .
python "$CORE/scripts/research_paper.py" build --repo . --out build/paper
pdfinfo build/paper/paper.pdf
pdftotext build/paper/paper.pdf -
```

The dedicated output directory receives `paper.pdf`, `index.html` and `manifest.json` after both formats build. Open the HTML locally in a current browser. It can also be hosted below a nested path with outbound network disabled. Existing files with these three names are replaced on success.

The manifest identifies the ordered sections, citation keys, figures, recorded evidence and renderer versions. SHA-256 digests bind the actual builder, manuscript inputs and output bytes. An input digest identifies the exact data used. Independent reproduction still requires running the experiment or evidence generator described by the paper. Compare the digests with `sha256sum` when transferring artifacts.
