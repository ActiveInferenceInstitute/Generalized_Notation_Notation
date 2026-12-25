# Building a standalone Markdown research paper

A project can keep its manuscript, figures and supporting evidence together while using the standalone [paper builder](../../scripts/research_paper.py) from a pinned checkout of this repository. The [core manuscript](../manuscript/README.md) has its own release pipeline.

## Write and check a paper

Create `docs/manuscript/config.yaml`, `00_abstract.md`, numbered Markdown sections such as `01_methods.md`, and `references.bib`. Keep each two-digit prefix unique. A `README.md` can give readers the project-specific reproduction command and identify which results each fixture supports. Numbered files alone make up the text of the paper.

```yaml
title: Counting observations in two bins
author: Daniel Ari Friedman
affiliation: Active Inference Institute
orcid: "0000-0001-6232-9096"
evidence:
  - examples/observations.json
variables: examples/counts.json
```

The title is required. Use a single author name or an ordered list of coauthors. For one author, the optional `affiliation` and `orcid` fields appear on the PDF and HTML alongside the byline. The author metadata contains only names. Enter the Institute as the affiliation. Use the hyphenated ORCID with its check digit. The check validates the identifier format and checksum, without contacting the registry.

Add `doi: "10.5281/zenodo.1234567"` once the archive has reserved an identifier for the paper. It appears on the cover, at the top of the HTML, in the HTML metadata, and in `manifest.json`. Use the bare identifier without a URL. The check validates its form only, so confirm that it belongs to this paper. Leave the field out until an identifier is reserved.

Evidence files and the optional variables file are relative to the repository root. Variables are a flat JSON object of strings, numbers or booleans. For example, `{"OBSERVATIONS": 2}` supplies `{{OBSERVATIONS}}` in the manuscript. Regenerate evidence using the project's own scientific checks before rendering.

Use Pandoc Markdown, `[@source]` citations with corresponding BibTeX records, and captioned figures such as `![Counts observed in the two bins.](figures/counts.svg)`. Use self-contained SVG, PNG or JPEG files under the manuscript directory. Static DOI links and internal section links work in both outputs. A repository-relative evidence filename can appear as inline code in the text and in the configuration's evidence list. Each paper needs at least one figure and one citation. Standard math uses `$...$` or `$$...$$`.

## Render and verify on Linux

Checking requires Python 3.11 or newer with PyYAML and Pandoc 3 on the executable search path. The PDF build also uses XeLaTeX with the standard Pandoc template packages (including `unicode-math`), DejaVu Serif and DejaVu Sans Mono. SVG figures use the Inkscape command-line exporter for PDF, falling back to librsvg when Inkscape is unavailable. HTML embeds its figures and uses the browser's native MathML support.

From the manuscript repository, run the following with `CORE` set to the absolute path of the checkout containing the builder.

```sh
python "$CORE/scripts/research_paper.py" check --repo .
python "$CORE/scripts/research_paper.py" build --repo . --out build/paper
pdfinfo build/paper/paper.pdf
pdftotext build/paper/paper.pdf -
```

The dedicated output directory receives `paper.pdf`, `index.html` and `manifest.json` after both formats build. Open the HTML locally in a current browser. It can also be hosted below a nested path with outbound network disabled. Existing files with these three names are replaced on success.

The manifest identifies the ordered authors and sections, citation keys, figures, recorded evidence and renderer versions. SHA-256 digests bind the actual builder, manuscript inputs and output bytes. An input digest identifies the exact data used. Independent reproduction still requires running the experiment or evidence generator described by the paper. Compare the digests with `sha256sum` when transferring artifacts.

## A cover and four graphical abstracts

For an illustrated paper, add five ordered local images under `front_matter` in the same configuration. The first image sits below the title and byline. Each subsequent image gets its own numbered heading and caption on pages 2–5. The contents and full manuscript follow. HTML embeds the same graphics in reading order and includes the captions as text.

```yaml
front_matter:
  - image: figures/cover.svg
    alt: A pair of observation bins with equal probability.
  - image: figures/model.svg
    heading: Observation model
    alt: Two states predict three possible readings.
  - image: figures/update.png
    heading: Conditioning
    alt: Reading one moves probability toward the second state.
  - image: figures/result.png
    heading: Agreement
    alt: Native and reference posteriors agree within tolerance.
  - image: figures/limits.png
    heading: Limits
    alt: A second observation modality lies outside the tested family.
```

Use short plain-text headings, single-line descriptions and distinct, self-contained graphics. Nearly square diagrams fit well. Include the generating script and numeric inputs under `evidence`. The optional [SVG helpers](../../scripts/research_graphics.py) expose deterministic marks and a byte comparison mode for scripts that regenerate their figures. Use the exact same core checkout for generation and publication.

### Native PDF and offline HTML

Install Pandoc 3, pandoc-crossref, XeLaTeX, BibTeX, Poppler, Git and uv. Install librsvg's `rsvg-convert` for SVG inputs. Set up a dedicated [docxology/template checkout](https://github.com/docxology/template/tree/c8f4a979978f103d7ab4631b6fc8a38dee36a34f) once, keeping its tracked infrastructure clean. From the paper repository run the following commands with an absolute path to the checked-out core in `CORE`.

```sh
export TEMPLATE_ROOT="$HOME/gnn-paper-template"
git clone https://github.com/docxology/template.git "$TEMPLATE_ROOT"
git -C "$TEMPLATE_ROOT" checkout c8f4a979978f103d7ab4631b6fc8a38dee36a34f
(cd "$TEMPLATE_ROOT" && uv sync --locked)
PY="$TEMPLATE_ROOT/.venv/bin/python"
"$PY" "$CORE/scripts/research_paper.py" check --repo .
"$PY" "$CORE/scripts/research_paper.py" build --repo . --out build/paper
pdftoppm -f 1 -l 6 -scale-to 1100 -png build/paper/paper.pdf build/paper/page
```

The check validates inputs without compiling. The build stages hydrated Markdown, a bibliography and local figures in a temporary template project. It maps the cover to `paper.cover` and the four ordered sections to `paper.frontmatter`. The [isolated worker](../../scripts/research_template.py) runs the template's combined PDF renderer. SVG graphics are rasterized at 2,000 pixels wide for the PDF and embedded as vectors for HTML. Inspect the first six pages, the quantitative results, references and output hashes. The illustrated manifest adds the template revision, worker digest, page count and ordered page descriptions. A missing renderer, a dirty renderer tree or an incomplete layout stops publication. Papers without this opt-in retain the original Pandoc workflow.

### Number the same equations in both editions

For an illustrated paper, set `equations: aii-publish/v1` in
`docs/manuscript/config.yaml`. Give every display a unique label and refer
to it by that label, even when a reference appears in a different chapter.
For example, a normalized binary distribution satisfies

```markdown
$$
p_0 + p_1 = 1
$$ {#eq:normalization}

Applying [@eq:normalization] determines the second probability from the first.
```

The operator selects the executable outside the paper. Install this tested
revision of [aii-publish](https://github.com/ActiveInferenceInstitute/aii-publish)
in its own environment and run the check and build commands above.

```sh
PUBLISH="$HOME/gnn-equation-tools"
git clone https://github.com/ActiveInferenceInstitute/aii-publish.git "$PUBLISH"
git -C "$PUBLISH" checkout 6bf122f6cc22daf8d9ae1b880d95f35c458c8b84
(cd "$PUBLISH" && uv sync --frozen)
export AII_PUBLISH="$PUBLISH/.venv/bin/aii-publish"
```

The reader resolves variable tokens before indexing the whole paper. HTML
uses MathML and links to numbered displays. The PDF uses native template
numbering, with 12 mm side margins. The build compares the final LaTeX
labels, order and numbers against the HTML index. Inspect `equations` and
`template.equation_pages` in `manifest.json` for the mapping from a stable
identifier to its number and physical PDF page, counting the cover as page one.
The printed page number can differ. Each PDF destination must agree with
the printed page label recorded by LaTeX. A missing label, unresolved reference
or mismatch stops publication. This mode covers equations only. Papers
without the setting keep their existing layout and tool requirements.
