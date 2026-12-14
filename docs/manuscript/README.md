# GeneralizedNotationNotation for State-Space Models

The [state-space guide](../gnn/state_space_models.md) introduces the examples. The [mathematical chapter](02_system_context.md) follows a common filtering equation into finite and Gaussian models, observability and policy selection. [Methods](03_methods.md) and [implementation evidence](04_artifacts_and_evidence.md) explain which results a run can support.

The [clocked detector](../gnn/advanced/clocked_detector.md) and its [finite GNN projection](../gnn/advanced/clocked_projection.md) show how a reduction can preserve the distribution of observations yet change the forecast.

The [threshold guide](../gnn/advanced/threshold_observations.md) and [interactive experiments](../gnn/advanced/threshold_observations.html) explore when silence is informative, when a second instrument helps and how plan probabilities imply action probabilities.

The [Homeward example](../other/geo_infer/cascadia_river_homing.md#when-identical-posteriors-separate) explains when two filters agree on a cue, why its probability still matters and how the next state can break the agreement. The [evidence chapter](04_artifacts_and_evidence.md#sec:homeward_support) derives the condition on prior support.

## Read the manuscript

The first five pages pair [binary perception](../../input/gnn_files/basics/static_perception.md) with a [damped oscillator](../../input/gnn_files/continuous/damped_oscillator_bias.md). Compare the two sensor matrices, condition on a reading in each model and test what a second observation can reveal. The [source supplement](S01_source_surface.md) and [figure guide](../development/manuscript_atlas.md) provide derivations and reproduction checks.

- [Combined manuscript PDF](../../output/pdf/GeneralizedNotationNotation_combined.pdf)
- [HTML manuscript index](../../output/web/index.html). Open it locally with the rest of the web directory to retain section navigation and figures.
- [Section slide decks](../../output/slides/), with a PDF for each section.

Pandoc reads each section separately for Beamer. The YAML header at the start of each numbered source uses the manuscript author and affiliation from `config.yaml` through the generated variable map. Keep these fields on new sections so PDF readers can identify the author even when a deck is distributed by itself.

Published editions have a PDF fixed to their release version.

- [v5.4.0 manuscript PDF](https://raw.githubusercontent.com/ActiveInferenceInstitute/Generalized_Notation_Notation/e0ea668cb11c2d941675c24f2c91a91368258901/GNN-v5.4.0-manuscript.pdf) · [Release notes](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/releases/tag/v5.4.0)
- [v5.3.0 manuscript PDF](https://raw.githubusercontent.com/ActiveInferenceInstitute/Generalized_Notation_Notation/854c4d8831c69bcf7be03c62bc3454c9f7be3147/GNN-v5.3.0-manuscript.pdf) · [Release notes](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/releases/tag/v5.3.0)
- [v5.2.1 manuscript PDF](https://raw.githubusercontent.com/ActiveInferenceInstitute/Generalized_Notation_Notation/b0e32a9d20bf1bb973c70a1cdc30beb88fd758d7/GNN-v5.2.1-manuscript.pdf) · [Release notes](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/releases/tag/v5.2.1)

## File Inventory

- `config.yaml`
- `preamble.md`
- `references.bib`
- `00_abstract.md`
- `01_introduction.md`
- `02_system_context.md`
- `03_methods.md`
- `04_artifacts_and_evidence.md`
- `05_reproducibility.md`
- `06_limitations_and_next_steps.md`
- `S01_source_surface.md`
- `98_symbols_glossary.md`
- `99_references.md`
- `AGENTS.md`
- `README.md`
- `SYNTAX.md`

## Source Surfaces

| Surface | Role |
|---|---|
| `src/` | Source directory to inspect before turning prose into claims. |
| `input/` | Source directory to inspect before turning prose into claims. |
| [Finite decision example](../../examples/finite_decisions/README.md) | An executable companion to the categorical likelihood in the system-context chapter. Follow the optimal class guess as observations are merged, repeated or purchased. |
| [Model-record evidence](../../examples/model_records/README.md) | Compare source identity, validation findings and typed extraction for readable, incomplete and unreadable inputs. This executable companion follows the current checkout. The published artifacts above bind to their recorded revisions. |
| `scripts/` | Source directory to inspect before turning prose into claims. |
| `docs/` | Source directory to inspect before turning prose into claims. |
| `output/` | Source directory to inspect before turning prose into claims. |

## Verification

The template's Stage 03 renders the PDF, HTML, and slides. Stage 04 validates
those outputs and writes the publication evidence. Use a disposable template
checkout at the revision declared in
`docs/releases/receipts/manuscript_render_manifest.json`, with this repository as a real
directory at `projects/active/GeneralizedNotationNotation`.

For research repositories that need a standalone PDF and offline HTML from a
small Markdown manuscript, see the [research paper build guide](../development/research_papers.md).

The [run guide](../RUN_GUIDE.md#manuscript-rendering-and-custody) gives the exact
commands, environment settings, and artifacts to retain. Use its verification
path to compare an unchanged baseline with a fresh validated render. Use its
renewal path to record publication evidence after an intentional source or
template update. [Reproducibility](05_reproducibility.md#rebuilding-the-manuscript-from-a-recorded-revision)
describes the variable and figure contracts.
