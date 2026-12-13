# Supplemental Source Surface {#sec:source_surface}

This supplement records the top-level source surfaces a reader or reviewer should inspect before turning any prose in the main manuscript into a verifiable claim. Each surface below is authored material under version control; the generated artifacts it produces are described separately so that the boundary between hand-written source and reproducible output stays explicit.

The `src/` tree is the executable core of GNN. It is organized into {{GNN_SRC_PACKAGE_COUNT}} Python packages spanning {{GNN_SRC_PY_FILE_COUNT}} source files and roughly {{GNN_SRC_LOC}} lines of code. Alongside these packages sit the {{GNN_MODULE_COUNT}} top-level step modules ({{GNN_STEP_RANGE}}) that implement the numbered pipeline as thin orchestrators delegating into the packages, each module owning one stage of the progression from a parsed GNN text model through visualization, type checking, code export, and executable cognitive simulation. A claim about declared pipeline behavior should identify its source implementation; a claim about actual execution additionally requires a source-bound command and result receipt.

The `input/` tree holds the model corpora that exercise the pipeline. Its `gnn_files/` subtree contains {{GNN_INPUT_FAMILY_DIR_COUNT}} corpus directories organized by model family, together totaling {{GNN_EXAMPLE_COUNT}} example files — {{GNN_DISCRETE_EXEMPLAR_COUNT}} discrete-state specifications and {{GNN_CONTINUOUS_EXEMPLAR_COUNT}} continuous linear-Gaussian specifications, the partition the manuscript's model-kind accounting uses ([@sec:model_kinds]). The cold-start index `input/gnn_files/INDEX.md` catalogues every exemplar with its kind and task folder, and the `recursive/` directory is reserved for bounded `--autonomous` proposal-loop runs, holding no committed models. {{GNN_OUTSIDE_CORPUS_NOTE}} A `model_family_manifest.json` enumerates the {{GNN_FAMILY_COUNT}} registered families and their target directories. This manifest is the authoritative registry that downstream steps and the manuscript variable producer read when they report family counts and cross-framework coverage; it should be consulted directly rather than inferred from directory listings.

The `scripts/` tree contains the thin orchestrators that gate and reproduce the project. These include acceptance scripts that evaluate scoped pipeline runs, reliability gates that check selected semantic and coverage contracts, and the manuscript variable producer (`src/gnn/manuscript/variables.py` driven from this layer) that emits the double-brace `{{...}}` token values consumed throughout the manuscript. Treating these scripts as the source of reproduction commands keeps reported numbers bound to what the code actually computes.

The `docs/` tree is the prose and reference surface, comprising {{GNN_DOC_FILE_COUNT}} files of specification, tutorial, and design documentation for the GNN language and its Active Inference grounding [@gnn2023]. It is the place to verify that a manuscript statement about GNN syntax or semantics matches the documented language rather than a convenient paraphrase.

The `output/` tree collects per-step pipeline artifacts: the data dumps, intermediate representations, validation reports, and the {{GNN_OUTPUT_FIGURE_COUNT}} figure artifacts committed under it. Generated build artifacts can be regenerated from bound inputs, while raw receipts and numerical results preserve evidence of particular runs. Reproduction requires their source and environment bindings; the directory location alone does not establish current-run evidence. Notably, `output/data/manuscript_variables.json` is where the manuscript's substituted token values are materialized.

## Package Boundaries and Downstream Importers

The {{GNN_SRC_PACKAGE_COUNT}} packages are not free to import one another. `pyproject.toml` declares {{GNN_IMPORT_CONTRACT_COUNT}} import-linter contracts, each of which forbids a named set of imports. Most fix a direction of dependency: the shared operations stay below both transports, the pipeline below the report step, the parsers, types and importer reader below the transports and the execution step, and extraction below rendering. `tests/architecture/test_dependency_direction.py` checks the same directions from the syntax tree, counting imports written inside functions and type-checking blocks, and it freezes the set of package pairs that still depend on each other in both directions, so that set can shrink but cannot grow unnoticed. Where an implementation moved to satisfy a contract, the earlier import path re-exports the same objects, and the tests assert that identity. These contracts state which imports are refused. They do not establish that the packages behind them can be installed separately.

A repository that applies GNN records the upstream revision it consumes. The released reader `src/gnn/importers.py` handles supported JSON pin records and validates the member's specifications with the installed parser. Step By Step pins a Git revision in `pyproject.toml` and runs `gnn validate --strict` on its authored models through its locked local gate. `docs/downstream/importers.json` registers {{GNN_IMPORTER_COUNT}} importers, of which {{GNN_IMPORTER_RELEASE_PIN_COUNT}} pin the {{GNN_IMPORTER_RELEASE_TAG}} release by tag and commit. `scripts/check_importer_registry.py` checks the registry against its prose form and this repository's tags without network access. The `--online` mode compares each public row with the declaration on the member's default branch. Each member's own gate decides whether its specifications parse at the recorded revision.

A downstream application can inspect a model before choosing a renderer.
The model record (`gnn-model-record/v1`) binds the original source bytes to the
parser view, extraction diagnostics, model kinds, section compliance and type
checks. A consumer can validate the record against its packaged JSON Schema
and verify the source digest independently. A readable but incomplete model
retains its diagnostics and digest. A file that cannot be read yields a
separate error response. The examples in `examples/model_records/` exercise
these outcomes. A successful compliance check establishes that the two
language gates passed. Interpreting a transition tensor also requires its
axis provenance, and a numerical claim requires the source-bound comparisons
described in the evidence chapter.

## Authored Source Versus Generated Output

`src/`, `scripts/`, `input/`, and `docs/` are authored and reviewed. The `output/` tree holds generated artifacts and retained run evidence. Its `manuscript/` directory contains token-substituted copies of the authored `docs/manuscript/` sections. Regenerate build artifacts when their inputs change and retain the receipts that document historical outcomes. The commands in [@sec:reproducibility] reproduce per-stage artifacts, the token map and hydrated sections, the {{GNN_MANUSCRIPT_FIGURE_COUNT}} manuscript figures, and the template's PDF, HTML, slides, and validation reports. `scripts/check_manuscript_tokens.py` checks that derived quantities use tokens. The resulting {{GNN_TOKEN_COUNT}}-entry map is committed at `output/data/manuscript_variables.json`. The same gate cross-checks the citation keys in the prose against `docs/manuscript/references.bib`. This manuscript quotes no private or unpublished material.

## Recomputing the graphical abstracts {#sec:atlas}

The visual introduction follows the static perception example in
`input/gnn_files/basics/static_perception.md`. Its state $s$ and outcome $o$
are binary. The calculations below enumerate the model directly. They
require neither a fitted parameter nor a simulation backend.

![Joint mass at the two ends of the sensor channel.](../../output/figures/gnn_atlas_cover.png){#fig:atlas_cover width=33%}

In [@fig:atlas_cover] each ribbon carries $D_s A_{os}$. The right-hand
outcomes appear in reverse order to make the crossing visible. Summing
at the left recovers the prior. Summing at the right predicts the readings.

![Column checks for the likelihood and both transition slices.](../../output/figures/gnn_atlas_matrices.png){#fig:atlas_matrices width=39%}

The normalisation in [@fig:atlas_matrices] fixes the last index of the
transition tensor before summing over the next state. An independent test
uses asymmetric slices because swapping indices of the symmetric example
can leave its values unchanged.

![The same joint masses rescaled within each outcome.](../../output/figures/gnn_atlas_conditioning.png){#fig:atlas_conditioning width=50%}

Each posterior in [@fig:atlas_conditioning] comes from normalising the
corresponding row of $A\,\mathrm{diag}(D)$. Averaging these posteriors
with their evidence weights gives back $D$, a direct check of the update.

![The free energy gap for the first reading.](../../output/figures/gnn_atlas_landscape.png){#fig:atlas_landscape width=50%}

For [@fig:atlas_landscape] the generator evaluates
$F(q,o)=\sum_s q_s\log(q_s/(A_{os}D_s))$ directly. A separate check
uses surprise plus the divergence to the posterior. The two expressions
agree at both endpoints under the convention $0\log 0=0$.

![Expected information gain under a changing prior.](../../output/figures/gnn_atlas_information.png){#fig:atlas_information width=50%}

For [@fig:atlas_information] the generator computes $H(O)-H(O\mid S)$
from the sensor columns. The posterior update supplies an independent
calculation as a weighted sum of relative entropies. The change of
variable matters here. In the free energy plot $x$ indexes trial beliefs
at a fixed prior. In the information plot it varies the prior itself.
All logarithms are natural, so both quantities are in nats.
