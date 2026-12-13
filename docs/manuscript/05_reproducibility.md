---
author: "{{GNN_FIRST_AUTHOR}}"
institute: "{{GNN_AUTHOR_AFFILIATION}}"
subject: "{{GNN_AUTHOR_AFFILIATION}}"
---

# Reproducing a model and its published results {#sec:reproducibility}

Reproducibility in GNN is a source- and run-binding contract across the {{GNN_STEP_RANGE}} processing steps. Fixed-source parsing and token production are distinct from stochastic inference, dependency provisioning, and environment-dependent execution. Reproducing a reported outcome requires the selected inputs, configuration, source revision, dependencies, dtype, seed, and retained command and artifact receipts. The commands below reproduce the pipeline, the validation gates, and the manuscript from clean checkouts of GNN and its render template.

Reproduction starts by deciding what should agree. For the opening pages, preserve the text files, parser revision, chosen reading, numerical precision and figure sources. For an experiment, also preserve the observations, model parameters, random streams and inference settings [@wilson2017]. When comparing versions, run the same fixed fixture first under the recorded dependencies and then under the candidate dependencies. Attribute any difference to the first stage at which a recorded intermediate changes.

## A minimal run from a clean checkout

A bounded smoke run parses and validates the discrete examples. From the GNN checkout, install the locked development environment and select the parsing, type-checking, and validation stages:

```bash
uv sync --frozen --extra dev
uv run --frozen --no-sync python src/gnn/main.py \
  --target-dir input/gnn_files/discrete \
  --output-dir "$(mktemp -d)" --only-steps 3,5,6 --skip-llm
```

For pipeline-wide coverage, omit the step selection. The broader command includes setup, tests, and any admitted rendering and execution:

```bash
uv run --frozen --no-sync python src/gnn/main.py \
  --target-dir input/gnn_files/discrete \
  --output-dir /tmp/gnn-smoke \
  --skip-llm
```

The pipeline writes artifacts under the chosen output directory. The `--skip-llm` flag skips LLM processing and selects rule-based intelligent analysis. Setup and optional backend tools can still use the network. Default framework selection excludes experimental targets. Dependency readiness, model-kind admission, configured stages, and budgets determine the work performed. Inspect the current-run statuses and terminal exit code (0 success, 1 error, 2 warning). To exercise the registered families, use the manifest-driven acceptance gate below. Pointing `--target-dir` at `input/gnn_files` selects that tree's {{GNN_INPUT_FAMILY_DIR_COUNT}} corpus directories. {{GNN_TARGET_DIR_COVERAGE_NOTE}}

The discrete family exercises the categorical kind end to end. The continuous linear-Gaussian kind smoke-runs the same way, and the contrast between the two runs is itself a check of the per-kind contract:

```bash
uv run --frozen --no-sync python src/gnn/main.py \
  --target-dir input/gnn_files/continuous \
  --output-dir /tmp/gnn-smoke-continuous \
  --skip-llm
```

This selects the continuous specifications for the same pipeline. Admitted, ready continuous-capable lanes can render and execute filtering (and, for the closed-loop exemplar, belief-steering) programs; categorical-only targets record `unsupported`, while readiness and budget failures retain their own outcomes. A reader comparing the two receipts sees the kind taxonomy behaving as described in [@sec:system_context]: same pipeline, same steps, per-kind rendering and execution reach.

**Replaying the irregular observation example**

The calculation in [@sec:missing_reading] uses the analysis module `src/gnn/analysis/linear_diffusion.py`. With SciPy installed in the development environment, run

```bash
uv run --frozen --no-sync python -m pytest tests/analysis/test_linear_diffusion.py -q
```

The accompanying guide `docs/gnn/advanced/irregular_sampling.md` gives the inputs and the expected scalar update. The interactive example in the same directory evaluates the closed form. Vary the sign of the final reading and check that the smoothed mean changes sign while its variance stays fixed.

**Checking the forecast as well as the observations**

For [@sec:clocked_forecast], run

```bash
uv run --frozen --no-sync python -m pytest tests/analysis/test_clocked_detector.py -q
```

The test integrates over the middle Gaussian value and compares the resulting joint law with [@eq:clocked_signs]. It parses the finite model in `docs/gnn/advanced/clocked_projection.md` and checks every conditional forecast. A separate comparison verifies [@eq:clocked_tv]. The private clock section carries the schedule as data for this example. The format checks compare selected mathematical fields and extension text. They leave raw formatting and full document identity outside the claim.

**Reproducing the threshold and sensor-choice experiments**

The calculations in [@sec:threshold_detector] and [@sec:sign_plans] use explicit inputs to the analysis module `threshold_sensor.py`. Run the following from the repository root.

```bash
uv run --frozen --no-sync python -m pytest \
    tests/analysis/test_threshold_sensor.py \
    tests/analysis/test_sign_projection.py -q
```

The tests integrate the continuous likelihood against the forecast and independently integrate the conditional report probabilities for correlated sensors. They check the crossing by bracketing it, test perfectly shared errors and compare the modal sequence to the first-action probabilities. The guide `docs/gnn/advanced/threshold_observations.md` includes a Python replay. Open the adjacent HTML file offline to vary delivery loss, correlation and precision. The continuous experiments use explicit parameters outside the parser. The finite models in the same directory pass through the strict GNN extractor. The projection test resolves each variable’s ontology identifier, checks the source of every matrix and evaluates [@eq:sign_risk]. This test covers extraction and the mathematical calculation. Execution by generated programs requires separate evidence.

## Checking declarations, translations and execution

GNN provides strict gates with distinct verification scopes. The model-family acceptance gate runs the selected manifest families and evaluates their declared acceptance profiles; its receipt must record actual execution, unsupported and skipped work, and failures:

```bash
uv run python scripts/run_model_family_acceptance.py \
  --manifest input/model_family_manifest.json \
  --output-dir output/model_family_acceptance --strict
```

The following checks isolate representation errors before running an
inference backend.

```bash
uv run python -m pytest -q tests/parsers/test_formal_serializer_shapes.py \
  tests/gnn/test_matrix_literal.py tests/parsers/test_markdown_section_headings.py
```

The first suite inspects declarations, recovers the model and checks
format detection without a filename extension. The matrix suite compares
numeric arrays across readers using the same example files. Its small
fixtures supply independent expected arrays so that agreement on an
incorrect shape can also fail. The heading tests separate quoted examples
in annotations from model sections. Native execution of an exported
program requires its own toolchain and evidence.

The semantic-fidelity gate verifies that a parse → serialize → parse round trip preserves variables, edges, dimensions, parameter shapes and values, parameter metadata, equations, time semantics, and ontology mappings across the {{GNN_FAMILY_COUNT}} model families; the cross-framework gate profiles the {{GNN_MAINTAINED_FRAMEWORK_COUNT}} maintained backends ({{GNN_MAINTAINED_FRAMEWORK_LIST}}) — refusing any framework outside that set — and records explicit compatible and unsupported statuses rather than silently degrading. Both write their ledgers to an output directory of your choosing:

```bash
uv run python scripts/run_semantic_fidelity_gate.py \
  --manifest input/model_family_manifest.json \
  --output-dir output/semantic_fidelity --strict
uv run python scripts/run_cross_framework_reliability.py \
  --manifest input/model_family_manifest.json \
  --output-dir output/cross_framework --strict
```

Under `--strict`, required mismatches make these gates exit non-zero, so these commands double as assertions in an automated reproduction run. Code-quality reproducibility is enforced separately through the developer command reference: `just lint` runs the Ruff linter over `src` and `scripts`, and the broader `just quality` recipe chains formatting, terminology, documentation, type, and security checks for a full pre-commit gate.

## Rebuilding the manuscript from a recorded revision

The producer derives repository counts and capability claims from tracked files at the current commit. It writes the token map and table claim ledger under `output/data/`. The template invokes that producer and hydrates the manuscript into `output/manuscript/`. From the GNN checkout, check the existing publication custody before rebuilding and regenerate the figures:

```bash
uv run --frozen --no-sync python scripts/z_verify_fresh_render.py --committed-only
uv run --frozen --no-sync python -m scripts.manuscript_build_figures
```

Use the template revision declared in `docs/releases/receipts/manuscript_render_manifest.json` to reproduce the publication. From a separate checkout of the template containing this repository as a real directory at `projects/active/GeneralizedNotationNotation`, export the measured template revision and build epoch and render the PDF, HTML, and slide decks:

```bash
export GNN_TEMPLATE_REVISION="$(git rev-parse HEAD)"
export SOURCE_DATE_EPOCH="$(git log -1 --format=%ct)"
uv sync --frozen
uv run --frozen --no-sync python scripts/pipeline/stage_03_render.py \
  --project GeneralizedNotationNotation
```

From the GNN checkout, prepare the rendered evidence by removing personal path prefixes:

```bash
uv run --frozen --no-sync python scripts/z_record_manuscript_render_manifest.py --prepare
```

From the same template root, validate the publication and write the Stage 04 reports:

```bash
uv run --frozen --no-sync python scripts/pipeline/stage_04_validate.py \
  --project GeneralizedNotationNotation
```

The validation stage checks the rendered outputs and their evidence, including the generated tables and their claims. From the GNN checkout, compare the fresh evidence with the existing custody manifest:

```bash
uv run --frozen --no-sync python scripts/z_verify_fresh_render.py
```

For an intentional source or template update, run the rendering and validation commands and explicitly record the renewed custody manifest from the project checkout:

```bash
uv run --frozen --no-sync python scripts/z_record_manuscript_render_manifest.py
uv run --frozen --no-sync python scripts/z_verify_fresh_render.py --committed-only
```

Commit the manifest with the new publication and Stage 04 evidence. The scheduled custody check leaves the baseline manifest intact.

The render needs a LaTeX installation providing the packages listed in `docs/manuscript/preamble.md` plus `seqsplit`; the template guards `seqsplit` with `\IfFileExists`, so a missing copy degrades rather than failing the build.

Because the variables file is regenerated before rendering, the counts in the rendered PDF track the repository state at the commit recorded in `output/data/manuscript_variables.json` (`{{GNN_GIT_COMMIT}}`): a code change that alters, for example, the test inventory ({{GNN_TEST_FILE_COUNT}} test files, {{GNN_TEST_FUNCTION_COUNT}} test functions) propagates into the prose on the next regeneration without any manual editing.

## What to preserve with a reported result

- Do not cite results that cannot be regenerated or directly traced to a command in this repository.
- Keep generated outputs under `output/` and maintained manuscript source under `docs/manuscript/`. Regenerate owned build artifacts when their inputs change, and preserve the raw command receipts and numerical results needed to substantiate historical runs.
- Express generated repository counts in the prose as a double-brace `{{...}}` token substituted by `scripts/z_generate_manuscript_variables.py`, never as a hard-coded number.
- Keep private data, credentials, and unpublished sensitive details out of the manuscript and out of version control.
- Record the exact verification commands — the smoke run, the acceptance and fidelity gates, and `just lint` — before marking this manuscript publication-ready.
