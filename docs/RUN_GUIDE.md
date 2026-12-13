# Gate, CI and manuscript run guide

Run commands from the repository root. [run.sh](../run.sh) owns the ordinary
commands; CI calls its arms rather than maintaining another copy. Every arm
uses `uv.lock` through `uv sync --frozen --extra dev`, followed by
`uv run --frozen --no-sync`. The aggregate synchronizes once per invocation.
Hosted Actions is billing-locked for this estate; the evidence below is local.

## Eight separately runnable arms

| Command | Scope | CI owner |
| --- | --- | --- |
| `./run.sh sync` | Frozen development environment | Ordinary test and docs setup |
| `./run.sh lint` | Ruff format check and lint | `ci.yml`: `quality` / `quality (3.12)` |
| `./run.sh type` | Mypy on `src/gnn`, `tests/helpers` and the release gate | `ci.yml`: `quality` |
| `./run.sh test` | Default parallel pytest selection, without coverage instrumentation | Developer arm; same selection as CI coverage |
| `./run.sh coverage` | Same selection, with the existing coverage floor | `ci.yml`: `test`, `pytest312` / `pytest (3.12)` |
| `./run.sh docs` | Relative links/anchors, terminology, doc patterns, documentation and capability contracts; offline importer registry consistency | `docs-audit.yml`: `markdown-audit` |
| `./run.sh contracts` | MCP functional/auth/transport, framework availability and capability tests; whole-tree collection | `ci.yml`: `quality` |
| `./run.sh acceptance` | Strict v3 orchestration acceptance | `ci.yml`: `quality` |

`./run.sh gates` (also the no-argument default and `just gates`) combines lint,
type, coverage, docs, contracts and acceptance. It does not run `test` again:
coverage already executes that selection. The existing default is preserved.

`test`, `coverage` and `contracts` forward trailing pytest arguments, so CI can
request JUnit/coverage files without copying selections or pytest commands:

```bash
./run.sh coverage --cov-report=json:/tmp/gnn-coverage.json --junitxml=/tmp/gnn-tests.xml
./run.sh contracts --junitxml=/tmp/gnn-contracts.xml
```

The default marker selection excludes `pipeline`, `mcp`, `ollama`, `env_heavy`
and `toolchain`. The MCP subset runs in `contracts`; pipeline contracts have
their own `ci.yml` job, not the MCP arm. Native compilation, all-extras/full
matrices, live providers, paired companions and release lanes are not included
in these arm measurements. This bounded selection is not the complete native
suite; [testing profiles](testing/README.md) retain their separate scopes.

Documentation audits have one CI owner. Their duplicate invocations were
removed from `quality` and `local-gates`; status/job names, ordinary test
matrices, coverage denominator and reporting artifacts remain unchanged.
Separate runners still need independent environments; no cross-runner `.venv`
is shared. No composite setup action was introduced.

## Measured wall time

Baseline: `70757fc8e7c0c8591e267342b12f11f1a7f491b6`, macOS arm64,
Python 3.14.10, uv 0.13.7 (allowed by `uv.toml`'s `>=0.13.6,<0.14`). The
frozen environment was provisioned before timing; caches were not cleared.
These are single observations, not statistically controlled performance data.
The first mypy run and subsequent cached runs are not equivalent conditions.

| Arm | Baseline seconds | Final seconds |
| --- | ---: | ---: |
| sync | 1.7 | 4.2 |
| lint | 2.3 | 4.8 |
| type | 28.5 | 8.6 |
| test | 129.8 | 528.5 |
| coverage | 152.1 | 492.2 |
| docs | 33.1 | 40.4 |
| contracts | unavailable as a CLI arm | 47.0 |
| acceptance | 2.4 | 5.2 |

Measured implementation source: `fab18063ecf30bb11f4324df7cb6d27d3932355c`.
Each arm completed under GitVault's qualified offline test runner with a
source-bound intent and `duration.upper_seconds=600`; times include its launch
overhead. Rendering overlapped the sweep, and host load/cache state were not
controlled. These observations establish completion, not a speedup.

`test` and `coverage` each passed 9,013 tests and 10 subtests; coverage was
78.1285% against the existing 60% floor. `contracts` passed 97 tests and
completed whole-tree collection. The first final docs run failed on two new
Markdown anchors in 20.2 seconds; the table records the successful corrected
rerun. The baseline CLI rejected `contracts` with exit 2; its existing function
completed in 30.0 seconds after exposure.

A 600-second timeout would be a failed/incomplete observation, not a passing
shortened suite. No arm reached that limit. Native compilation, complete
native/all-extras matrices, live providers, paired companions and release
qualification were deliberately not run. Exact commands are retained in the
PR body; `coverage` and `contracts` exercised the forwarded report arguments.

Main advanced before merge. Integration source `676a7b343` preserves its new
parser shape, performance budgets and importer validation. The offline importer
registry check added upstream remains in `run.sh docs`; its duplicate CI
invocation is owned by `docs-audit.yml` with the other documentation checks.
The table retains its original measured source identity rather than attributing
those samples to the later merge.

## Upstream pins and consumer pointers

This repository is the GNN **producer**, not a self-pinned importer. It has no
`.github/gnn-pin.json`, `.github/GNN.md` or `gnn-conformance` job. Do not invent
one or confuse its companion pins with importer schema `gnn-importer-pin/v1`.
The existing [downstream registry](downstream/README.md) records consumers'
actual pin paths, `.github/GNN.md` pointers, job keys and validation scopes.
The current release is `v5.1.0` at
`75c834bd8519dc7b5adc4d24f16bf393cfd1ecdf`; the registry records both the
members that have moved to it and those still on `v5.0.3` at `8f293d9b` while
they cut over. The pointer explains what a consumer parses, not universal
coverage of every sketch. The commonly published display name is
`gnn conformance (pinned)`; some job keys differ, as the registry states.

Its read-only [machine projection](downstream/importers.json) declares
`gnn-importer-registry/v1` and records each importer's canonical pin path,
`gnn-importer-pin/v1` schema and conformance workflow/job/display name.
`scripts/check_importer_registry.py` checks schema, prose/JSON parity and each
row's pin against the release tag it names offline as part of
`./run.sh docs`. Its explicit
`--online` mode additionally checks each public pin, job and `.github/GNN.md`
pointer at origin; that networked drift check is not part of this arm.

GNN's own companion pins are [`.github/gnn-pair.json`](../.github/gnn-pair.json)
(GEO_INFER `bbb76020ff1cbf03a2d81c5d0289b28e9a3c72c3`) and
[`.github/fep-lean-pair.json`](../.github/fep-lean-pair.json)
(fep_formal `db23f076f468a4895c7040d85b0cac5657f30727`). Their workflows are
[Paired GEO_INFER interchange](../.github/workflows/geo-infer-interchange.yml)
and [Paired fep_formal revision](../.github/workflows/fep-lean-paired-revision.yml).
They do not use the importer conformance job or importer pin schema.

The GNN workflows use pinned `actions/setup-python` and `astral-sh/setup-uv`,
not `ActiveInferenceInstitute/.github/.github/actions/setup-python-uv@7159e67315330aac8e414aebae0ad1e999a41448`.
That composite action is not a claim about this repository's setup.

## Manuscript rendering and custody

Template Stage 03 renders the PDF, HTML, and slide decks. The preparation
step applies the [print palette](../src/gnn/manuscript/print_style.py) to
the HTML styles and recompiles the generated Beamer decks with XeLaTeX
and shell escape disabled. The combined PDF uses the project preamble.
Use the same pinned toolchain throughout the build. Stage 04 validates
the publication and seals the template's evidence. The [custody workflow](../.github/workflows/custody-re-render.yml)
checks for drift against the template default branch. For reproduction, use the
revision recorded in `docs/releases/receipts/manuscript_render_manifest.json` at
`declared_environment.template_revision`.

Prepare the GNN and template environments with their frozen locks. Use a
disposable template copy at that revision and place GNN under
`projects/active/GeneralizedNotationNotation` as a real directory. Set
`REFERENCE_TEMPLATE` to the reference checkout at the selected revision and
`RENDER_TEMPLATE` to the disposable root. Run from a shell with both paths set:

```bash
export GNN_TEMPLATE_REVISION="$(git -C "$REFERENCE_TEMPLATE" rev-parse HEAD)"
export SOURCE_DATE_EPOCH="$(git -C "$REFERENCE_TEMPLATE" log -1 --format=%ct)"
cd "$RENDER_TEMPLATE/projects/active/GeneralizedNotationNotation"
uv run --frozen --no-sync python scripts/z_verify_fresh_render.py --committed-only
uv run --frozen --no-sync python -m scripts.manuscript_build_figures
cd "$RENDER_TEMPLATE"
"$REFERENCE_TEMPLATE/.venv/bin/python" scripts/pipeline/stage_03_render.py \
  --project GeneralizedNotationNotation
cd "$RENDER_TEMPLATE/projects/active/GeneralizedNotationNotation"
uv run --frozen --no-sync python scripts/z_record_manuscript_render_manifest.py --prepare
cd "$RENDER_TEMPLATE"
"$REFERENCE_TEMPLATE/.venv/bin/python" scripts/pipeline/stage_04_validate.py \
  --project GeneralizedNotationNotation
cd "$RENDER_TEMPLATE/projects/active/GeneralizedNotationNotation"
uv run --frozen --no-sync python scripts/z_verify_fresh_render.py
```

The final command compares the normalized combined manuscript Markdown, TeX
and TeX log with the historical manifest. It compares the hydrated sections,
configuration, preamble and bibliography byte for byte. The fresh Stage 04
inventory independently checks publication custody for the PDF, HTML and
slides. The comparison profile reports which files were checked and returns a
distinct stale-chain status when the observed template revision differs from
the recorded revision.

For an intentional source or template update, diagnose or note the existing
custody status. Finish the source commit first, select the intended template
revision, rebuild the figures, render, prepare the evidence and validate with
Stage 04. Then renew the custody manifest and verify the new evidence:

```bash
uv run --frozen --no-sync python scripts/z_record_manuscript_render_manifest.py
uv run --frozen --no-sync python scripts/z_verify_fresh_render.py --committed-only
uv run --frozen --no-sync python scripts/check_manuscript_tokens.py --strict
uv run --frozen --no-sync python scripts/check_hydrated_prose.py
```

Commit the rendered publication and its hydrated inputs, generated figures,
variables, and `docs/releases/receipts/manuscript_render_manifest.json` together.
The GNN custody manifest lives outside Template's output inventory and binds
the completed validation reports. Retain `output/reports/artifact_manifest.json`,
`validation_report.json`, `rendered_provenance.json`, and
`manuscript_composition.json` under `output/reports/`, together with
`output/web/_combined_manuscript.md`. This renewal leaves the previous evidence
available at its original Git revision.

Observed on 2026-11-12 at template
`f1fc24de3a2989531e954bf5098360dbfb47ec3d`, pandoc 3.13,
pandoc-crossref 0.3.26 and TeX Live 2026: rendering completed in 74 seconds,
producing a 32-page, 1,450,176-byte PDF plus 10 HTML sections and 10 slide decks.
The project's environment must be prepared for hydration. An ignored `out/`
tree containing symlinked pytest artifacts blocked admission in the first
copy; excluding it allowed the real render, without changing either reference
checkout or source manuscript.

The old manifest named template `0d4eeb2f`; verification correctly reported
`[STALE-CHAIN]` against `f1fc24de`. This change also rendered clean source
`fab18063e` in 405.8 seconds (32 pages, 1,449,735 bytes), rebuilt figures and
recorded a renewed manifest bound to that actual render. Token and hydrated
prose audits and all 35 focused custody/figure checks passed. The generated
publication artifacts are retained together; no hashes were hand-edited.

After integrating main as `676a7b343`, the same real renderer completed again
in 251.4 seconds and produced a 32-page, 1,449,618-byte PDF, with HTML and all
10 slide decks verified. Variables, figures and custody were regenerated for
that integration source; the earlier measurement identities remain historical.

The integrated `./run.sh gates` command returned 0 in 479.1 seconds: 9,058
tests and 10 subtests passed under coverage, followed by docs/importer audits,
97 MCP/capability tests and 28 acceptance checks. Its 600-second supervisor
receipt nevertheless failed with `source_unchanged=false`; the Git index hash
also changed during the run. This is retained as a green command outcome but
not a passing source-bound receipt. Committed custody is verified separately.
