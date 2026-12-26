# Workflows Agent Guide

The local default and primary ordinary test matrix now include Python 3.14,
with exact uv 0.13.6. The named h5py/HDF5 host exception and removal checks are
in root README.md. General docs/local/MCP/security jobs select 3.14; coupled
3.12 required statuses and native/paired/manuscript/GUI rosters remain explicit
compatibility or evidence profiles. Existing acceptance receipts retain their
original source, runtime and tool identities; this configuration change does
not renew those receipts.

## Purpose

Defines behavior and guardrails for workflows in this directory. Human index of all `.github/` automation: [../README.md](../README.md).

## Workflow set

| File | Role |
|------|------|
| `comprehensive-native-coverage.yml` | Separate exact-source Python 3.12/3.13/3.14 full-source coverage on every event with native child provenance and exact raw/lane/combined unions. The original core selectors, reports and 60% floor remain intact. All five declared native lanes, clean identities, successful JUnit, raw integrity and hook restoration are required. Comprehensive acceptance separately enforces an 80% floor and `5 * covered_lines > 4 * num_statements` in each environment. |
| `ci.yml` | Triggers: `push` → `main` (deterministic post-merge subset: `quality (3.12)`, `pipeline-contracts`, `security`), `v[0-9]*` tags, pull requests, weekly Saturday 06:17 UTC, `workflow_dispatch`. Tags, pull requests, schedules and manual dispatch run the Python 3.12/3.13/3.14 matrix at their own head. Independent 3.12 quality checks run in parallel as `quality (3.12)` beside `pytest (3.12)`; the former `test (3.12)` aggregate alias is retired. Follow the [local integration contract](../../AGENTS.md#current-verification) for active required statuses. Quality includes Ruff/mypy/public contracts, functional MCP/capability evidence, v3 orchestration acceptance. MCP tool count ≥ `MCP_TOOL_FLOOR` (140, defined in `tests/mcp/test_mcp_audit.py`). Bandit retains SARIF upload and failure on findings. No path filter — runs on doc-only changes too. Non-PR runs are commit-keyed and never cancel in progress; PR runs cancel their superseded head. |
| `installed-platforms.yml` | Linux/Python 3.12, 3.13, and 3.14, macOS/Python 3.14, and Windows/Python 3.14 verify ordinary wheel and sdist installs outside the checkout. POSIX lanes resolve `all` and test Gradio and Pillow. Frozen JAX/THRML, API, CLI, resources, and filesystem/worker checks retain source, lock, and wheel identities. Selected skips fail acceptance. |
| `local-gates.yml` | `./run.sh repository` runs the same manuscript and repository custody checks included in the default local gate. PR inherited-drift qualification is limited to byte-identical base evidence; main/manual checks remain strict. |
| `mcp-audit.yml` | MCP tool count ≥ `MCP_TOOL_FLOOR` audit on push/PR to `main`. |
| `full-extras.yml` | Weekly all-extras suite: `uv sync --frozen --all-extras`, optional-import validation, full pytest (Python 3.14). |
| `docs-audit.yml` | Strict Markdown/anchor and repository/maintained-doc terminology audits on every push/PR; scheduled or explicitly requested manual external-link observations. |
| `actionlint.yml` | Lint workflow YAML when `.github/workflows/**` changes. |
| `dependency-review.yml` | PR gate: high-severity failures; AGPL deny list; PR comment summary on failure. |
| `codeql.yml` | Python CodeQL: `init` → `uv sync --frozen --extra dev` → `analyze`; skips doc-only paths on push/PR; weekly Monday 04:28 UTC cron + `workflow_dispatch`. |
| `supply-chain-audit.yml` | Scheduled `pip-audit` on frozen exports (core + all extras, no dev); bash `set -euo pipefail`; job summary. |
| `custody-re-render.yml` | Daily cron 07:14 UTC + `workflow_dispatch`; report-only (no commit back). Fresh manuscript render via the `docxology/template` checkout (a real directory at `projects/active/`): template `stage_03_render` → record render-custody manifest → strict token gate → `tests/test_manuscript_latex_log.py`; receipts + rendered evidence uploaded as artifact. |
| `fep-lean-paired-revision.yml` | Release-time (tags/manual) strict current-source bridge and Q7 checks on Python 3.12/3.14 against the exact pinned FEP companion, with source/runtime bookends and both revisions retained. GNN owns its implementation source; the bridge binds only the declared notation contract, so ordinary PR/main development is not gated on the pair. Historical fixed-baseline receipts cannot admit GNN 5.0; native proof and release acceptance remain separate. [Policy](../../docs/development/fep_lean_paired_revision.md#current-source-qualification-for-gnn-50x). |
| `geo-infer-interchange.yml` | Blocking pinned GEO/GNN interchange on Python 3.12 with separate locked environments, retaining both source revisions, schema contracts, replay and artifact digests. Coordinate companion changes through the same paired-revision procedure. |
| `rxinfer.yml` | Path-scoped native RxInfer 6.4.0, GraphPPL 5 and ReactiveMP 7.2 checks on Julia 1.13.5 with [library checks](../check_julia_runtime.jl), full and inference-only model tests, exact categorical/Gaussian numerical witnesses, structured model inference, and custom Halfspace rules. Frozen environment drift fails; logs are retained. |
| `gridworld.yml` | Weekly/manual report-only GridWorld execution with both Julia environments, Ollama and Gemma 3 1B; all 25 steps and the fresh publication contract remain required. Retain summaries, test/LLM observations and daemon logs. |
| `render-acceptance.yml` | Weekly Saturday full-corpus render acceptance for the four declared Julia/probabilistic-programming backends (ActiveInference.jl, RxInfer.jl, Stan, bnlearn). Every emitted `.jl` is checked by a real Julia front-end, every `.stan` by the pinned stanc3 front-end, every emitted `.py` by `compile()`; the explicit framework selection keeps Step 11's strict all-requested-frameworks policy, while typed `unsupported` refusals stay recorded with a reason and outside the success denominator. A missing toolchain fails and names itself. Report-only: the render tree stays on the runner and the summary plus logs are retained. |
| `pair-pin-freshness.yml` | Pair-pin freshness check (BC-12, scope-comp-consumers §5.3): validates both committed pair pins, asserts each pinned companion revision is ancestor-or-equal of the companion default-branch HEAD, and for the FEP bridge pair recomputes each declared GNN and FEP digest against the corresponding checkout (`scripts/check_pair_pin_freshness.py`); PRs to main touching a bound path, a pair pin, the checker or workflow, plus version tags, nightly cron and `workflow_dispatch`. Compare the PR paths with the source pin when its roster changes. Exit 2 "re-pin required" names the stale pair file and every drifting owner; a red run means the pair needs a content re-freeze, not just a commit bump. |

## Standards

- Pin every third-party action to a full commit SHA with the version as a trailing comment (e.g. `uses: actions/checkout@<sha> # v7.0.1`) for supply-chain hardening; Dependabot reads the version comment. Resolve SHAs with `git ls-remote` — never guess.
- Pin GNN-owned `astral-sh/setup-uv` steps with `version: "0.13.6"` (the CI pin within the range in `uv.toml`).
- The paired GEO installation has a named companion-only exception: read the exact version from the pinned GEO_INFER `uv.toml` after verifying the checkout and file bytes. Use separate pinned setup steps for the two repositories; select GNN's uv 0.13.6 again before GNN installation or `uv run` checks.
- Use explicit `timeout-minutes`.
- Apply least-privilege `permissions` globally and per job.
- Key non-PR runs by commit and cancel only superseded pull-request heads
  (`group: ${{ github.workflow }}-${{ github.event_name == 'pull_request' && github.ref || github.sha }}`,
  `cancel-in-progress: ${{ github.event_name == 'pull_request' }}`). A merged
  tip's verdict must survive the next push; every workflow triggered by a push
  to `main` carries the shape, copied whole — one mechanism, not a per-workflow
  variant.
- Use deterministic dependency operations (`uv sync --frozen`, `uv export --frozen`).

Install each CI environment once with `uv sync --frozen`; subsequent commands
in `ci.yml` use `uv run --frozen --no-sync` against that installed environment.
Keep test marker selections, per-Python coverage/JUnit artifacts and source-bound
pipeline receipts intact when changing scheduling. `pytest (3.12)` and
`quality (3.12)` report independently. Ordinary merge qualification uses the local gate. Use
the approved publication route for any required local status. Matrices cover the supported CPython 3.12–3.14 range on every event.
A branch push to `main` skips the aggregate outright, because the lanes it
couples are deliberately not run there; keep that coupling intact for the
full-matrix triggers. Moving validation into parallel jobs must preserve this
coupling.

CI sets `UV_PYTHON` to the test matrix version (and 3.14 for security and
documentation jobs), overriding the local `.python-version` pin. XML export
validation uses `defusedxml` and rejects entity declarations.

Installed-platform acceptance builds the exact PR head or event revision,
verifies it before building, and retains actual source/wheel/lock identities.

The installed-platform workflow also retains a Linux/amd64 Docker build and
non-root Python 3.14 CLI/runtime checks. Keep its narrower container scope
separate from the five installed-wheel lanes and full native coverage.

The FEP paired job installs the exact uv version declared in the pinned
companion project. GNN remains a source checkout in that job. GNN-owned
installs use uv 0.13.6.
Supply-chain resolution uses core Python 3.14 and the declared all-extras
Python 3.12 profile.

Deterministic checks have one hosted owner: docs/anchors and terminology in
`docs-audit.yml`; import boundaries, thin orchestrators, flag/dependency/validation
and documentation path/pattern gates in `local-gates.yml`; Ruff, mypy, public
contracts and functional MCP tests in `ci.yml` quality. Julia caches
contain versioned package inputs and compiled code; each native test still runs.
External 403/429, network and timeout observations are inconclusive, never proof
that a URL is valid. `--strict` remains available to fail on every finding.

The ordinary test matrix owns the PyMDP contract, discrete-model and matrix
visualization suites. Quality does not rerun these three files: `pytest (3.12)`
and the other `test` legs already run them in the complete ordinary suite.

Keep the Julia setup version in RxInfer, GridWorld and render acceptance
aligned with all four manifests. Run the [distribution check](../check_julia_runtime.jl)
with the standard library alone immediately after setup. Preserve the log
even when the check fails. The [workflow regression](../../tests/execute/test_julia_project_hygiene.py)
also checks the versioned cache names.

Gridworld warms actual Julia imports before the bounded readiness probes. Its
explicit LLM profile uses `gemma3:1b`, 8,192 context tokens, seed 42,
4,096 output tokens, 180-second requests and a 600-second total budget. The
40-word bundled task style and 1,000-character JSON boundary still require
nonempty terminal answers for all nine tasks; truncation/boundary hits fail.
The generated profile, full run log and execution/analysis artifacts are retained.

The CI model is an explicit profile because the default 135M model returned
incomplete summaries in the full Gridworld run. Terminal coverage is runtime
acceptance, not a claim about scientific answer quality. Versioned Julia inputs
may be saved after a later stage fails; cached test outcomes are never accepted.

The all-extras lane uses pytest-xdist work stealing over the unchanged full
test selection, with the same coverage and JUnit outputs. Its Python 3.14
selection is explicit; installation happens once before `--frozen --no-sync`
commands. Selected test failures still fail the job.

Python setup checks the latest patch within each declared compatibility series.
Gridworld explicitly provisions that interpreter before uv sync, avoiding an
older preinstalled system Python satisfying only the minor-version selector.

## Release qualification

Version tags (`v[0-9]*`) run all sixteen release workflows, including the
otherwise scheduled/manual extras, security, GridWorld, pair freshness and
manuscript reproduction profiles. Ordinary PR/main triggers and test selections
remain unchanged. Draft PRs already execute the full checks, so marking them
ready does not retrigger those same expensive workflows.

The [release procedure](../../docs/releases/README.md#repeatable-release-qualification)
uses the [status collector](../release_gate.py) to check exact main
`workflow_dispatch` runs and tag `push` runs. Dispatch fills only missing
main runs. Native, archive, companion, and manuscript acceptance have their
own evidence.
