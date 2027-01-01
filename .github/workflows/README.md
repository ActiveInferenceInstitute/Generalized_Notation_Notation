# GitHub workflows

The local default and primary ordinary test matrix now include Python 3.14,
with exact uv 0.13.6. The named h5py/HDF5 host exception and removal checks are
in root README.md. General docs/local/MCP/security jobs select 3.14; coupled
3.12 required statuses and native/paired/manuscript/GUI rosters remain explicit
compatibility or evidence profiles. Existing acceptance receipts retain their
original source, runtime and tool identities; this configuration change does
not renew those receipts.

The GEO pair reads the exact uv version from `uv.toml` at the pinned
GEO revision. The workflow verifies the checkout and the configuration
bytes before passing the version to the setup action.
Separate pinned setup steps install GEO first and GNN last, so the later GNN
qualification controls also use uv 0.13.6. These controls reuse the installed
matrix-Python environment (`$GNN_PYTHON`) with `--frozen --no-sync`; the local default does not
replace its H3-enabled runtime. The [local paired-runtime procedure](../../docs/development/geo_infer_2026_09.md#independent-uv-toolchains)
uses the same split. Manuscript audit artifacts retain the full render output and the render
step outcome even when strict comparison rejects the older committed chain.
Those diagnostic artifacts require normal verification and an artifact commit
before they become accepted publication evidence.

The installed-platform workflow also builds the Dockerfile on Linux/amd64 with
its frozen Python 3.14 environment. It checks the non-root uv executable and
public CLI/stream boundaries. This container lane retains build/input/image
identities; it does not qualify every optional backend or the full default CMD.

YAML workflows for CI, MCP tool-count audit, weekly all-extras suite, documentation audit, workflow lint, dependency review, CodeQL, and scheduled supply-chain checks. Parent hub (Dependabot + full index): [../README.md](../README.md). Agent guide: [AGENTS.md](AGENTS.md).

## Shared gate commands

The [gate run guide](../../docs/RUN_GUIDE.md) documents the eight local arms,
bounded timings and manuscript rendering. Ordinary CI calls `./run.sh lint`,
`type`, `coverage`, `contracts` and `acceptance`; `docs-audit.yml` calls
`./run.sh docs` and owns deterministic documentation checks, including the
doc-pattern, documentation-contract and capability audits. Selections and
pytest commands live in `run.sh`; trailing report arguments retain the existing
JUnit and coverage artifact names. The full local aggregate synchronizes once.

### Historical importer fixture prerequisites

The real-archive regressions in `tests/gnn/test_importers.py` need the named
release tags for v5.0.3 and v5.1.0. The manifests retain their original commit
IDs after the history rewrite. Fetching those IDs alone leaves the tag names
unavailable to `git archive`. The original manifest commits are

- v5.0.3 at `8f293d9ba810e6eda5c09842d9c7ed9ffa5f92c1`
- v5.1.0 at `75c834bd8519dc7b5adc4d24f16bf393cfd1ecdf`

The `ci.yml` matrix and `pytest312` job and the `full-extras.yml` suite run
[the fixture setup](../fetch_importer_fixtures.sh) in their shallow checkouts.
It fetches only these two tags from `origin` at depth one and verifies each
annotated tag object before the tests check the archived package against its
frozen manifest. The comprehensive native
`core` lane also selects the regressions; its existing `fetch-depth: 0`
checkout already supplies all branch and tag history, so no extra fetch is
needed. Installed-platform jobs select other native, CLI and environment
witnesses, not the importer fixture tests, and need no fixture-tag fetch.

This is checkout provisioning, not a scope waiver: historical objects are not
fetched inside pytest or offline checks, and the real archive tests, selections,
assertions, coverage floors and native/scientific acceptance remain unchanged.

## Workflow files

All workflows listed in the [release collector](../release_gate.py) also run on
`v[0-9]*` tag pushes. The trigger column describes their branch, pull request,
schedule, and manual runs in addition to any release behavior called out in a row.

| File | Triggers | Jobs / behavior |
|------|----------|-----------------|
| [comprehensive-native-coverage.yml](comprehensive-native-coverage.yml) | `push` / `pull_request` → `main`; `workflow_dispatch` | Separate Python 3.12/3.13/3.14 reports from the exact source revision. The five frozen core, MCP, pipeline, THRML and Gradio native selections retain process/source identities, unchanged statement/exclusion scope, actual raw line-set unions, JUnit and hook-restoration receipts. The original core 75% gate remains; comprehensive acceptance enforces an 80% floor and the strict integer >80% comparison separately in each environment. |
| [ci.yml](ci.yml) | Main/tag pushes, main pull requests, weekly Saturday 06:17 UTC, manual dispatch | Python 3.12/3.13/3.14 unit selections, with JUnit and coverage via `./run.sh coverage`. Main branch pushes retain the deterministic quality/pipeline/security subset. Quality delegates lint, types, MCP tests, collection and v3 acceptance to `run.sh`; deterministic docs audits belong to `docs-audit.yml`. Separate pipeline/extras lanes and Bandit evidence are preserved. PRs cancel superseded heads; other runs remain commit-keyed. |
| [installed-platforms.yml](installed-platforms.yml) | Pushes to `main` and version tags, pull requests to `main`, and manual dispatch | Linux/Python 3.12, 3.13, and 3.14, macOS/Python 3.14, and Windows/Python 3.14 verify ordinary wheel and sdist installs outside the checkout. POSIX lanes resolve `all` and test Gradio and Pillow. Separate frozen runtime lanes exercise JAX/THRML, CLI/templates, API scratch concurrency, worker cancellation and RSS, and native platform boundaries. Receipts retain the source, wheel, lock, and platform identities. Selected skips fail acceptance. |
| [local-gates.yml](local-gates.yml) | `push` / `pull_request` → `main`; `workflow_dispatch` | Runs `./run.sh repository`, the same manuscript and repository custody checks included in the default local gate. The doc-pattern audit belongs to `docs-audit.yml`. |
| [fep-lean-paired-revision.yml](fep-lean-paired-revision.yml) | tags; `workflow_dispatch` (release-time only) | Strict current-source bridge and Q7 checks on Python 3.12/3.14 against the exact pinned FEP companion, retaining both revisions and runtime/source bookends. The bridge binds the declared notation contract. Current native proof requires separate Lean evidence. [Policy and direct execution](../../docs/development/fep_lean_paired_revision.md#current-source-qualification). |
| [geo-infer-interchange.yml](geo-infer-interchange.yml) | `push` / `pull_request` → `main`; `workflow_dispatch` | Python 3.12 in separate GNN and GEO environments. Categorical, H3, Gaussian and factored interchange with the pinned GEO companion, deterministic replay and artifact digests. H3 state labels alone do not establish geographic or inference claims. |
| [mcp-audit.yml](mcp-audit.yml) | `push` / `pull_request` → `main`; `workflow_dispatch` | MCP tool count ≥ 140 via `tests.mcp.test_mcp_audit.count_mcp_tools`. |
| [full-extras.yml](full-extras.yml) | Weekly cron Sunday 06:00 UTC (`0 6 * * 0`); `workflow_dispatch` | `uv sync --frozen --all-extras`, optional-import checks (audio, GUI, research/scaling), full pytest suite under all extras (Python 3.14). |
| [docs-audit.yml](docs-audit.yml) | `push` / `pull_request` → `main`; weekly Monday 06:00 UTC; `workflow_dispatch` | `./run.sh docs`: strict links/anchors, terminology, doc-pattern, documentation-contract and capability audits. Scheduled, version-tag and opt-in manual runs also check external URLs. HTTP 404/410 fail; inconclusive responses are retained. |
| [actionlint.yml](actionlint.yml) | Main pushes and pull requests changing `.github/workflows/**` or `.github/*release*`; `workflow_dispatch` | `rhysd/actionlint@v1.7.12` |
| [dependency-review.yml](dependency-review.yml) | `pull_request` → `main`; `workflow_dispatch` | High severity + AGPL deny; PR comment summary on failure. Fork PRs may get limited review. |
| [codeql.yml](codeql.yml) | `push` / `pull_request` (skips doc-only paths), weekly cron, `workflow_dispatch` | Init → `uv sync --frozen --extra dev` → analyze (Python). |
| [supply-chain-audit.yml](supply-chain-audit.yml) | Weekly cron Monday 06:00 UTC, `workflow_dispatch` | Two `pip-audit` jobs (OSV); strict shell; job summary. |
| [custody-re-render.yml](custody-re-render.yml) | Daily cron 07:14 UTC (`14 7 * * *`); `workflow_dispatch` | Report-only fresh manuscript render from the `docxology/template` checkout (a real directory at `projects/active/`): template `stage_03_render` → record render-custody manifest → strict token gate → `tests/test_manuscript_latex_log.py`; manifest + rendered evidence uploaded as artifact, nothing committed back. |
| [rxinfer.yml](rxinfer.yml) | Relevant source/example/workflow changes on push/PR; `workflow_dispatch` | Native RxInfer 6.4.0, GraphPPL 5 and ReactiveMP 7.2 on Julia 1.13.5 with [library checks](../check_julia_runtime.jl), full and inference-only model tests, exact smoothing/conditioning witnesses, structured model families and custom Halfspace rules. Retains logs and rejects environment drift. |
| [gridworld.yml](gridworld.yml) | Weekly Monday 03:43 UTC (`43 3 * * 1`); `workflow_dispatch` | Report-only fresh GridWorld pipeline and publication-contract check with Julia 1.13.5, both frozen Julia environments and Ollama 0.40.6 plus the explicit Gemma 3 1B CI model. All 25 steps remain required. Fresh summaries, test output and LLM records stay on the runner and are retained. |
| [render-acceptance.yml](render-acceptance.yml) | Weekly Saturday 08:37 UTC (`37 8 * * 6`); `workflow_dispatch` | Report-only full-corpus render acceptance for the four declared Julia/probabilistic-programming backends (ActiveInference.jl, RxInfer.jl, Stan, bnlearn): renders all model sources (minimum 40) under `input/gnn_files/`, then hands every emitted `.jl` to a real Julia front-end, every `.stan` to the pinned stanc3 front-end (release asset verified against the SHA-256 recorded in the workflow) and every emitted `.py` to `compile()`. Typed `unsupported` refusals are recorded with a reason and excluded from the success denominator; a missing toolchain or a front-end that cannot start fails the check and leaves its artifacts out of the checked counts. The render summary, both logs and the toolchain receipt are retained. |
| [pair-pin-freshness.yml](pair-pin-freshness.yml) | PRs to main touching a bound file, either pin, the checker or this workflow, plus nightly 05:23 UTC, version tags and `workflow_dispatch` | Validates both committed pair pins (`.github/fep-lean-pair.json`, `.github/gnn-pair.json`), asserts each pinned revision is ancestor-or-equal of the companion default-branch HEAD, and for the FEP bridge pair recomputes each declared GNN and FEP digest against the corresponding checkout via `scripts/check_pair_pin_freshness.py` (git-only; full-history checkouts, `fetch-depth: 0`). Exit 2 "re-pin required" names the stale pair file, pinned revision, companion tip and every drifting owner with recorded and actual digests; receipts uploaded as artifact. |

## Local validation

### Scheduling and evidence

The Python test environments keep the same marker selection, coverage
reports and `pytest-junit-<version>` artifacts. The quality lane emits the
existing `mcp-capabilities` artifact; the pipeline lane emits its JUnit and
source-bound count receipt. Full-matrix events run `test (3.13)`, `test (3.14)`
and `pytest (3.12)`. The [local merge gate](../../CONTRIBUTING.md#local-merge-qualification)
supplies ordinary qualification. Use the approved publication route if an
active ruleset requires a local commit status.

Python 3.12 quality checks and its main test suite run on separate runners and
report as `quality (3.12)` and `pytest (3.12)`. The former `test (3.12)`
aggregate alias was retired once no ruleset required it.
A branch push to `main` skips the unit-matrix lanes outright; the weekly
schedule re-runs the full matrix on the current tip, and commit-keyed concurrency keeps each non-PR
run independent instead of superseding an earlier tip's verdict. Every
workflow triggered by a push to `main` carries that shape: non-PR runs are
keyed by commit and only a superseded pull-request head cancels, so a merge no
longer destroys an in-flight verdict.
Each runner installs locked dependencies once; CI commands then
use `uv run --frozen --no-sync`. This changes scheduling and repeated setup,
while preserving test, security and custody coverage.

For a complete hosted observation at an exact main SHA, use the manual
workflows at that SHA. The automatic post-merge subset covers fewer jobs.
Follow the [release procedure](../../docs/releases/README.md#repeatable-release-qualification)
for the evidence required to accept and publish the release.

Assess speed from exact-run job/step timestamps and retained JUnit receipts.
Runner availability and test-duration variance affect elapsed time; report
before/after source identities and complete outcomes with timing comparisons.

Comprehensive coverage has its own three concurrent environment jobs. Each job
runs all five declared lanes serially so the owned temporary observation
hook cannot mix lane data. This additional evidence retains the existing core
reports and gates. Read the [observer procedure and limits](../../docs/development/native_comprehensive_coverage.md)
before local measurement; do not share its owned environment during a run.

### Workflow lint

```bash
actionlint .github/workflows/*.yml
```

Run from repo root (paths relative to root).

CI sets `UV_PYTHON` to the test matrix version (and 3.14 for security and
documentation jobs), overriding the local `.python-version` pin. XML export
validation uses `defusedxml` and rejects entity declarations.

The installed-platform matrix explicitly checks out the candidate head for a
PR and the event revision for main/manual runs. It verifies that revision before
building the wheel and records the actual checkout, wheel and lock hashes.

The FEP bridge job installs the exact uv version declared in the pinned
companion project. GNN-owned installs use uv 0.13.6. Supply-chain requirement
resolution uses core Python 3.14 and the declared all-extras Python 3.12
profile, rather than prospective Python 3.15.

The docs audit runs the existing exit-code documentation contract immediately
after its frozen installation. `just release-preflight` runs the same test before
type checks and broader audits, catching wording drift early in release
qualification. The full ordinary and native test selections remain unchanged.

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

The RxInfer, GridWorld and render acceptance jobs run the same
[Julia distribution check](../check_julia_runtime.jl) immediately after
setup. It compares Julia 1.13.5 and its four bundled packages with the
committed manifests, records the digest of each manifest and queries
the loaded libraries. Look in `rxinfer-native.log`, `gridworld-julia.log`
or `toolchains.txt` for the results. Render acceptance checks syntax
without installing the model environments.

The distribution check covers the four bundled libraries. For direct
numerical work without graphics, the [inference-only project](../../src/gnn/execute/rxinfer/inference/README.md)
runs the same model tests without Qt or FFmpeg. Step 12 and the trajectory
example still use their plotting environments. [Issue 487](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/issues/487)
tracks the remaining dependency review for those environments.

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
defines the exact-source evidence required for publication. Use the
[status collector](../release_gate.py) to retain supplemental observations for
exact main `workflow_dispatch` runs and tag `push` runs. Dispatch fills only
missing main runs. Record availability and the actual outcome of each observed
run. The collector reports hosted execution separately from direct evidence.

Record each native or installed result with its actual OS, architecture,
Python version, profile, locked dependencies, source tree, and distribution
digests. Installed Linux base-wheel and sdist checks cover those installations.
Native macOS and Windows, Linux Docker, frozen runtime profiles, and each
comprehensive coverage row need their own evidence before they can be reported
as verified. The ordinary `just gates` coverage report covers its own selection.
The comprehensive coverage gate additionally requires all five declared lanes
and the strict floor in every reported interpreter environment.

The all-extras suite also retains `e4-finite-filtering.json` and
`e4-gaussian-filtering.json` in its existing JUnit artifact. Both independent
numerical witnesses must execute at the actual checkout before their receipt
step passes. The [E4 foundation contract](../../docs/development/remaining_roadmap_contracts.md#e4-foundation-source-bound-numerical-witness-v1)
separates those finite numerical comparisons from formal proof and broader backend
claims. The gate also requires and replays the one- and four-step native
bnlearn smoothing receipts and their checkout custody files under
`e4-finite-smoothing-*-step*.json`. The complete suite selection and coverage
ownership remain unchanged.
