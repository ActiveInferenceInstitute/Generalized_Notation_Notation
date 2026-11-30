# fep_formal

**Repository**: [`ActiveInferenceInstitute/fep_formal`](https://github.com/ActiveInferenceInstitute/fep_formal)
· **Default branch**: `main` · **Source pair verified**: 2026-11-30.

## What it models

A standalone Lean 4 catalog of formally verified theorems spanning the Free
Energy Principle, active inference, Bayesian mechanics, information geometry and
thermodynamics. Its GNN surface is a bridge that gives Lean denotations to GNN
documents rather than a corpus of generative models.

## GNN specification

- The current FEP_Formal documentation routes the bridge through
  [Integrations](https://github.com/ActiveInferenceInstitute/fep_formal/blob/6bbdf2737e18269c0a70118c71b9635629342eb1/docs/integrations/README.md)
  and the [GNN bridge program](https://github.com/ActiveInferenceInstitute/fep_formal/blob/6bbdf2737e18269c0a70118c71b9635629342eb1/docs/design/gnn-bridge/README.md).
- Bridge contract: `docs/design/gnn-bridge/bridge-contract.md`; design notes
  `docs/design/gnn-bridge/direction-1-lean-to-gnn.md` and
  `direction-2-gnn-to-lean.md`.
- Lean modules: `lean/FepSketches/gnn_denotation.lean`,
  `gnn_denotation_continuous.lean`, `gnn_document.lean`,
  `gnn_render_statements.lean`.
- Bridge work packages: `specs/gnn-bridge-p1-finite-spike/`,
  `specs/gnn-bridge-p3-certificates/`, `specs/gnn-bridge-p4b-continuous-emission/`.

## Pinned GNN revision

The bridge source pin records a separately qualified content-hash pair.

- `specs/gnn-bridge-w1-bridge-operations/syntax-pin.json` records SHA-256
  hashes for GNN's `docs/gnn/gnn_syntax.md` and
  `src/gnn/pipeline/step_registry.py`.
- [`specs/gnn-bridge-w2-source-custody/source-pin.json`](https://github.com/ActiveInferenceInstitute/fep_formal/blob/c7fb90848189b335c0d6fff8cc766b7813f34b82/specs/gnn-bridge-w2-source-custody/source-pin.json)
  binds GNN producer `37e75649898e2d5891c64558318a12e2b3a42a17` and the six owner files
  (`pyproject.toml`, `uv.lock`, `src/gnn/main.py`,
  `docs/gnn/gnn_syntax.md`, `src/gnn/pipeline/step_registry.py`, and
  `docs/other/fep_lean/bridge-contract.md`). The companion source
  `fep_lean` is separately bound at `9ee0ab4b4fdc8371cb202b09622b90ca8e5f9fe0`.

The [reciprocal GNN pin](../../.github/fep-lean-pair.json) names
FEP_Formal `c7fb90848189b335c0d6fff8cc766b7813f34b82`. All six GNN owner hashes
match the paired producer and the merged GNN source. The pair uses GNN source
version 5.4.0, published on 2026-11-30 as
[GNN v5.4.0](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/releases/tag/v5.4.0)
at `e2bba8ae2bb5c656558a59cfa5927229f3f4e436`, which is the registry's published
baseline. [FEP PR #295](https://github.com/ActiveInferenceInstitute/fep_formal/pull/295)
re-pinned the bridge custody, and [FEP PR #297](https://github.com/ActiveInferenceInstitute/fep_formal/pull/297)
records the Q7 render and native evidence for that pin.

Earlier v5.3.0 observation: [FEP PR #285](https://github.com/ActiveInferenceInstitute/fep_formal/pull/285)
records the local qualification for the source pair at
`8db7dab691a9707854f7aa9622b3e2c269383332`.

The [v5.2.1 source pair](https://github.com/ActiveInferenceInstitute/fep_formal/pull/279)
bound GNN producer `727fd8eb963dc046401f1b6ad232c0faa49c78e6` and accepted companion
`9590a959d3bad589d42e662a15137f9a353a1c1d`. Its proof remains tied to those revisions.

The earlier v5.2.0 qualification at `9cef72a7bb8ce8f692cb47332446d1bdd73456f1`
bound producer `1e3235b06aab576369a522b1dd330692e0457390` and
the earlier companion `440bcaa0eeb4f7948b774ef9c118f83adbb61719`.

## Factorized Lean foundation

FEP_Formal separately merged `FEP.GnnFactorized` at
`2dfd5605aeeddd3f893e0a98f7a7f144528e30e3`. `FactorizedConforms`
checks a document against declared factor and modality carriers and lawful
payload tables. The native proof establishes that lawful components yield a
lawful joint payload and verifies the two-Boolean-state-factor exemplar. The
result concerns the Lean payload and document declarations. GNN's Step 12
admission continues to follow the `verify-document` bridge contract. [FEP_Formal #284](https://github.com/ActiveInferenceInstitute/fep_formal/pull/284)

## Conformance and validation evidence

- [FEP PR #297](https://github.com/ActiveInferenceInstitute/fep_formal/pull/297) records the current pair's Q7 render and fresh
  Lean 4.36.0 compilation of 12 theorem signatures. The [native receipt](https://github.com/ActiveInferenceInstitute/fep_formal/blob/c7fb90848189b335c0d6fff8cc766b7813f34b82/specs/gnn-bridge-q7-continuous-ou-proof/native_receipt_20261130_fep9ee0ab4_gnn37e7564.json)
  covers static binary64 coefficient approximation and real-arithmetic
  prediction bounds. It records no runtime execution verification.
- When CI is enabled, the `gnn-conformance` job publishes the
  `gnn conformance (pinned)` context. Its `bash scripts/gate.sh gnn` arm runs
  the pinned importer, read-only checks on committed Q5, Cascadia and GEO
  notation artifacts, the retained runner validator and its tests, and the GNN
  composition tests. The job classifies Markdown-only pull requests outside
  publication inputs and skips the check arm for eligible changes.
  [Workflow at the documentation refactor](https://github.com/ActiveInferenceInstitute/fep_formal/blob/6bbdf2737e18269c0a70118c71b9635629342eb1/.github/workflows/ci.yml)
- `docs/pin_audit.py` (run in `ci.yml` as "Require the newest stable Lean-Mathlib
  release pair" and in the scheduled `pin-audit` job of `lean-latest.yml`)
  audits the Lean toolchain, Mathlib revision and model pins in project
  markdown. It does not audit the GNN syntax pin and is not bridge evidence.
- `uv run --frozen --no-sync fep-formal bridge status --gnn-root /path/to/gnn`
  compares the retained pin against the explicitly selected GNN checkout. The
  FEP_Formal compatibility entry point is
  `specs/gnn-bridge-w1-bridge-operations/bridge_status.py`.
- Dispatch-only: `.github/workflows/source-pair-qualification.yml` job
  `qualify-source-pair` takes explicit `fep_revision` and `gnn_revision` inputs
  (40-character lowercase hex) and validates them when the workflow runs.
- Earlier [FEP PR #278](https://github.com/ActiveInferenceInstitute/fep_formal/pull/278)
  records local source-binding, finite and continuous emit checks, the Q7
  render, portability checks on four Python runtimes, and fresh Lean
  compilation of 12 Q7 theorem signatures. The independent receipt check
  passed on the frozen source pair. [FEP PR #276](https://github.com/ActiveInferenceInstitute/fep_formal/pull/276)
  retains evidence for the earlier pair.
- The two copies of the bridge contract are not byte-identical: the GNN mirror
  hashes `66ca4b50…` and the canonical `fep_formal` copy `8bfa57cb…`, differing
  only in the two table rows that name the canonical and the mirror copy. The
  bridge's own mirror check (`fep_formal.bridge.operations`) strips those two
  rows before comparing.
- Recorded bridge runs exist under `specs/gnn-bridge-p1-finite-spike/`
  (`gnn_output`, `gnn_output_run1_annotated`, `gnn_output_run2_accepted`) with
  Step 5 type-checker output.
- On the GNN side, the paired custody procedure is
  [../development/fep_lean_paired_revision.md](../development/fep_lean_paired_revision.md)
  and the mirrored contract is [../other/fep_lean/bridge-contract.md](../other/fep_lean/bridge-contract.md).

## Verification limits

The receipt records local qualification for the frozen pair. Run the read-only
status command from that FEP_Formal checkout to verify the bound source files.
Workflow status and native results for other revisions require their own
evidence.
