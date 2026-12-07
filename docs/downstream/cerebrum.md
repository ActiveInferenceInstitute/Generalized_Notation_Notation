# CEREBRUM

**Repository**: [`ActiveInferenceInstitute/CEREBRUM`](https://github.com/ActiveInferenceInstitute/CEREBRUM)
· **Default branch**: `main` · **Verified**: 2026-11-02 from origin `main` with read-only GitHub API calls; job evidence re-read 2026-11-06 and 2026-11-11.

## What it models

CEREBRUM: Case-Enabled Reasoning Engine with Bayesian Representations for
Unified Modeling. The GNN model is a case-conditioned active inference
specification; the pin file declares the claim boundary
`framework-structure-only`.

## GNN specification

- `models/case_conditioned_active_inference.gnn.md` — listed in the pin file's
  `spec_files`.

## Pinned GNN revision

The [pin on `main`](https://github.com/ActiveInferenceInstitute/CEREBRUM/blob/5736c86e952d76b254c1a7ea43b30a0891069049/.github/gnn-pin.json)
read on 2026-12-07 records `v6.0.0` at `574a43ed25670d52e1e6c0a8418ab25cb2f47041`.

Earlier v5.4.1 observation.

Origin `main` at [`52e3a133`](https://github.com/ActiveInferenceInstitute/CEREBRUM/blob/52e3a133a161f566cadfad149daa0f75f6f21f37/.github/gnn-pin.json) declares `v5.4.1` at `1b21e17a2f0b70857d8dfbdd65ee5fe7f015ae91`. [Adoption and local conformance PR #40](https://github.com/ActiveInferenceInstitute/CEREBRUM/pull/40) records the exact tested candidate.

Earlier v5.4.0 observation.

Origin `main` at [`c61ef33a`](https://github.com/ActiveInferenceInstitute/CEREBRUM/blob/c61ef33a0881b886220e49110dd673a046541539/.github/gnn-pin.json)
declares `v5.4.0` at `e2bba8ae2bb5c656558a59cfa5927229f3f4e436` in `.github/gnn-pin.json`
(observed 2026-11-30).
[CEREBRUM #37](https://github.com/ActiveInferenceInstitute/CEREBRUM/pull/37) records the adoption and its local conformance run.

Earlier v5.3.0 observation.

Origin `main` at [`4d64f1e1`](https://github.com/ActiveInferenceInstitute/CEREBRUM/blob/4d64f1e16aea28248d810657ded30ab886a3762d/.github/gnn-pin.json)
declares `v5.3.0` at `8db7dab691a9707854f7aa9622b3e2c269383332` in `.github/gnn-pin.json`
(observed 2026-11-29).

Earlier v5.2.1 observation.

Origin `main` at [`373b33f9`](https://github.com/ActiveInferenceInstitute/CEREBRUM/blob/373b33f9f765b56ba95366f4008e4598a151a5c9/.github/gnn-pin.json)
declares `v5.2.1` at `c0becd6aa1bf55e5b865c2fb96ae121232f2c6ca` in `.github/gnn-pin.json`
(observed 2026-11-29).

Earlier v5.2.0 observation:

Origin `main` at [`19ef8884`](https://github.com/ActiveInferenceInstitute/CEREBRUM/blob/19ef8884984333d69434fef3d9e111203ba12339/.github/gnn-pin.json)
declares `v5.2.0` at `4a7cccce6d4d7cb483f00323ec5cdd79300f3464` in `.github/gnn-pin.json`
(observed 2026-11-28).

Earlier v5.1.0 observation follows.

`.github/gnn-pin.json` (schema `gnn-importer-pin/v1`) records tag `v5.1.0`,
revision `75c834bd8519dc7b5adc4d24f16bf393cfd1ecdf`, version 5.1.0,
`recorded` 2026-11-12, the spec directory and file, and the claim boundary.

## Conformance and validation evidence

- `tests/core/test_gnn_spec.py` exercises the spec surface;
  `src/core/gnn.py` implements it.
- `.github/workflows/ci.yml` job key `gnn-conformance` publishes
  `gnn conformance (pinned)` (re-read 2026-11-06): it validates
  `models/case_conditioned_active_inference.gnn.md` with the parser revision
  pinned in `.github/gnn-pin.json`, and `tests/core/test_gnn_spec.py` fails
  rather than skips when the explicitly selected pin is unavailable.

## Verification limits

Not verified that the current `main` run of `gnn-conformance` is green.
