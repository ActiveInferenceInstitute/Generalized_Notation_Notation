# GEO_INFER

**Repository**: [`ActiveInferenceInstitute/GEO_INFER`](https://github.com/ActiveInferenceInstitute/GEO_INFER)
· **Default branch**: `main` · **Verified**: 2026-11-02 from origin `main` with read-only GitHub API calls; job evidence re-read 2026-11-06 and 2026-11-11.

## What it models

A 45-module geospatial active inference monorepo (H3 topology, spatial Bayesian
models, place and risk analysis) in one uv/Python workspace. GNN is the
model-notation and matrix-provenance side of a JSON interchange with
GEO-INFER-SPACE, GEO-INFER-TIME and GEO-INFER-ACT; the repositories exchange JSON
artifacts and run in separate Python environments.

## GNN specification

- Interchange contract: `GEO-INFER-ACT/docs/gnn_interchange.md` (categorical
  `gnn-geo-infer/1`) and `GEO-INFER-ACT/docs/gnn_factored_interchange.md`.
- Consumer boundary implementation:
  `GEO-INFER-ACT/src/geo_infer_act/core/gnn_contract.py` (`GNNArtifact`).
- Example model:
  `GEO-INFER-ACT/examples/cascadia/data/smith_river_homing.gnn.md`; JSON artifacts
  `GEO-INFER-PLACE/locations/california/models/drought.gnn.json`,
  `fire.gnn.json`, `seismic.gnn.json`.

## Pinned GNN revision

On 2026-12-14 the [GEO_INFER declaration](https://github.com/ActiveInferenceInstitute/GEO_INFER/blob/3571cf8d41ed8e514d4295b5fd6a5cf007c56e67/.github/gnn-pair.json)
selected [GNN v2026.12.12](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/releases/tag/v2026.12.12)
at `2bb42d5b8acc5ccb20709aa83c9f7832933bbfd5`. To reproduce the importer,
use this GNN revision with GEO_INFER at `3571cf8d41ed8e514d4295b5fd6a5cf007c56e67`.

For the opposite direction, the [GNN interchange pin](../../.github/gnn-pair.json)
selects a GEO_INFER revision for GNN's paired checks. The two declarations
answer different questions. Verify the tag, the selected source files and
the execution evidence separately.

### Earlier selections

The [earlier pin](https://github.com/ActiveInferenceInstitute/GEO_INFER/blob/bbb76020ff1cbf03a2d81c5d0289b28e9a3c72c3/.github/gnn-pair.json)
read on 2026-12-07 records `v6.0.0` at `574a43ed25670d52e1e6c0a8418ab25cb2f47041`.

Earlier v5.4.0 observation.

Origin `main` at [`e361fe8b`](https://github.com/ActiveInferenceInstitute/GEO_INFER/blob/e361fe8b98ec8c237158ce4e2adc7d7796d5e298/.github/gnn-pair.json)
declares `v5.4.0` at `e2bba8ae2bb5c656558a59cfa5927229f3f4e436` in `.github/gnn-pair.json`
(observed 2026-11-30).
[GEO_INFER #155](https://github.com/ActiveInferenceInstitute/GEO_INFER/pull/155) records the adoption and its local conformance run.

Earlier v5.3.0 observation.

Origin `main` at [`30407dff`](https://github.com/ActiveInferenceInstitute/GEO_INFER/blob/30407dff9bf50a92d516950a640d22343d3c9f39/.github/gnn-pair.json)
declares `v5.3.0` at `8db7dab691a9707854f7aa9622b3e2c269383332` in `.github/gnn-pair.json`
(observed 2026-11-29).

Earlier v5.2.1 observation.

Origin `main` at [`0215beb4`](https://github.com/ActiveInferenceInstitute/GEO_INFER/blob/0215beb45491b83e40854f1b32f4991e02bca362/.github/gnn-pair.json)
declares `v5.2.1` at `c0becd6aa1bf55e5b865c2fb96ae121232f2c6ca` in `.github/gnn-pair.json`
(observed 2026-11-29).

Earlier v5.2.0 observation:

Origin `main` at [`c16908e9`](https://github.com/ActiveInferenceInstitute/GEO_INFER/blob/c16908e9faa60f9befcdfe93f5aed84fe98f0ad8/.github/gnn-pair.json)
declares `v5.2.0` at `4a7cccce6d4d7cb483f00323ec5cdd79300f3464` in `.github/gnn-pair.json`
(observed 2026-11-28).

`GEO-INFER-TEST/src/geo_infer_test/gnn_pin_freshness.py` checks pin freshness.
The v5.2.0 rollout exercised the paired interchange natively on both
consumer interpreters and matched 87 artifact hashes per lane.

## Conformance and validation evidence

- `.github/workflows/gnn-interchange.yml` ("Paired GNN interchange"), a reusable
  workflow also called from `ci.yml` for main, tag, dispatch and schedule runs;
  job key `interchange` publishes `gnn conformance (pinned)` on Python 3.12 and
  `gnn interchange (3.11)` on Python 3.11 (re-read 2026-11-06).
- `GEO-INFER-TEST/validate_gnn_interchange.py` and
  `GEO-INFER-TEST/validate_gnn_pin_freshness.py`.
- Unit tests `GEO-INFER-ACT/tests/unit/test_gnn_contract.py`,
  `test_gnn_factored_contract.py`, `test_gnn_gaussian_contract.py`,
  `test_gnn_factored_batch.py`, `test_gnn_metadata_derivation.py`,
  `test_gnn_spec.py`; integration test `test_gnn_model_mismatch.py`;
  receipts test `GEO-INFER-TEST/tests/unit/test_gnn_interchange_receipts.py`.

## Verification limits

[GEO_INFER #151](https://github.com/ActiveInferenceInstitute/GEO_INFER/pull/151)
records the local v5.3.0 adoption gate on the locked Python 3.11 and 3.12 consumer
profiles. Both lanes agreed across 13 interchange parity fields and verified
174 artifact paths and hashes in total. The existing v0.4.0 publication
retains its original qualification.
