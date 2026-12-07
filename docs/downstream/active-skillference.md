# Active_Skillference

**Repository**: [`ActiveInferenceInstitute/Active_Skillference`](https://github.com/ActiveInferenceInstitute/Active_Skillference)
· **Default branch**: `main` · **Verified**: 2026-11-02 from origin `main` with read-only GitHub API calls; job evidence re-read 2026-11-06 and 2026-11-11.

## What it models

A micro-learning platform for active inference and the free energy principle: a
validated prerequisite graph whose quantitative claims come from tested kernels,
exported to SkillTree. The GNN specification carries the discrete
active inference agent that anchors the course material.

## GNN specification

- `gnn/discrete_active_inference_agent.gnn.md` — the declared discrete agent.

## Pinned GNN revision

The [pin on `main`](https://github.com/ActiveInferenceInstitute/Active_Skillference/blob/0b38e95584b562d7813033e86d3e9294f8f9e872/gnn/upstream.json)
read on 2026-12-07 records `v6.0.0` at `574a43ed25670d52e1e6c0a8418ab25cb2f47041`.

Earlier v5.4.0 observation.

Origin `main` at [`455ddb0e`](https://github.com/ActiveInferenceInstitute/Active_Skillference/blob/455ddb0e5a20c92de5d20ba8b7747f33eaeaf469/gnn/upstream.json)
declares `v5.4.0` at `e2bba8ae2bb5c656558a59cfa5927229f3f4e436` in `gnn/upstream.json`
(observed 2026-12-01).
[Active_Skillference #36](https://github.com/ActiveInferenceInstitute/Active_Skillference/pull/36) records the adoption and its local conformance run.

Earlier v5.2.1 observation.

Origin `main` at [`ca9f02bd`](https://github.com/ActiveInferenceInstitute/Active_Skillference/blob/ca9f02bd3534bcac5087188f5b9857e0bb8a5c18/gnn/upstream.json)
declares `v5.2.1` at `c0becd6aa1bf55e5b865c2fb96ae121232f2c6ca` in `gnn/upstream.json`
(observed 2026-11-29).

Earlier v5.2.0 observation:

Origin `main` at [`cff745ab`](https://github.com/ActiveInferenceInstitute/Active_Skillference/blob/cff745ab89a0b8eeba061b2cb9422e2b67db739e/gnn/upstream.json)
declares `v5.2.0` at `4a7cccce6d4d7cb483f00323ec5cdd79300f3464` in `gnn/upstream.json`
(observed 2026-11-28).

Earlier v5.1.0 observation follows.

`gnn/upstream.json` records tag `v5.1.0` and commit
`75c834bd8519dc7b5adc4d24f16bf393cfd1ecdf`.

## Conformance and validation evidence

- `tests/test_gnn_conformance.py` checks the declaration against the pinned
  release, with `src/gnn_conformance.py` as the shared implementation and
  `scripts/validate_gnn_spec.py` as the command-line entry point.
- `.github/workflows/gates.yml` job key `gnn-conformance` publishes
  `gnn conformance (pinned)` (re-read 2026-11-06): it validates
  `gnn/discrete_active_inference_agent.gnn.md` with the parser revision pinned
  in `gnn/upstream.json`, and `tests/test_gnn_conformance.py` fails rather than
  skips when the pin is unavailable. The "Tests with the coverage floor" step
  remains the general suite.

## Verification limits

Not verified: that the current `main` run is green. The pin file, specification
and workflow definition were read at `main` on 2026-11-02.
