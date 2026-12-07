# active_inference_power

**Repository**: [`ActiveInferenceInstitute/active_inference_power`](https://github.com/ActiveInferenceInstitute/active_inference_power)
· **Default branch**: `main` · **Verified**: 2026-11-02 from origin `main` with read-only GitHub API calls; job evidence re-read 2026-11-06 and 2026-11-11.

## What it models

A reproducible statistical-power simulation suite for adaptive studies with an
embedded active inference agent: multiple-testing corrections, sequential
e-processes, and action-loop operating characteristics, using real pymdp
inference. The GNN specifications carry the two agent models the simulations
run.

## GNN specification

- `models/reference_action_loop.gnn.md` — the reference action loop.
- `models/sequential_evidence_agent.gnn.md` — the sequential evidence agent.

## Pinned GNN revision

Origin `main` at [`9a7502df`](https://github.com/ActiveInferenceInstitute/active_inference_power/blob/9a7502df16ecae7b856dd1fdcf0ca648d3b4e105/models/gnn-pin.json)
declares `v6.0.0` at `574a43ed25670d52e1e6c0a8418ab25cb2f47041` (observed 2026-12-06).

Earlier observation.

Origin `main` at [`934f93c3`](https://github.com/ActiveInferenceInstitute/active_inference_power/blob/934f93c33ef966ddd8f32c7c18393824348c2cf8/models/gnn-pin.json)
declares `v5.4.0` at `e2bba8ae2bb5c656558a59cfa5927229f3f4e436` in `models/gnn-pin.json`
(observed 2026-11-30).
[active_inference_power #38](https://github.com/ActiveInferenceInstitute/active_inference_power/pull/38) records the adoption and its local conformance run.

Earlier v5.3.0 observation.

Origin `main` at [`2aa8ded2`](https://github.com/ActiveInferenceInstitute/active_inference_power/blob/2aa8ded292ca7810631f0f5971387df2a866da7d/models/gnn-pin.json)
declares `v5.3.0` at `8db7dab691a9707854f7aa9622b3e2c269383332` in `models/gnn-pin.json`
(observed 2026-11-29).

Earlier v5.2.1 observation.

Origin `main` at [`2fb114e5`](https://github.com/ActiveInferenceInstitute/active_inference_power/blob/2fb114e59c7f8efacef75357e0bfb409b035c7b8/models/gnn-pin.json)
declares `v5.2.1` at `c0becd6aa1bf55e5b865c2fb96ae121232f2c6ca` in `models/gnn-pin.json`
(observed 2026-11-29).

Earlier v5.2.0 observation:

Origin `main` at [`e7e7ab76`](https://github.com/ActiveInferenceInstitute/active_inference_power/blob/e7e7ab76b6421c71af9e1e13df533f7829b1f62c/models/gnn-pin.json)
declares `v5.2.0` at `4a7cccce6d4d7cb483f00323ec5cdd79300f3464` in `models/gnn-pin.json`
(observed 2026-11-28).

Earlier v5.1.0 observation follows.

`models/gnn-pin.json` records tag `v5.1.0` and commit
`75c834bd8519dc7b5adc4d24f16bf393cfd1ecdf`.

## Conformance and validation evidence

- `tests/test_gnn_specs.py` validates the declarations against the pinned
  release.
- `.github/workflows/ci.yml` job key `gnn-conformance` publishes
  `gnn conformance (pinned)` (re-read 2026-11-06): it reads
  `models/gnn-pin.json`, fetches the pin, and runs
  `python scripts/validate_gnn_specs.py` and `pytest tests/test_gnn_specs.py`
  through `uv` with the development extra.

## Verification limits

The local v5.3.0 gate validated both current specifications with the
released reader and passed native model and documentation checks. [active_inference_power #34](https://github.com/ActiveInferenceInstitute/active_inference_power/pull/34)
