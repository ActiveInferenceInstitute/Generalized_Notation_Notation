# Active_InferAnts

**Repository**: [`ActiveInferenceInstitute/Active_InferAnts`](https://github.com/ActiveInferenceInstitute/Active_InferAnts)
· **Default branch**: `main` · **Verified**: 2026-11-02 from origin `main` with read-only GitHub API calls; job evidence re-read 2026-11-06 and 2026-11-11.

## What it models

A multi-language active inference framework that combines
ant-colony-optimization-inspired multi-agent simulation with variational message
passing, implemented across many programming languages for research and
benchmarking.

## GNN specification

- `gnn/gaussian_agent.gnn.md` — the declared Gaussian-agent model.

## Pinned GNN revision

Origin `main` at [`82b14af2`](https://github.com/ActiveInferenceInstitute/Active_InferAnts/blob/82b14af275947aabac55029b2a72f381dd1346c7/gnn/upstream.json) declares `v5.4.1` at `1b21e17a2f0b70857d8dfbdd65ee5fe7f015ae91`. The project’s `./run.sh gnn` arm checks the model with the released bootstrap. [Adoption and local conformance PR #60](https://github.com/ActiveInferenceInstitute/Active_InferAnts/pull/60) records the exact tested candidate.

Earlier v5.4.0 observation.

Origin `main` at [`2a60e2f9`](https://github.com/ActiveInferenceInstitute/Active_InferAnts/blob/2a60e2f97c32c85a0310cd1db3e1a53753ba7be7/gnn/upstream.json)
declares `v5.4.0` at `e2bba8ae2bb5c656558a59cfa5927229f3f4e436` in `gnn/upstream.json`
(observed 2026-11-30).
[Active_InferAnts #52](https://github.com/ActiveInferenceInstitute/Active_InferAnts/pull/52) records the adoption and its local conformance run.

Earlier v5.3.0 observation.

Origin `main` at [`fc379466`](https://github.com/ActiveInferenceInstitute/Active_InferAnts/blob/fc379466ddd51b7f8e9a5849e168c3c0c473e958/gnn/upstream.json)
declares `v5.3.0` at `8db7dab691a9707854f7aa9622b3e2c269383332` in `gnn/upstream.json`
(observed 2026-11-29).

Earlier v5.2.1 observation.

Origin `main` at [`40121fae`](https://github.com/ActiveInferenceInstitute/Active_InferAnts/blob/40121fae81af2fbe176db4bc3c9cf7a46634a29a/gnn/upstream.json)
declares `v5.2.1` at `c0becd6aa1bf55e5b865c2fb96ae121232f2c6ca` in `gnn/upstream.json`
(observed 2026-11-29).

Earlier v5.2.0 observation:

Origin `main` at [`3203cb39`](https://github.com/ActiveInferenceInstitute/Active_InferAnts/blob/3203cb3997a8ed4c9bda17c774e0815250b2d354/gnn/upstream.json)
declares `v5.2.0` at `4a7cccce6d4d7cb483f00323ec5cdd79300f3464` in `gnn/upstream.json`
(observed 2026-11-28).

Earlier v5.1.0 observation follows.

`gnn/upstream.json` pins the upstream repository at tag `v5.1.0`, commit
`75c834bd8519dc7b5adc4d24f16bf393cfd1ecdf`.

## Conformance and validation evidence

- `tests/test_gnn_conformance.py`, `gnn_conformance.py`, and
  `scripts/validate_gnn_spec.py`.
- `.github/workflows/ci.yml` job key `gnn-conformance` publishes
  `gnn conformance (pinned)` (re-read 2026-11-06): it validates
  `gnn/gaussian_agent.gnn.md` with the parser revision pinned in
  `gnn/upstream.json`, and `tests/test_gnn_conformance.py` fails rather than
  skips when the pin is unavailable.

## Verification limits

Not verified that the current `main` run of `gnn-conformance` is green.
