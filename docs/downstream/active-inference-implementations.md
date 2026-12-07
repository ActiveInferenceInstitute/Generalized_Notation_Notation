# ActiveInferenceImplementations

**Repository**: [`ActiveInferenceInstitute/ActiveInferenceImplementations`](https://github.com/ActiveInferenceInstitute/ActiveInferenceImplementations)
· **Default branch**: `main` · **Verified**: 2026-11-02 from origin `main` with read-only GitHub API calls; job evidence re-read 2026-11-06 and 2026-11-11.

## What it models

Educational Jupyter notebooks that explore probabilistic and active inference
with RxInfer.jl: Beta-Bernoulli coin-bias inference and variational message
passing. The GNN specification restates the mean-field variational model the
notebook derives.

## GNN specification

- `specs/normal_vmp.gnn.md` — the declared mean-field variational
  message-passing model.

## Pinned GNN revision

The [pin on `main`](https://github.com/ActiveInferenceInstitute/ActiveInferenceImplementations/blob/36f0fa292cf303c6c8beaad6052c44985237a4f2/specs/gnn-pin.json)
read on 2026-12-07 records `v6.0.0` at `574a43ed25670d52e1e6c0a8418ab25cb2f47041`.

Earlier v5.4.0 observation.

Origin `main` at [`00025e77`](https://github.com/ActiveInferenceInstitute/ActiveInferenceImplementations/blob/00025e7790ef8bd8d339d4a6ae061e4552862b94/specs/gnn-pin.json)
declares `v5.4.0` at `e2bba8ae2bb5c656558a59cfa5927229f3f4e436` in `specs/gnn-pin.json`
(observed 2026-11-30).
[ActiveInferenceImplementations #28](https://github.com/ActiveInferenceInstitute/ActiveInferenceImplementations/pull/28) records the adoption and its local conformance run.

Earlier v5.3.0 observation.

Origin `main` at [`fb6baa79`](https://github.com/ActiveInferenceInstitute/ActiveInferenceImplementations/blob/fb6baa79d9fa688e9e0138ec820b9cbe56ed7e86/specs/gnn-pin.json)
declares `v5.3.0` at `8db7dab691a9707854f7aa9622b3e2c269383332` in `specs/gnn-pin.json`
(observed 2026-11-29).

Earlier v5.2.1 observation.

Origin `main` at [`0b58941b`](https://github.com/ActiveInferenceInstitute/ActiveInferenceImplementations/blob/0b58941be82b674f9805ec2d1c650dac2f205193/specs/gnn-pin.json)
declares `v5.2.1` at `c0becd6aa1bf55e5b865c2fb96ae121232f2c6ca` in `specs/gnn-pin.json`
(observed 2026-11-29).

Earlier v5.2.0 observation:

Origin `main` at [`0ab4fd07`](https://github.com/ActiveInferenceInstitute/ActiveInferenceImplementations/blob/0ab4fd0715ac03b0de5a9e25b8733e0cc9300897/specs/gnn-pin.json)
declares `v5.2.0` at `4a7cccce6d4d7cb483f00323ec5cdd79300f3464` in `specs/gnn-pin.json`
(observed 2026-11-28).

Earlier v5.1.0 observation follows.

`specs/gnn-pin.json` records tag `v5.1.0` and commit
`75c834bd8519dc7b5adc4d24f16bf393cfd1ecdf`.

## Conformance and validation evidence

- `.github/workflows/ci.yml` runs `./run.sh gnn` in the `GNN conformance`
  step of its `gate` job. That arm calls `scripts/validate_gnn_spec.py`
  against `specs/normal_vmp.gnn.md` using the pinned parser and checks the
  parsed model against the Julia reader. [Workflow at 6cb731e](https://github.com/ActiveInferenceInstitute/ActiveInferenceImplementations/blob/6cb731e74aa2d6addf942e5348649e1771bc2f2d/.github/workflows/ci.yml)
- `scripts/gnn_parser_probe.py` probes the provisioned parser runtime.

## Verification limits

The pin file and specification were read at `main` on 2026-11-02. The workflow
was re-read at the linked revision on 2026-11-15. Current CI results require
separate verification.
