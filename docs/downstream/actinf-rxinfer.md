# ActInf_RxInfer

**Repository**: [`ActiveInferenceInstitute/ActInf_RxInfer`](https://github.com/ActiveInferenceInstitute/ActInf_RxInfer)
· **Default branch**: `main` · **Verified**: 2026-12-12 at `a51bae85`.

## What it models

A Julia project connecting active inference with RxInfer.jl: a package entry
point plus a worked Beta-Bernoulli message-passing example (coin-bias inference)
that mirrors the discrete generative model from the GNN documentation.

## GNN specification

- `specs/coin_flip.gnn.md` — the declared Beta-Bernoulli model.
- `specs/static_perception.gnn.md` supplies the second pinned model.
- `scripts/validate_gnn_spec.py` and `scripts/gnn_parser_probe.py` implement the
  check the workflow runs.

## Pinned GNN revision

The [pin on `main`](https://github.com/ActiveInferenceInstitute/ActInf_RxInfer/blob/a51bae85139ba1e2a60b56de5b4e2f48da03c422/specs/gnn-pin.json)
read on 2026-12-12 records `v6.0.0` at `574a43ed25670d52e1e6c0a8418ab25cb2f47041`.

The released reader checked the pointer and type-checked the two files in
`spec_files`. This verifies the model inputs. A Julia run is a separate check.

Earlier v5.4.0 observation.

Origin `main` at [`a2172ff3`](https://github.com/ActiveInferenceInstitute/ActInf_RxInfer/blob/a2172ff33cc037043a360670bce402f7e2726aca/specs/gnn-pin.json)
declares `v5.4.0` at `e2bba8ae2bb5c656558a59cfa5927229f3f4e436` in `specs/gnn-pin.json`
(observed 2026-11-30).
[ActInf_RxInfer #31](https://github.com/ActiveInferenceInstitute/ActInf_RxInfer/pull/31) records the adoption and its local conformance run.

Earlier v5.3.0 observation.

Origin `main` at [`d420ae1f`](https://github.com/ActiveInferenceInstitute/ActInf_RxInfer/blob/d420ae1fa4c68687b765c1035b73cbcab27d9acf/specs/gnn-pin.json)
declares `v5.3.0` at `8db7dab691a9707854f7aa9622b3e2c269383332` in `specs/gnn-pin.json`
(observed 2026-11-29).

Earlier v5.2.1 observation.

Origin `main` at [`4ee4551f`](https://github.com/ActiveInferenceInstitute/ActInf_RxInfer/blob/4ee4551fbd7eef515169c7fe7c1f01292270d172/specs/gnn-pin.json)
declares `v5.2.1` at `c0becd6aa1bf55e5b865c2fb96ae121232f2c6ca` in `specs/gnn-pin.json`
(observed 2026-11-29).

Earlier v5.2.0 observation:

Origin `main` at [`83c51cdc`](https://github.com/ActiveInferenceInstitute/ActInf_RxInfer/blob/83c51cdcd191cea1b908b5c074c58912d33fb8ab/specs/gnn-pin.json)
declares `v5.2.0` at `4a7cccce6d4d7cb483f00323ec5cdd79300f3464` in `specs/gnn-pin.json`
(observed 2026-11-28).

Earlier v5.1.0 observation follows.

`specs/gnn-pin.json` records tag `v5.1.0` and commit
`75c834bd8519dc7b5adc4d24f16bf393cfd1ecdf`.

## Conformance and validation evidence

- `.github/workflows/ci.yml` job `gnn-conformance` (display name
  "gnn conformance (pinned)") provisions a Python 3.12 runtime for the
  pinned parser and runs `scripts/validate_gnn_spec.py` against
  `specs/coin_flip.gnn.md`, so the example and the pinned GNN release stay
  aligned. The check name carries no version: the pinned revision is recorded
  in `specs/gnn-pin.json`.
- There is no separate GNN test module; the workflow job is the check.

## Verification limits

The v5.3.0 source and installed-reader lanes each passed 47 tests. The
native Julia 1.13.2 package suite passed 44 tests with RxInfer 6.1.3,
including the conjugate posterior and runnable coin example. [ActInf_RxInfer #27](https://github.com/ActiveInferenceInstitute/ActInf_RxInfer/pull/27)
