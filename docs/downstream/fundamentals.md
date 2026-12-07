# fundamentals

**Repository**: [`ActiveInferenceInstitute/fundamentals`](https://github.com/ActiveInferenceInstitute/fundamentals)
· **Default branch**: `main` · **Verified**: 2026-11-02 from origin `main` with read-only GitHub API calls; job evidence re-read 2026-11-06 and 2026-11-11.

## What it models

Open-source Python code that follows along with Sanjeev V. Namjoshi's
*Fundamentals of Active Inference* (MIT Press, 2026): a tested library of the
book's algorithms plus thin orchestrator scripts that reproduce its figures and
numerical examples. The book itself is not open source.

## GNN specification

- `specs/weather_pomdp.gnn.md` — the worked POMDP example.
- `docs/gnn.md` and `docs/reference/gnn_spec.md` describe the GNN surface.

## Pinned GNN revision

The [pin on `main`](https://github.com/ActiveInferenceInstitute/fundamentals/blob/c252b3556428f7bfaea382c487e89a74c652cfb0/specs/gnn-pin.json)
read on 2026-12-07 records `v6.0.0` at `574a43ed25670d52e1e6c0a8418ab25cb2f47041`.

Earlier v5.4.1 observation.

Origin `main` at [`fb20a2ff`](https://github.com/ActiveInferenceInstitute/fundamentals/blob/fb20a2ffc4f82fd8f52ca40429b101a9b63d0db8/specs/gnn-pin.json) declares `v5.4.1` at `1b21e17a2f0b70857d8dfbdd65ee5fe7f015ae91`. [Adoption and local conformance PR #54](https://github.com/ActiveInferenceInstitute/fundamentals/pull/54) records the exact tested candidate.

Earlier v5.4.0 observation.

Origin `main` at [`56970f81`](https://github.com/ActiveInferenceInstitute/fundamentals/blob/56970f816fb3e6ee97d4deae94f0d8d6ee7a9c9b/specs/gnn-pin.json)
declares `v5.4.0` at `e2bba8ae2bb5c656558a59cfa5927229f3f4e436` in `specs/gnn-pin.json`
(observed 2026-11-30).
[fundamentals #53](https://github.com/ActiveInferenceInstitute/fundamentals/pull/53) records the adoption and its local conformance run.

Earlier v5.3.0 observation.

Origin `main` at [`7f1ed933`](https://github.com/ActiveInferenceInstitute/fundamentals/blob/7f1ed933e44897f8cf477678f59291ddf92209b2/specs/gnn-pin.json)
declares `v5.3.0` at `8db7dab691a9707854f7aa9622b3e2c269383332` in `specs/gnn-pin.json`
(observed 2026-11-29).

Earlier v5.2.1 observation.

Origin `main` at [`d8997500`](https://github.com/ActiveInferenceInstitute/fundamentals/blob/d899750095f8fb73c6a78224cb54a62c89583984/specs/gnn-pin.json)
declares `v5.2.1` at `c0becd6aa1bf55e5b865c2fb96ae121232f2c6ca` in `specs/gnn-pin.json`
(observed 2026-11-29).

Earlier v5.2.0 observation:

Origin `main` at [`d1fe8b36`](https://github.com/ActiveInferenceInstitute/fundamentals/blob/d1fe8b36f79a5d837512b7a97ec853317cf05ac1/specs/gnn-pin.json)
declares `v5.2.0` at `4a7cccce6d4d7cb483f00323ec5cdd79300f3464` in `specs/gnn-pin.json`
(observed 2026-11-28).

Earlier v5.1.0 observation follows.

`specs/gnn-pin.json` records tag `v5.1.0`, commit
`75c834bd8519dc7b5adc4d24f16bf393cfd1ecdf`, `language_version` "GNN v1.1",
`recorded` 2026-11-24, and SHA-256 digests of five pinned parser files. The
`gnn` gate arm runs `python -m gnn.importers check` from the pinned runtime
before the repository's own validator.

## Conformance and validation evidence

- `.github/workflows/ci.yml` job `gnn-conformance` ("gnn conformance (pinned)")
  provisions the pinned parser, digest-verifies the installed parser files
  before parsing, and re-runs `tests/test_gnn_spec.py` with that runtime. The
  check name carries no version: the pinned revision is recorded in
  `specs/gnn-pin.json`.
- `scripts/validate_gnn_spec.py`, `scripts/gnn_parser_probe.py`, and
  `src/active_inference/gnn_spec.py` implement the spec surface.

## Verification limits

The v5.3.0 gate checked the released parser, weather POMDP, 29 focused
binding and model tests, docs, and the manuscript source variables,
figures and citations. [fundamentals #49](https://github.com/ActiveInferenceInstitute/fundamentals/pull/49)
