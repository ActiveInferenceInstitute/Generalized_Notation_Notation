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

Not verified: that the current `main` run is green. The pin file and workflow
definition were read at `main` on 2026-11-02; the check name and the pin file
path were re-read at `main` on 2026-11-05.
