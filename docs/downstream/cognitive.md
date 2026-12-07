# cognitive

**Repository**: [`ActiveInferenceInstitute/cognitive`](https://github.com/ActiveInferenceInstitute/cognitive)
· **Default branch**: `main` · **Verified**: 2026-11-02 from origin `main` with read-only GitHub API calls; job evidence re-read 2026-11-06 and 2026-11-11.

## What it models

A tested Python package for discrete and continuous active inference agents
(generative models, expected free energy, POMDP simulation), paired with an
Obsidian vault of roughly 2,100 linked pages explaining the mathematics,
biology, cognitive science and philosophy behind it. The package is the
executable reference; the vault is the explanation.

## GNN specification

- `specs/discrete_variational.gnn.md` — the declared discrete model.
- `docs/gnn.md` documents the GNN surface.

## Pinned GNN revision

The [pin on `main`](https://github.com/ActiveInferenceInstitute/cognitive/blob/ea57aedbf5a93e5889a2df357e66c3abb29166b7/specs/gnn-pin.json)
read on 2026-12-07 records `v6.0.0` at `574a43ed25670d52e1e6c0a8418ab25cb2f47041`.

Earlier v5.4.0 observation.

Origin `main` at [`54b9d646`](https://github.com/ActiveInferenceInstitute/cognitive/blob/54b9d64659d46d016df95eef384c8dc9625d8e53/specs/gnn-pin.json)
declares `v5.4.0` at `e2bba8ae2bb5c656558a59cfa5927229f3f4e436` in `specs/gnn-pin.json`
(observed 2026-12-01).
[cognitive #37](https://github.com/ActiveInferenceInstitute/cognitive/pull/37) records the adoption and its local conformance run.

Earlier v5.2.1 observation.

Origin `main` at [`93f37e27`](https://github.com/ActiveInferenceInstitute/cognitive/blob/93f37e279e886efa5fc931d28ba0e235a7a2ede5/specs/gnn-pin.json)
declares `v5.2.1` at `c0becd6aa1bf55e5b865c2fb96ae121232f2c6ca` in `specs/gnn-pin.json`
(observed 2026-11-29).

Earlier v5.2.0 observation:

Origin `main` at [`1b7c0ded`](https://github.com/ActiveInferenceInstitute/cognitive/blob/1b7c0ded36939ba965b692013b74b7edd27be634/specs/gnn-pin.json)
declares `v5.2.0` at `4a7cccce6d4d7cb483f00323ec5cdd79300f3464` in `specs/gnn-pin.json`
(observed 2026-11-28).

Earlier v5.1.0 observation follows.

`specs/gnn-pin.json` records tag `v5.1.0`, commit
`75c834bd8519dc7b5adc4d24f16bf393cfd1ecdf`, `recorded` 2026-11-24, and
SHA-256 digests of eight pinned parser and validator files.

## Conformance and validation evidence

- `.github/workflows/quality.yml` job `gnn-conformance` provisions the pinned GNN
  parser runtime and validates the declaration with the pinned parser.
- `code/tests/test_gnn_conformance.py`, `code/tests/gnn_parser_probe.py`,
  `code/scripts/validate_gnn_spec.py`, and
  `code/tools/src/models/active_inference/gnn_spec.py`.

## Verification limits

Not verified: that the current `main` run is green. The pin file and workflow
definition were read at `main` on 2026-11-02.
