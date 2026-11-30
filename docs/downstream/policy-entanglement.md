# policy_entanglement

**Repository**: [`ActiveInferenceInstitute/policy_entanglement`](https://github.com/ActiveInferenceInstitute/policy_entanglement)
· **Default branch**: `main` · **Verified**: 2026-11-02 from origin `main` with read-only GitHub API calls; job evidence re-read 2026-11-06 and 2026-11-11.

## What it models

A tunable mean-field deformation framework for multi-stream policy ensembles in
active inference. A single scalar coupling parameter interpolates between strict
mean-field factorization and arbitrary structured joint policy distributions,
with a closed-form entanglement decomposition of variational free energy, an
information-geometric and spectral treatment, and a machine-checked Lean 4
boundary alongside pymdp POMDP simulations.

## GNN specification

- `gnn/bernoulli_toy.gnn.md` — the base cross-stream coupling example.
- `gnn/k_stream_ensemble.gnn.md` — K=3 chain coupling, showing that the
  stock-GNN joint-variable encoding scales to K > 2.
- `gnn/production_ensemble.gnn.md`.
- Extension discussion: `docs/manuscript/S08_gnn_generalized_notation_extension.md`;
  generated Lean: `gnn/generated/BernoulliToyGnn.lean`.

## Pinned GNN revision

Origin `main` at [`a2caed56`](https://github.com/ActiveInferenceInstitute/policy_entanglement/blob/a2caed56ae627886204f46021ffb75fcb3253252/gnn/upstream.json)
declares `v5.4.0` at `e2bba8ae2bb5c656558a59cfa5927229f3f4e436` in `gnn/upstream.json`
(observed 2026-11-30).
[policy_entanglement #39](https://github.com/ActiveInferenceInstitute/policy_entanglement/pull/39) records the adoption and its local conformance run.

Earlier v5.3.0 observation.

Origin `main` at [`e17d6a5b`](https://github.com/ActiveInferenceInstitute/policy_entanglement/blob/e17d6a5bb5c92be9abf4d3b7d79c9b974bb32b83/gnn/upstream.json)
declares `v5.3.0` at `8db7dab691a9707854f7aa9622b3e2c269383332` in `gnn/upstream.json`
(observed 2026-11-29).

Earlier v5.2.1 observation.

Origin `main` at [`de8ea46d`](https://github.com/ActiveInferenceInstitute/policy_entanglement/blob/de8ea46dd7ab7e6049b5da652dce5882fec8a834/gnn/upstream.json)
declares `v5.2.1` at `c0becd6aa1bf55e5b865c2fb96ae121232f2c6ca` in `gnn/upstream.json`
(observed 2026-11-29).

Earlier v5.2.0 observation:

Origin `main` at [`b0b81396`](https://github.com/ActiveInferenceInstitute/policy_entanglement/blob/b0b81396a9ed4fb6912041e0523d470a77dba3fd/gnn/upstream.json)
declares `v5.2.0` at `4a7cccce6d4d7cb483f00323ec5cdd79300f3464` in `gnn/upstream.json`
(observed 2026-11-28).

Earlier v5.1.0 observation follows.

`gnn/upstream.json` pins tag `v5.1.0`, commit
`75c834bd8519dc7b5adc4d24f16bf393cfd1ecdf`, and names the parser module
`gnn.parsers.markdown_parser` and class `MarkdownGNNParser`.

## Conformance and validation evidence

- Tests: `tests/test_gnn_validation.py`, `test_gnn_parser.py`,
  `test_gnn_round_trip.py`, `test_gnn_upstream_conformance.py`,
  `test_gnn_harness_conformance.py`, `test_gnn_concordance.py`.
- Scripts: `scripts/gnn_to_pymdp.py`, `scripts/simulate_gnn.py`.
- `.github/workflows/ci.yml` job `gnn-conformance` publishes
  `gnn conformance (pinned)`: it reads the pin from `gnn/upstream.json` and
  validates against the pinned upstream parser (re-read 2026-11-06). The
  2026-11-02 statement that no workflows existed is superseded.

## Verification limits

Not verified: that the test suite passes on current `main`, and that every
`.gnn.md` example round-trips through the pinned parser. The pin file and test
names were read at `main` on 2026-11-02.
